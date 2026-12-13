# Extracted from helenqu/physical-representation-learning. See PROVENANCE.json.
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

class WellDatasetForJEPA(Dataset):
    """
    Auto-discovers HDF5 shards and yields (context, target) windows from full trajectories.

    Reads The Well's HDF5 field groups using the baseline's windows and resizing.

    Returns:
      'context' and 'target': (C,T,H,W). Optional physical_params: (alpha, zeta).
    """

    def __init__(
        self,
        data_dir: str | Path,
        num_frames: int,
        split: str,
        resolution: Optional[Tuple[int, int]] = None,   # (H_out, W_out)
        stride: int = None, # temporal overlap of training examples, default is num_frames
        noise_std: float = 0.0, # standard deviation of Gaussian noise to add
        include_labels: bool = True,
        # HDF5 handle/cache tuning:
        max_open_files: int = 6,
        rdcc_nbytes: int = 512 * 1024**2,
        rdcc_nslots: int = 1_000_003,
        rdcc_w0: float = 0.75,
        cache: Optional[str | Path] = None,
    ):
        if split == "val":
            split = "valid"

        self.data_dir = Path(data_dir) / "data" / split
        self.dataset_name = Path(data_dir).stem
        self.split = split
        self.num_frames = int(num_frames)
        if self.num_frames <= 0 or (stride is not None and stride <= 0):
            raise ValueError("num_frames and stride must be positive")
        self.stride = stride
        self.resolution = resolution
        self.noise_std = float(noise_std)
        if self.noise_std < 0 or max_open_files < 1:
            raise ValueError("noise_std must be nonnegative and max_open_files must be positive")
        self.include_labels = include_labels
        self.label_names = ("alpha", "zeta")
        if self.noise_std > 0:
            print(f"Adding Gaussian noise with std {self.noise_std}", flush=True)

        # Per-worker LRU of open files
        self._open: OrderedDict[str, tuple[h5py.File, dict]] | None = None
        self._max_open_files = int(max_open_files)
        self._rdcc = (int(rdcc_nbytes), int(rdcc_nslots), float(rdcc_w0))

        # Each index identifies the start of a context and its adjacent target.
        self.trajectory_lengths = {}
        self.index, self.physical_params_idx = self._build_index()
        print(f"Found {len(self.index)} examples", flush=True)
        if len(self.index) == 0:
            raise ValueError(f"No valid windows found in {self.data_dir}. "
                             "Check num_frames and that trajectories have at least 2*num_frames frames.")
        self._build_global_field_schema(self.data_dir / self.index[0][0])
        self._clean_cache = None
        if cache is not None:
            from .clean_cache import CleanTrajectoryCache
            self._clean_cache = CleanTrajectoryCache(self, cache)
            print(f"Clean resized trajectory cache: {self._clean_cache.directory}", flush=True)

    # ---- Discovery & indexing ----

    def _build_index(self) -> Tuple[List[tuple[str, int, int]], Dict[str, List[np.ndarray]]]:
        """
        Valid start t0 satisfy: t0 + 2*num_frames <= T.
        Each start uses the configured stride; ctx=[t0, t0+F), tgt=[t0+F, t0+2F).
        """
        
        idx: List[tuple[str, int, int]] = []
        physical_params_idx: Dict[str, List[np.ndarray]] = {}
        
        F = self.num_frames
        paths = sorted(list(self.data_dir.rglob("*.h5")) + list(self.data_dir.rglob("*.hdf5")))
        
        for path in paths:
            with h5py.File(path, 'r') as f:
                example_scalar_field = f['t0_fields'][list(f['t0_fields'].keys())[0]]
                T = int(example_scalar_field.shape[1]) # expected shape: num_objs t h w
                max_t0 = T - 2 * F
                if max_t0 < 0:
                    continue
                stride = self.stride if self.stride is not None else F
                for obj_id in range(example_scalar_field.shape[0]):
                    self.trajectory_lengths[str(path.relative_to(self.data_dir)), obj_id] = T
                    for t0 in range(0, max_t0 + 1, stride):
                        idx.append((str(path.relative_to(self.data_dir)), obj_id, t0))
                if self.include_labels:
                    physical_params_idx[str(path.relative_to(self.data_dir))] = [
                        np.asarray(f['scalars'][key][()]) for key in self.label_names
                    ]

        return idx, physical_params_idx
    
    def _build_global_field_schema(self, sample_path):
        field_paths, d_sizes, comp_shapes = [], [], []
        order = ["t0_fields", "t1_fields", "t2_fields"]
        with h5py.File(sample_path, "r") as f:
            for group in order:
                if group in f:
                    for name, ds in f[group].items():
                        if isinstance(ds, h5py.Dataset):
                            comp = tuple(ds.shape[4:])      # () for scalars, (2,) for vectors, (2,2) for tensors...
                            d_sizes.append(int(np.prod(comp) or 1))
                            comp_shapes.append(comp)
                            field_paths.append(f"{group}/{name}")
            # basic sanity checks
            if not field_paths:
                raise RuntimeError(f"No fields found in {sample_path}")
            # take shape/dtype from the first field
            _, _, H, W = f[field_paths[0]].shape # t0_fields has shape (N, T, H, W)
            dtype = f[field_paths[0]].dtype

        d_sizes = np.asarray(d_sizes, dtype=np.int64)
        chan_offsets = np.concatenate(([0], np.cumsum(d_sizes)))
        self._field_paths = tuple(field_paths)
        self._d_sizes = d_sizes
        self._comp_shapes = comp_shapes
        self._chan_offsets = chan_offsets
        self._C_total = int(chan_offsets[-1])
        self._spatial_shape = (H, W)
        self._dtype = dtype

    # ---- Reading data ----

    def _get_ds_handle(self, f, state, path):
        ds_cache = state.setdefault("ds_cache", {})
        if path in ds_cache:
            return ds_cache[path]
        ds = f[path]  # fast path lookup; avoid tree walks
        ds_cache[path] = ds
        return ds

    # ---- Dataset API ----

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        return self.read_window(i)

    def _read_frames(self, file_id, trajectory, start, length):
        if self._clean_cache is not None:
            return torch.from_numpy(self._clean_cache.read(file_id, trajectory, start, length))
        f, state = self._open_file(file_id)
        height, width = self._spatial_shape
        # Fill the final channel-first layout directly. The old path built a
        # channel-last clip and then copied the entire clip again for contiguous().
        fields = np.empty((self._C_total, length, height, width), dtype=self._dtype)
        selection = (trajectory, slice(start, start + length), slice(None), slice(None))
        buffers = state.setdefault("buffers", {})
        channel = 0
        for path, size, components in zip(self._field_paths, self._d_sizes, self._comp_shapes):
            ds = self._get_ds_handle(f, state, path)
            shape = (length, height, width) + components
            if shape not in buffers:
                buffers[shape] = np.empty(shape, dtype=self._dtype)
            buffer = buffers[shape]
            ds.read_direct(buffer, source_sel=selection + (slice(None),) * len(components))
            fields[channel:channel + size] = buffer.reshape(length, height, width, size).transpose(3, 0, 1, 2)
            channel += size

        frames = torch.from_numpy(fields).float()
        if self.resolution is not None and tuple(frames.shape[-2:]) != tuple(self.resolution):
            frames = torch.nn.functional.interpolate(
                frames, size=self.resolution, mode="bilinear", align_corners=False)
        return frames

    def read_window(self, i, noise_seed=None, apply_noise=True):
        file_id, trajectory, start = self.index[i]
        frames = self._read_frames(file_id, trajectory, start, 2 * self.num_frames)
        context, target = frames.split(self.num_frames, dim=1)
        result = {"context": context, "target": target}
        if self.noise_std > 0 and apply_noise:
            generator = torch.Generator().manual_seed(noise_seed) if noise_seed is not None else None
            for name, clean in result.items():
                noise = torch.randn(clean.shape, dtype=clean.dtype, generator=generator)
                if self.noise_std != 1.0:
                    noise.mul_(self.noise_std)
                result[name] = noise.add_(clean)
        if self.include_labels:
            result["physical_params"] = self.trajectory_parameters(file_id, trajectory)
        return result

    def trajectory_parameters(self, file_id, trajectory):
        return torch.tensor([
            value.reshape(-1)[0 if value.size == 1 else trajectory]
            for value in self.physical_params_idx[file_id]
        ], dtype=torch.float32)

    # ---- Worker-local file LRU ----

    def _ensure_worker_state(self):
        if self._open is None:
            self._open = OrderedDict()  # file_id -> (h5file, {"_dummy": True})

    def _close_all(self):
        if getattr(self, "_clean_cache", None) is not None:
            self._clean_cache.close()
        if self._open:
            for (f, _) in self._open.values():
                try:
                    f.close()
                except Exception:
                    pass
            self._open.clear()

    def _open_file(self, file_id: str) -> tuple[h5py.File, dict]:
        self._ensure_worker_state()
        if file_id in self._open:
            f, st = self._open.pop(file_id)
            self._open[file_id] = (f, st)  # move to MRU
            return f, st

        # Evict LRU if needed
        while len(self._open) >= self._max_open_files:
            _, (old_f, _) = self._open.popitem(last=False)
            try:
                old_f.close()
            except Exception:
                pass

        path = self.data_dir / file_id
        f = h5py.File(
            path, mode='r', libver='latest', swmr=True,
            rdcc_nbytes=self._rdcc[0], rdcc_nslots=self._rdcc[1], rdcc_w0=self._rdcc[2]
        )
        st = {}
        self._open[file_id] = (f, st)
        return f, st

    def __getstate__(self):
        # Drop open handles when DataLoader forks
        st = self.__dict__.copy()
        st["_open"] = None
        st["_input_timing_stream"] = None
        return st
