"""Opt-in, read-only clean trajectory cache; window selection stays in data.py."""

from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path

def source_manifest(directory):
    sources = []
    for path in sorted((*directory.rglob("*.h5"), *directory.rglob("*.hdf5"))):
        stat = path.stat()
        sources.append({"file": str(path.relative_to(directory)),
                        "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return sources


def cache_identity(dataset):
    import torch

    return {
        "version": 1, "source": str(dataset.data_dir.resolve()), "split": dataset.split,
        "dataset_name": dataset.dataset_name, "sources": source_manifest(dataset.data_dir),
        "fields": list(dataset._field_paths), "components": [list(x) for x in dataset._comp_shapes],
        "channels": dataset._C_total, "source_dtype": str(dataset._dtype),
        "source_spatial_shape": list(dataset._spatial_shape),
        "resolution": list(dataset.resolution or dataset._spatial_shape),
        "dtype": "float32", "layout": "TCHW", "resize": "bilinear-align_corners=false",
        "torch_version": str(torch.__version__),
    }


def cache_directory(root, identity):
    digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    h, w = identity["resolution"]
    return Path(root).expanduser().resolve() / f"{identity['split']}-{h}x{w}-{digest}"


def trajectory_filename(file_id, trajectory):
    digest = sha256(json.dumps([file_id, trajectory]).encode()).hexdigest()[:32]
    return digest + ".npy"


class CleanTrajectoryCache:
    read_implementation = "sequential-block-then-layout-v1"

    def __init__(self, dataset, root):
        identity = cache_identity(dataset)
        self.identity = identity
        self.directory = cache_directory(root, identity)
        path = self.directory / "manifest.json"
        if not path.is_file():
            raise RuntimeError(f"Clean cache is not prepared for {dataset.split}: {path}. "
                               "Run python prepare_cache.py first, or omit --cache.")
        manifest = json.loads(path.read_text())
        if manifest.get("identity") != identity:
            raise RuntimeError(f"Clean cache metadata differs from the source dataset: {path}")
        self.entries = {(row["file"], row["trajectory"]): row for row in manifest["trajectories"]}
        for key, frames in dataset.trajectory_lengths.items():
            row = self.entries.get(key)
            expected = [frames, dataset._C_total, *identity["resolution"]]
            if row is None or row["shape"] != expected or not (self.directory / row["path"]).is_file():
                raise RuntimeError(f"Missing or incompatible clean cache entry for {key}: {path}")
        self.maps = OrderedDict()

    def read(self, file_id, trajectory, start, length):
        import numpy as np

        key = file_id, trajectory
        row = self.entries[key]
        if not 0 <= start <= row["shape"][0] - length:
            raise ValueError("Requested frames lie outside the cached trajectory")
        array = self.maps.pop(key, None)
        if array is None:
            array = np.load(self.directory / row["path"], mmap_mode="r", allow_pickle=False)
            if list(array.shape) != row["shape"] or array.dtype != np.float32:
                raise RuntimeError(f"Invalid clean cache array: {self.directory / row['path']}")
        self.maps[key] = array
        while len(self.maps) > 32:
            _, old = self.maps.popitem(last=False)
            old._mmap.close()
        # Read the contiguous time-major block before changing layout. Copying
        # a transposed mmap directly in C order traverses disk pages with large
        # strides, which is particularly costly while the OS cache is cold.
        time_major = np.array(array[start:start + length], copy=True, order="C")
        result = np.ascontiguousarray(time_major.transpose(1, 0, 2, 3))
        # Owned memory protects the cache and remains valid after map eviction.
        return result

    def close(self):
        for array in self.maps.values():
            array._mmap.close()
        self.maps.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["maps"] = OrderedDict()
        return state
