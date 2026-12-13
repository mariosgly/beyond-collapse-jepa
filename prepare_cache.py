"""Prepare reusable clean resized trajectories on CPU, without labels or noise."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from active_matter_jepa.clean_cache import cache_directory, cache_identity, trajectory_filename
from active_matter_jepa.data import WellDatasetForJEPA


def make_dataset(data_dir, split, resolution):
    return WellDatasetForJEPA(
        data_dir, num_frames=1, split=split, resolution=(resolution, resolution), stride=1,
        include_labels=False, noise_std=0, max_open_files=1, rdcc_nbytes=16 * 1024**2,
    )


def init_worker(data_dir, split, resolution):
    global SOURCE
    torch.set_num_threads(1)
    SOURCE = make_dataset(data_dir, split, resolution)


def prepare_one(task):
    file_id, trajectory, frames, destination, channels, height, width = task
    path = Path(destination) / trajectory_filename(file_id, trajectory)
    shape = (frames, channels, height, width)
    reusable = False
    if path.is_file():
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            reusable = array.shape == shape and array.dtype == np.float32
            array._mmap.close()
        except (OSError, ValueError):
            pass
    if not reusable:
        # Use exactly the dataset's field order, float32 cast, crop and CPU
        # bilinear resize. Every spatial frame is independent of clip length.
        value = SOURCE._read_frames(file_id, trajectory, 0, frames)
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
        array[:] = value.permute(1, 0, 2, 3).numpy()
        array.flush()
        array._mmap.close()
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(path)
    return {"file": file_id, "trajectory": trajectory, "shape": list(shape),
            "path": path.name, "bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "valid", "test"), default=("train", "valid"))
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.resolution < 1:
        parser.error("workers and resolution must be positive")
    args.data_dir = args.data_dir.expanduser().resolve()
    torch.set_num_threads(1)
    for split in args.splits:
        dataset = make_dataset(args.data_dir, split, args.resolution)
        identity = cache_identity(dataset)
        directory = cache_directory(args.cache_root, identity)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".prepare.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"Another process is preparing {directory}; wait for that job to finish.")
            channels = dataset._C_total
            h, w = identity["resolution"]
            tasks = [(file_id, trajectory, frames, str(directory), channels, h, w)
                     for (file_id, trajectory), frames in sorted(dataset.trajectory_lengths.items())]
            required = sum(frames * channels * h * w * 4 + 256
                           for file_id, trajectory, frames, *_ in tasks
                           if not (directory / trajectory_filename(file_id, trajectory)).is_file())
            print(f"{split}: {len(tasks)} trajectories; new cache data about {required / 1024**3:.2f} GiB; "
                  f"destination {directory}", flush=True)
            if shutil.disk_usage(directory).free < required:
                raise SystemExit(f"Insufficient free disk space for {directory}")
            rows = []
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=init_worker,
                                     initargs=(args.data_dir, split, args.resolution)) as pool:
                for row in pool.map(prepare_one, tasks):
                    rows.append(row)
                    print(f"{split}: {len(rows)}/{len(tasks)} clean trajectories ready", flush=True)
            manifest = {"identity": identity, "trajectories": rows}
            temporary = directory / "manifest.json.tmp"
            temporary.write_text(json.dumps(manifest, indent=2) + "\n")
            temporary.replace(directory / "manifest.json")
            print(f"Ready: {directory / 'manifest.json'}", flush=True)
        dataset._close_all()


if __name__ == "__main__":
    main()
