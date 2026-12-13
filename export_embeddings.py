"""Export clean frozen embeddings for a checkpoint in the course NPZ format."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from active_matter_jepa.architectures import build_encoder
from active_matter_jepa.data import WellDatasetForJEPA
import score


class ContextWindows(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        # Consecutive contexts overlap. Read their union once.
        data = self.dataset
        keys = [data.index[index] for index in indices]
        views = []
        pos = 0
        while pos < len(keys):
            file, trajectory, start = keys[pos]
            end = pos + 1
            while end < len(keys) and keys[end] == (file, trajectory, start + end - pos):
                end += 1
            frames = data._read_frames(file, trajectory, start, data.num_frames + end - pos - 1)
            label = data.trajectory_parameters(file, trajectory)
            views.extend((frames[:, i:i + data.num_frames], label) for i in range(end - pos))
            pos = end
        return views


@torch.inference_mode()
def extract(encoder, cfg, split, device, batch_size, workers):
    data = WellDatasetForJEPA(
        cfg["path"], num_frames=cfg["num_frames"], split=split,
        resolution=(cfg["resolution"], cfg["resolution"]), stride=1, include_labels=True,
        max_open_files=cfg["max_open_files"], rdcc_nbytes=cfg["cache_mb"] * 1024**2,
    )
    options = {"multiprocessing_context": "spawn"} if workers else {}
    loader = DataLoader(ContextWindows(data), batch_size=batch_size, num_workers=workers,
                        pin_memory=device.type == "cuda", **options)
    try:
        features, labels = [], []
        for context, parameters in loader:
            embedding = encoder(context.to(device, non_blocking=True))
            features.append(embedding.flatten(2).mean(2).float().cpu().numpy())
            labels.append(parameters.numpy())
        ids = np.asarray([f"{Path(file).name}:{trajectory}:{start}" for file, trajectory, start in data.index])
        return np.concatenate(features), np.concatenate(labels), ids
    finally:
        data._close_all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--score", action="store_true", help="Run the course validation and test scorer after export")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive --batch-size and nonnegative --workers")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    device = torch.device(args.device)
    # Only load checkpoints from a trusted source.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["hyper_parameters"]["cfg"]
    encoder = build_encoder(cfg)
    encoder.load_state_dict({
        name.removeprefix("encoder."): weight for name, weight in checkpoint["state_dict"].items()
        if name.startswith("encoder.")
    })
    del checkpoint
    encoder.requires_grad_(False).eval().to(device)
    data = {**cfg["dataset"], "path": str(args.data.expanduser().resolve())}
    fields = {"num_frames": np.int64(data["num_frames"])}
    for split, folder in score.FOLDERS.items():
        features, labels, ids = extract(encoder, data, folder, device, args.batch_size, args.workers)
        fields.update({f"X_{split}": features, f"y_{split}": labels, f"ids_{split}": ids})
        print(f"{split}: {features.shape[0]} windows × {features.shape[1]} features", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        temporary = Path(stage) / args.output.name
        np.savez(temporary, **fields)
        score.load(temporary, data["path"])
        temporary.replace(args.output)
    print(args.output)
    if args.score:
        command = [sys.executable, str(Path(score.__file__).resolve()), "--data", data["path"], str(args.output)]
        subprocess.run(command, check=True)
        subprocess.run([*command, "--test"], check=True)


if __name__ == "__main__":
    main()
