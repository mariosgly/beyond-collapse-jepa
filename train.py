"""Train one paper recipe from an interactive Python session."""

import argparse
import json
from pathlib import Path

from runs import RUNS, training_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List run names and the paper checkpoints they reproduce")
    parser.add_argument("--run", choices=RUNS, metavar="NAME")
    parser.add_argument("--data", type=Path, help="Active matter directory containing data/train and data/valid")
    parser.add_argument("--output", type=Path, help="Run directory (default: runs/NAME)")
    parser.add_argument("--cache", type=Path, help="Optional directory prepared with prepare_cache.py")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true", help="Continue from last.ckpt in the same run directory")
    args = parser.parse_args()

    if args.list:
        for name, run in RUNS.items():
            print(f"{name:48}  batch {run.batch:2}, {run.epochs} epochs  {run.reported}")
        return
    if not args.run or args.data is None:
        parser.error("Provide --run and --data, or use --list")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")

    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger
    import torch

    from active_matter_jepa.datamodule import ActiveMatterDataModule
    from active_matter_jepa.training import AtomicCheckpointIO, EpochSnapshot, JEPAModule, PeriodicLastCheckpoint

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a CUDA PyTorch installation or pass --device cpu")
    data = args.data.expanduser().resolve()
    for split in ("train", "valid"):
        if not (data / "data" / split).is_dir():
            parser.error(f"Missing dataset split: {data / 'data' / split}")
    output = (args.output or Path("runs") / args.run).expanduser().resolve()
    cache = args.cache.expanduser().resolve() if args.cache else None
    cfg = training_config(args.run, data, output, cache, args.device, args.workers)
    config_path = output / "config.json"
    checkpoint = output / "last.ckpt"
    if args.resume:
        if not checkpoint.is_file() or not config_path.is_file():
            parser.error("--resume requires last.ckpt and config.json in the run directory")
        saved = json.loads(config_path.read_text())
        saved["loader"]["workers"] = args.workers
        if saved != cfg:
            parser.error("Resume with the original run settings and output directory")
    else:
        if any(output.glob("*.ckpt")):
            parser.error("The directory contains checkpoints. Use --resume or choose a new --output")
        if config_path.exists() and json.loads(config_path.read_text()).get("run") != cfg["run"]:
            parser.error("The directory contains a different run configuration. Choose a new --output")
        output.mkdir(parents=True, exist_ok=True)
        pending_config = output / "config.json.tmp"
        pending_config.write_text(json.dumps(cfg, indent=2) + "\n")
        pending_config.replace(config_path)

    pl.seed_everything(cfg["seed"], workers=True)
    logger = CSVLogger(save_dir=str(output), name="metrics")
    callbacks = [
        ModelCheckpoint(dirpath=output, filename="best", monitor="val/loss", mode="min",
                        save_top_k=1, save_last=True, auto_insert_metric_name=False,
                        enable_version_counter=False, save_on_train_epoch_end=True),
        PeriodicLastCheckpoint(), EpochSnapshot(), LearningRateMonitor(logging_interval="step"),
    ]
    run = RUNS[args.run]
    print(f"{args.run}: {run.frames} frames, batch {run.batch}, {run.epochs} epochs, seed {run.seed}")
    print(f"Checkpoints: {output}")
    trainer = pl.Trainer(
        accelerator="gpu" if args.device == "cuda" else "cpu", devices=1, precision="32-true",
        deterministic=True, max_epochs=run.epochs, accumulate_grad_batches=256 // run.batch,
        num_sanity_val_steps=0, use_distributed_sampler=False, log_every_n_steps=5,
        logger=logger, callbacks=callbacks, default_root_dir=output, plugins=[AtomicCheckpointIO()],
    )
    trainer.fit(JEPAModule(cfg), datamodule=ActiveMatterDataModule(cfg),
                ckpt_path=str(checkpoint) if args.resume else None)


if __name__ == "__main__":
    main()
