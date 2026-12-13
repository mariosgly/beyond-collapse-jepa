"""Training recipes for the runs reported in the paper."""

from dataclasses import dataclass


OBJECTIVES = {
    "prediction": "none",
    "vicreg": "vicreg",
    "sigreg": "sigreg",
    "infonce": "prediction_infonce",
    "vicreg-infonce": "vicreg_contrastive",
    "sigreg-infonce": "sigreg_contrastive",
}
READOUTS = {
    "grid": "grid_vector_readout",
    "quantile": "quantile_readout",
    "mean": "mean_readout",
    "mean-sd": "mean_std_readout",
    "attention-pooling": "attention_readout",
}


@dataclass(frozen=True)
class Run:
    backbone: str
    loss: str
    representation: str = "map"
    batch: int = 64
    epochs: int = 30
    seed: int = 42
    frames: int = 16
    channels: int = 64
    bins: int = 8
    reported: str = ""


RUNS = {}
for loss in OBJECTIVES:
    RUNS[f"3d-map-{loss}"] = Run("conv", loss, batch=8, epochs=25, reported="Table 1, epoch 25")
    name = "winner" if loss == "sigreg-infonce" else f"attention-map-{loss}"
    RUNS[name] = Run("factorized", loss, reported="Table 1, epoch 30")
RUNS["winner"] = Run("factorized", "sigreg-infonce",
                     reported="Table 1, epoch 30; Table 5, epoch 20")

# Table 2 checkpoints use the same 30-epoch schedule as the other main runs.
for label, backbone in (("3d", "conv"), ("attention", "factorized")):
    for representation, losses in (
        ("map", ("vicreg", "infonce", "sigreg-infonce")),
        ("grid", ("infonce", "sigreg-infonce")),
        ("quantile", ("infonce", "sigreg-infonce")),
    ):
        for loss in losses:
            RUNS[f"matched-{label}-{representation}-{loss}"] = Run(
                backbone, loss, representation, batch=8, reported="Table 2, epoch 20",
            )

for loss in ("prediction", "sigreg", "infonce", "sigreg-infonce"):
    RUNS[f"attention-grid-{loss}"] = Run("factorized", loss, "grid", reported="Table 3, epoch 20")

# The values below identify the validation-selected checkpoint in Table 4.
width_epochs = {
    "prediction": (15, 10, 10, 10),
    "vicreg": (10, 5, 5, 15),
    "sigreg": (5, 10, 15, 20),
    "infonce": (30, None, 30, None),
    "sigreg-infonce": (30, 30, 20, 20),
}
for loss, epochs in width_epochs.items():
    for bins, epoch in zip((2, 4, 8, 16), epochs):
        if epoch is None:
            continue
        reported = f"Table 4, epoch {epoch}"
        if bins == 8 and loss in {"prediction", "sigreg", "infonce", "sigreg-infonce"}:
            reported += "; Table 3, epoch 20"
        if bins == 8 and loss == "sigreg-infonce":
            reported += "; Table 5, epoch 20"
        if bins == 16 and loss == "sigreg":
            reported += "; early-result comparison, epoch 5"
        RUNS[f"attention-quantile-64x{bins}-{loss}"] = Run(
            "factorized", loss, "quantile", bins=bins, reported=reported,
        )

for name, representation, channels, bins in (
    ("mean", "mean", 128, 1),
    ("mean-sd-128", "mean-sd", 64, 2),
    ("mean-sd-512", "mean-sd", 256, 2),
    ("attention-pooling", "attention-pooling", 64, 8),
    ("quantile-32x16", "quantile", 32, 16),
    ("quantile-128x4", "quantile", 128, 4),
    ("quantile-256x2", "quantile", 256, 2),
):
    reported = "Table 5, epoch 20"
    if name == "quantile-128x4":
        reported += "; final-results comparison, epoch 30"
    RUNS[f"attention-{name}-sigreg-infonce"] = Run(
        "factorized", "sigreg-infonce", representation, channels=channels, bins=bins, reported=reported,
    )

RUNS["temporal-mean-quantile-64x8-sigreg-infonce"] = Run(
    "factorized_mean", "sigreg-infonce", "quantile", reported="Table 5, epoch 20",
)
RUNS["four-frame-vicreg"] = Run(
    "conv", "vicreg", batch=8, epochs=25, seed=43, frames=4,
    reported="Local-to-global variance example, epoch 25",
)


def training_config(name, data, output, cache, device, workers):
    run = RUNS[name]
    legacy = run.epochs == 25
    return {
        "seed": run.seed,
        "run": {"name": name, "dir": str(output)},
        "dataset": {
            "path": str(data), "clean_cache": str(cache) if cache else None,
            "num_frames": run.frames, "num_chans": 11, "resolution": 224,
            "max_open_files": 6, "cache_mb": 64,
        },
        "model": {
            "architecture": READOUTS.get(run.representation, run.backbone),
            "readout_backbone": run.backbone, "readout_channels": run.channels, "readout_bins": run.bins,
            "dims": [16, 32, 64, 128, 128], "num_res_blocks": [3, 3, 3, 9, 3],
        },
        "research": {"revision": 2, "distinct_trajectories": run.frames == 16},
        "loss": {"name": OBJECTIVES[run.loss], "n_chunks": 5 if legacy else 1},
        "train": {
            "max_epochs": run.epochs, "batch_size": run.batch, "target_global_batch_size": 256,
            "lr": 1e-3, "min_lr": 1e-6, "weight_decay": .05, "betas": [.9, .95],
            "warmup_epochs": 2, "noise_device": "gpu" if not legacy and device == "cuda" else "cpu",
        },
        "loader": {"workers": workers, "block_size": 0 if legacy else 8,
                   "prefetch_factor": 2 if legacy else 1, "pin_memory": device == "cuda"},
        "trainer": {"device": device, "precision": "32-true", "checkpoint_every_n_steps": 10},
    }
