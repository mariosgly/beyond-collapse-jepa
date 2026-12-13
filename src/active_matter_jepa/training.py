"""Train the shared encoder and predictor and save local checkpoints."""

import math
import os
from pathlib import Path
import random

from lightning_fabric.plugins.io.torch_io import TorchCheckpointIO
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
import torch

from .architectures import build_encoder, build_predictor, encode_views
from .losses import JEPALoss


class AtomicCheckpointIO(TorchCheckpointIO):
    """Publish a complete file by renaming it on the same filesystem."""

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        if storage_options is not None:
            raise ValueError("Atomic checkpoints use the local filesystem")
        path = Path(path)
        temporary = path.with_suffix(".ckpt.tmp")
        with temporary.open("wb") as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


class PeriodicLastCheckpoint(Callback):
    """The ordinary ModelCheckpoint handles both files at the end of each epoch."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        interval = pl_module.cfg["trainer"]["checkpoint_every_n_steps"]
        group_finished = (batch_idx + 1) % trainer.accumulate_grad_batches == 0
        if group_finished and not trainer.is_last_batch and trainer.global_step % interval == 0:
            trainer.save_checkpoint(Path(pl_module.cfg["run"]["dir"]) / "last.ckpt")


class EpochSnapshot(Callback):
    def on_validation_end(self, trainer, module):
        epoch = trainer.current_epoch + 1
        if epoch % 5 == 0 and not trainer.sanity_checking:
            path = Path(module.cfg["run"]["dir"]) / f"epoch-{epoch:02d}.ckpt"
            trainer.save_checkpoint(path, weights_only=True)


class LossAverage:
    """Accumulate detached, sample-weighted global losses on the training device."""

    def __init__(self):
        self.totals = {}
        self.count = 0

    def update(self, metrics, count):
        self.count += count
        for name, value in metrics.items():
            weighted = value.detach().double() * count
            self.totals[name] = self.totals.get(name, 0) + weighted

    def means(self, suffix):
        return {f"train/{name}_{suffix}": total / self.count
                for name, total in self.totals.items()}


class JEPAModule(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters({"cfg": cfg})
        self.cfg = cfg
        self.encoder = build_encoder(cfg)
        self.predictor = build_predictor(self.encoder)
        self.criterion = JEPALoss(cfg["loss"]["name"], cfg["loss"]["n_chunks"])
        self._resume_rng = None
        self._resume_schedule = None
        self._schedule = None
        self._metric_epoch = None
        self._epoch_losses = LossAverage()
        self._update_losses = LossAverage()

    def forward(self, context):
        return self.predictor(self.encoder(context))

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # Keep seeds and buffer leases in host memory.
        seeds = batch.pop("noise_seed", None)
        lease = batch.pop("_cpu_buffer_lease", None)
        batch = super().transfer_batch_to_device(batch, device, dataloader_idx)
        if seeds is not None:
            batch["noise_seed"] = seeds
        if lease is not None:
            batch["_cpu_buffer_lease"] = lease
        return batch

    def on_after_batch_transfer(self, batch, dataloader_idx):
        seeds = batch.pop("noise_seed", None)
        if seeds is not None:
            with torch.no_grad():
                for row, seed in enumerate(seeds.tolist()):
                    generator = torch.Generator(device=self.device).manual_seed(seed)
                    for name in ("context", "target"):
                        value = batch[name][row]
                        value.add_(torch.randn(value.shape, device=value.device,
                                               dtype=value.dtype, generator=generator))
        if self.device.type == "cuda":
            lease = batch.pop("_cpu_buffer_lease", None)
            if lease is not None:
                lease.release(self.device)
        return batch

    @staticmethod
    def _release(batch):
        lease = batch.pop("_cpu_buffer_lease", None)
        if lease is not None:
            lease.release()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self._release(batch)

    def on_validation_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        self._release(batch)

    def _batch_losses(self, batch):
        # Both branches update the same encoder.
        context, target = encode_views(self.encoder, batch["context"], batch["target"])
        return self.criterion(self.predictor(context), target, batch["valid"])

    def training_step(self, batch, batch_idx):
        metrics, count = self._batch_losses(batch)
        if self._metric_epoch != self.current_epoch:
            self._epoch_losses = LossAverage()
            self._metric_epoch = self.current_epoch
        self._epoch_losses.update(metrics, count)
        self._update_losses.update(metrics, count)

        accumulation = self.trainer.accumulate_grad_batches
        if (batch_idx + 1) % accumulation == 0 or self.trainer.is_last_batch:
            self.log_dict(self._update_losses.means("step"), on_step=True, on_epoch=False)
            self._update_losses = LossAverage()

        # Lightning divides every backward loss by the full accumulation factor.
        # Give the final, shorter group the same mean-gradient convention.
        total_batches = int(self.trainer.num_training_batches)
        tail = total_batches % accumulation
        if tail and batch_idx >= total_batches - tail:
            return metrics["loss"] * (accumulation / tail)
        return metrics["loss"]

    def on_train_epoch_end(self):
        if self._epoch_losses.count:
            self.log_dict(self._epoch_losses.means("epoch"), on_step=False, on_epoch=True,
                          batch_size=1)

    def validation_step(self, batch, batch_idx):
        metrics, count = self._batch_losses(batch)
        self.log_dict({f"val/{name}": value for name, value in metrics.items()},
                      on_step=False, on_epoch=True, batch_size=count)

    def configure_optimizers(self):
        cfg = self.cfg["train"]
        optimizer = torch.optim.AdamW(self.parameters(), lr=cfg["lr"],
                                     weight_decay=cfg["weight_decay"],
                                     betas=tuple(cfg["betas"]))
        # Both the train sampler and its loader drop incomplete batches. Computing
        # this directly avoids opening an iterator before Lightning restores it.
        windows = len(self.trainer.datamodule.train_data)
        batches = windows // (cfg["batch_size"])
        updates = math.ceil(batches / self.trainer.accumulate_grad_batches)
        total = updates * cfg["max_epochs"]
        warmup = cfg["warmup_epochs"] * updates
        self._schedule = {"total": total, "warmup": warmup}
        floor = cfg["min_lr"] / cfg["lr"]

        def factor(step):
            if warmup and step < warmup:
                return floor + (1 - floor) * step / max(1, warmup - 1)
            progress = min(max(step - warmup, 0) / max(1, total - warmup - 1), 1)
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_save_checkpoint(self, checkpoint):
        state = np.random.get_state()
        checkpoint["rng_states"] = [{
            "python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": (state[0], state[1].tolist(), *state[2:]),
            "cuda": torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
        }]
        checkpoint["schedule"] = self._schedule
        checkpoint["epoch_losses"] = {"epoch": self._metric_epoch, "count": self._epoch_losses.count,
                                      "totals": self._epoch_losses.totals}

    def on_load_checkpoint(self, checkpoint):
        self._resume_rng = checkpoint.get("rng_states")
        self._resume_schedule = checkpoint.get("schedule")
        losses = checkpoint["epoch_losses"]
        self._metric_epoch = losses["epoch"]
        self._epoch_losses.count = losses["count"]
        self._epoch_losses.totals = losses["totals"]

    def on_train_start(self):
        if self._resume_schedule is not None and self._resume_schedule != self._schedule:
            raise ValueError("Resume changed the number of optimizer updates in the schedule")
        self._epoch_losses.totals = {name: value.to(self.device)
                                     for name, value in self._epoch_losses.totals.items()}
        if self._resume_rng is not None:
            state, = self._resume_rng
            random.setstate(state["python"])
            ns = state["numpy"]
            np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
            torch.set_rng_state(state["torch"].cpu())
            if state["cuda"] is not None and self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda"].cpu())
            self._resume_rng = None
