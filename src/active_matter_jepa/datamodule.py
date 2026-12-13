"""Seeded training windows and reusable host buffers."""

import heapq
from itertools import islice
import math
import random

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .batch_buffers import BackgroundBatchAssembler, BatchBufferPool
from .data import WellDatasetForJEPA


class PretrainingDataset(Dataset):
    def __init__(self, dataset, seed, gpu_noise=False):
        self.dataset = dataset
        self.seed = seed
        self.gpu_noise = gpu_noise

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index, seed = index
        else:
            seed = self.seed + max(0, index)
        result = self.dataset.read_window(max(0, index), noise_seed=seed, apply_noise=not self.gpu_noise)
        result["valid"] = index >= 0
        if self.gpu_noise:
            result["noise_seed"] = seed
        return result


class TrainingSampler(DistributedSampler):
    """Resume the rank's epoch permutation at the first unconsumed window."""

    start_index = 0

    def set_epoch(self, epoch):
        if epoch != self.epoch:
            self.start_index = 0
        super().set_epoch(epoch)

    def __iter__(self):
        indices = islice(super().__iter__(), self.start_index, None)
        epoch_seed = self.seed + self.epoch * len(self.dataset)
        return ((index, epoch_seed + index) for index in indices)


class TrajectorySampler(TrainingSampler):
    """Deal shuffled windows from distinct trajectories into each simultaneous global batch."""

    def __init__(self, dataset, batch_size, training, **kwargs):
        super().__init__(dataset, **kwargs)
        self.training = training
        self.width = batch_size * self.num_replicas
        self.groups = {}
        source = dataset.dataset
        for row, window in enumerate(source.index):
            self.groups.setdefault(window[:2], []).append(row)

    def __iter__(self):
        epoch = self.epoch if self.training else 0
        rng = random.Random(self.seed + epoch)
        groups = [rows.copy() for rows in self.groups.values()]
        for rows in groups:
            rng.shuffle(rows)
        heap = [(-len(rows), rng.random(), i) for i, rows in enumerate(groups)]
        heapq.heapify(heap)
        order = []
        while heap:
            batch = []
            while heap and len(batch) < self.width:
                _, _, group = heapq.heappop(heap)
                batch.append(group)
                order.append(groups[group].pop())
            for group in batch:
                if groups[group]:
                    heapq.heappush(heap, (-len(groups[group]), rng.random(), group))
        if not self.training:
            order.extend([-1] * (self.total_size - len(order)))
            return iter(order[self.rank:self.total_size:self.num_replicas])
        local = order[self.rank:self.total_size:self.num_replicas]
        epoch_seed = self.seed + self.epoch * len(self.dataset)
        return ((index, epoch_seed + index) for index in local[self.start_index:])


class BatchLoader(DataLoader):
    def _batches(self):
        return super().__iter__()

    def __iter__(self):
        return self._batches()


class TrainingLoader(BatchLoader):
    """Lightning checkpoints delivered batches. Worker prefetch can run ahead."""

    delivered = 0

    def __iter__(self):
        # This generator starts on the first next(), after Lightning sets the epoch.
        self.delivered = self.sampler.start_index // getattr(self, "logical_batch_size", self.batch_size)
        batches = super().__iter__()
        for batch in batches:
            self.delivered += 1
            yield batch

    def state_dict(self):
        return {"epoch": self.sampler.epoch, "batches": self.delivered}

    def load_state_dict(self, state):
        epoch, batches = state["epoch"], state["batches"]
        if not 0 <= batches <= len(self):
            raise ValueError("Saved batch position is outside the training epoch")
        self.sampler.set_epoch(epoch)
        self.sampler.start_index = batches * getattr(self, "logical_batch_size", self.batch_size)
        self.delivered = batches


class BlockBatchMixin:
    def __init__(self, *args, logical_batch_size, pin_logical, drop_logical, buffer_pool, **kwargs):
        self.logical_batch_size = logical_batch_size
        self.pin_logical = pin_logical
        self.drop_logical = drop_logical
        self._buffer_pool = buffer_pool
        self._assembler = None
        super().__init__(*args, **kwargs)

    def __len__(self):
        samples = len(self.sampler)
        return samples // self.logical_batch_size if self.drop_logical else math.ceil(samples / self.logical_batch_size)

    def _batches(self):
        if not self.close_buffers():
            raise RuntimeError("The previous buffer assembler is still reading")
        self._buffer_pool.prepare()
        blocks = DataLoader.__iter__(self)
        if self.drop_logical:
            consumed = self.sampler.start_index // self.logical_batch_size
            remaining = (len(self) - consumed) * (self.logical_batch_size // self.batch_size)
            blocks = islice(blocks, remaining)
        assembler = BackgroundBatchAssembler(blocks, self.logical_batch_size, self.pin_logical,
                                             self.drop_logical, False, self._buffer_pool)
        self._assembler = assembler
        try:
            yield from assembler
        finally:
            self.close_buffers()

    def close_buffers(self):
        if self._assembler is not None and not self._assembler.close():
            return False
        self._assembler = None
        return True


class BufferedLoader(BlockBatchMixin, BatchLoader):
    pass


class BufferedTrainingLoader(BlockBatchMixin, TrainingLoader):
    pass


class ValidationSampler(DistributedSampler):
    def __iter__(self):
        if self.shuffle:
            # Neighboring index entries are overlapping windows from one trajectory.
            # Keep the same mixed validation batches every epoch, including resumes.
            generator = torch.Generator().manual_seed(self.seed)
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        else:
            indices = list(range(len(self.dataset)))
        indices += [-1] * (self.total_size - len(indices))
        return iter(indices[self.rank:self.total_size:self.num_replicas])


class ActiveMatterDataModule(pl.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._buffered_loaders = []
        self._batch_buffers = BatchBufferPool()

    def setup(self, stage=None):
        if hasattr(self, "train_data"):
            return
        data = self.cfg["dataset"]
        common = dict(data_dir=data["path"], num_frames=data["num_frames"],
                      resolution=(data["resolution"], data["resolution"]), stride=1,
                      include_labels=False, cache=data["clean_cache"],
                      max_open_files=data["max_open_files"], rdcc_nbytes=data["cache_mb"] * 1024**2)
        self.train_data = PretrainingDataset(WellDatasetForJEPA(**common, split="train", noise_std=1.0),
                                            self.cfg["seed"], self.cfg["train"]["noise_device"] == "gpu")
        self.val_data = PretrainingDataset(WellDatasetForJEPA(**common, split="valid"), self.cfg["seed"])
        for split in (self.train_data, self.val_data):
            if split.dataset._C_total != data["num_chans"]:
                raise ValueError("Active matter inputs must contain the 11 physical channels")

    def _loader(self, dataset, training):
        options = self.cfg["loader"]
        batch_size = self.cfg["train"]["batch_size"]
        sampler_kwargs = dict(num_replicas=1, rank=0, shuffle=True,
                              seed=self.cfg["seed"], drop_last=training)
        if self.cfg["research"]["distinct_trajectories"]:
            sampler = TrajectorySampler(dataset, batch_size, training, **sampler_kwargs)
        else:
            sampler = (TrainingSampler if training else ValidationSampler)(dataset, **sampler_kwargs)
        if training and len(sampler) < batch_size:
            raise ValueError("The training split cannot supply a full batch")

        kwargs = dict(batch_size=batch_size, sampler=sampler, drop_last=training,
                      num_workers=options["workers"], pin_memory=options["pin_memory"],
                      generator=torch.Generator().manual_seed(self.cfg["seed"]))
        if options["workers"]:
            kwargs.update(persistent_workers=True, prefetch_factor=options["prefetch_factor"],
                          multiprocessing_context="spawn")
        if options["block_size"]:
            kwargs.update(batch_size=options["block_size"], drop_last=False, pin_memory=False,
                          logical_batch_size=batch_size, pin_logical=options["pin_memory"],
                          drop_logical=training, buffer_pool=self._batch_buffers)
            loader = (BufferedTrainingLoader if training else BufferedLoader)(dataset, **kwargs)
            self._buffered_loaders.append(loader)
            return loader
        return (TrainingLoader if training else DataLoader)(dataset, **kwargs)

    def train_dataloader(self):
        return self._loader(self.train_data, training=True)

    def val_dataloader(self):
        return self._loader(self.val_data, training=False)

    def teardown(self, stage=None):
        closed = [loader.close_buffers() for loader in self._buffered_loaders]
        if all(closed):
            for name in ("train_data", "val_data"):
                if hasattr(self, name):
                    getattr(self, name).dataset._close_all()
