"""Bounded CPU assembly overlapped with training; CUDA events protect reuse."""

import queue
import threading
import time

import torch


def allocate_batch_buffers(block, count, pin_memory):
    if isinstance(block, dict):
        return {key: allocate_batch_buffers(value, count, pin_memory and key != "_gpu_augment")
                for key, value in block.items()}
    if not isinstance(block, torch.Tensor):
        raise TypeError(f"Unsupported collated batch field: {type(block).__name__}")
    return torch.empty((count, *block.shape[1:]), dtype=block.dtype, pin_memory=pin_memory)


def copy_batch_block(destination, block, start, count):
    if isinstance(block, dict):
        for key, value in block.items():
            copy_batch_block(destination[key], value, start, count)
    else:
        destination[start:start + count].copy_(block)


def trim_batch_buffers(batch, count):
    if isinstance(batch, dict):
        return {key: trim_batch_buffers(value, count) for key, value in batch.items()}
    return batch[:count]


def prepare_batch_buffers(storage, block, count, pin_memory):
    """Reuse storage, exposing only the current split's fields and metadata."""
    if isinstance(block, dict):
        storage = {} if storage is None else storage
        fields = {}
        for key, value in block.items():
            storage[key], fields[key] = prepare_batch_buffers(
                storage.get(key), value, count, pin_memory and key != "_gpu_augment")
        return storage, fields
    if not isinstance(block, torch.Tensor):
        raise TypeError(f"Unsupported collated batch field: {type(block).__name__}")
    shape = (count, *block.shape[1:])
    if storage is None or storage.shape != shape or storage.dtype != block.dtype:
        storage = allocate_batch_buffers(block, count, pin_memory)
    return storage, storage


class _Slot:
    def __init__(self):
        self.storage = None
        self.transfer_done = None


class BatchBufferPool:
    """Two slots shared by training, validation and subsequent epochs."""

    def __init__(self):
        self.free = queue.Queue()
        self.active = None
        for _ in range(2):
            self.free.put_nowait(_Slot())

    def prepare(self):
        # Only one producer may use the pool. Stop any previous iterator before
        # resetting workers or reusing its slots for another split/epoch.
        if self.active is not None and not self.active.close():
            raise RuntimeError("Previous CPU assembler has not stopped; cannot share its buffers")
        if self.free.qsize() != 2:
            raise RuntimeError("CPU buffers are still leased to an untransferred batch")


class _Lease:
    def __init__(self, owner, slot):
        self.owner = owner
        self.slot = slot
        self.released = False

    def release(self, device=None):
        if self.released:
            return
        if device is not None and device.type == "cuda":
            # Recorded by the consumer on its transfer/augmentation stream.
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            self.slot.transfer_done = event
        self.released = True
        self.owner.free.put_nowait(self.slot)


class _Failure:
    def __init__(self, error):
        self.error = error


_END = object()


class BackgroundBatchAssembler:
    """One CPU producer using the data module's two reusable full-batch slots.

    Only the producer advances the worker iterator. A slot remains leased until
    the trainer has consumed its CPU metadata and enqueued all device copies.
    The producer waits on that slot's CUDA event before writing it again.
    Prefetch never advances the checkpoint's delivered-batch cursor.
    """

    def __init__(self, blocks, count, pin_memory, drop_last, profile, pool):
        self.blocks = blocks
        self.count = count
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.profile = profile
        self.pool = pool
        self.stop = threading.Event()
        self.free = pool.free
        self.ready = queue.Queue(maxsize=2)
        pool.active = self
        self.thread = threading.Thread(target=self._produce, name="jepa-batch-assembly", daemon=True)
        self.thread.start()

    def _publish(self, value):
        while not self.stop.is_set():
            try:
                self.ready.put(value, timeout=.1)
                return True
            except queue.Full:
                pass
        return False

    def _acquire(self):
        while not self.stop.is_set():
            try:
                return self.free.get(timeout=.1)
            except queue.Empty:
                pass
        return None

    def _produce(self):
        slot = None
        try:
            exhausted = False
            while not exhausted and not self.stop.is_set():
                begun = time.perf_counter()
                slot = self._acquire()
                if slot is None:
                    return
                if slot.transfer_done is not None:
                    slot.transfer_done.synchronize()
                    slot.transfer_done = None
                reuse_wait = time.perf_counter() - begun
                filled = 0
                worker_wait = allocation = copying = 0.0
                while filled < self.count and not self.stop.is_set():
                    begun = time.perf_counter()
                    try:
                        block = next(self.blocks)
                    except StopIteration:
                        exhausted = True
                        break
                    worker_wait += time.perf_counter() - begun
                    size = len(block["context"])
                    if filled + size > self.count:
                        raise ValueError("Worker blocks must divide the logical training batch")
                    if filled == 0:
                        begun = time.perf_counter()
                        slot.storage, fields = prepare_batch_buffers(
                            slot.storage, block, self.count, self.pin_memory)
                        allocation += time.perf_counter() - begun
                    begun = time.perf_counter()
                    copy_batch_block(slot.storage, block, filled, size)
                    copying += time.perf_counter() - begun
                    filled += size
                    del block
                if self.stop.is_set():
                    return
                if filled and (filled == self.count or not self.drop_last):
                    # A fresh dictionary: Lightning may pop timing/recipe keys.
                    # Validation must not inherit training's _gpu_augment recipe.
                    batch = trim_batch_buffers(fields, filled)
                    batch["_cpu_buffer_lease"] = _Lease(self.pool, slot)
                    if self.profile:
                        batch.update(_profile_block_wait_s=worker_wait,
                                     _profile_buffer_alloc_s=allocation,
                                     _profile_buffer_copy_s=copying,
                                     _profile_buffer_reuse_wait_s=reuse_wait)
                    if not self._publish(batch):
                        return
                    slot = None  # The published lease now owns the slot.
                else:
                    self.free.put_nowait(slot)
                    slot = None
        except BaseException as error:
            self._publish(_Failure(error))
        finally:
            if slot is not None:
                # An unfinished block/partial batch was never delivered.
                self.free.put_nowait(slot)
            self._publish(_END)

    def __iter__(self):
        return self

    def __next__(self):
        while not self.stop.is_set():
            try:
                value = self.ready.get(timeout=.1)
            except queue.Empty:
                if not self.thread.is_alive():
                    raise RuntimeError("CPU batch assembler ended without an end marker")
                continue
            if value is _END:
                raise StopIteration
            if isinstance(value, _Failure):
                raise value.error
            return value
        raise StopIteration

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        # Discard queued batches which never reached transfer. A delivered batch
        # keeps its own lease; its storage is never recycled by this cleanup.
        while True:
            try:
                batch = self.ready.get_nowait()
            except queue.Empty:
                break
            if isinstance(batch, dict):
                lease = batch.pop("_cpu_buffer_lease", None)
                if lease is not None:
                    lease.release()
        stopped = not self.thread.is_alive()
        if stopped and self.pool.active is self:
            self.pool.active = None
        return stopped
