"""Bound independent encoder execution without changing loss or probe batches."""

from functools import wraps

import torch


def concatenate_chunks(values):
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(values, dim=0)
    if isinstance(first, tuple):
        return tuple(concatenate_chunks([value[i] for value in values]) for i in range(len(first)))
    if isinstance(first, list):
        return [concatenate_chunks([value[i] for value in values]) for i in range(len(first))]
    raise TypeError(f"Unsupported encoder output: {type(first).__name__}")


def chunk_inference(forward):
    """All encoders here act independently on clips; retain their output order."""
    @wraps(forward)
    def bounded(self, x, *args, **kwargs):
        if torch.is_grad_enabled() or x.size(0) <= 8:
            return forward(self, x, *args, **kwargs)
        return concatenate_chunks([forward(self, part, *args, **kwargs) for part in x.split(8)])
    return bounded
