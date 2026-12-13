"""Adaptive averaging using reductions supported by strict CUDA determinism."""

import torch


def _average_axis(value, output_size, axis):
    """Use ATen's floor(start)/ceil(end) bins, including overlapping bins."""
    if not isinstance(output_size, int) or output_size < 1:
        raise ValueError("Adaptive pooling output sizes must be positive integers")
    axis %= value.ndim
    length = value.shape[axis]
    if length < 1:
        raise ValueError("Cannot pool an empty spatial dimension")
    if length == output_size:
        return value
    bins = []
    for index in range(output_size):
        start = index * length // output_size
        end = ((index + 1) * length + output_size - 1) // output_size
        bins.append(value.narrow(axis, start, end - start).mean(dim=axis))
    return torch.stack(bins, dim=axis)


def adaptive_avg_pool1d(value, output_size):
    return _average_axis(value, output_size, -1)


def adaptive_avg_pool2d(value, output_size):
    """Pool the last two axes; preserve any leading batch/channel/time axes."""
    height, width = (output_size, output_size) if isinstance(output_size, int) else output_size
    # Rectangular-bin means are separable. No adaptive-pooling CUDA backward,
    # atomic scatter, in-place writes, or global determinism changes are used.
    return _average_axis(_average_axis(value, width, -1), height, -2)
