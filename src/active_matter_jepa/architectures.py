"""Encoders, readouts and predictors used in the paper."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .encoder_execution import chunk_inference, concatenate_chunks
from .models import ConvEncoder, ConvPredictor, ResidualBlock
from .pooling import adaptive_avg_pool1d, adaptive_avg_pool2d


class SpatialPeriodic(nn.Module):
    """Match the original convolution's padding widths, wrapping only x and y."""
    def __init__(self, conv):
        super().__init__()
        self.padding = tuple(conv._reversed_padding_repeated_twice)
        conv.padding = 0
        self.conv = conv

    def forward(self, x):
        x = F.pad(x, self.padding[:4], mode="circular") if x.ndim == 4 else F.pad(
            x, (*self.padding[:4], 0, 0), mode="circular")
        if len(self.padding) == 6 and any(self.padding[4:]):
            x = F.pad(x, (0, 0, 0, 0, *self.padding[4:]))
        return self.conv(x)


def periodic_convolutions(module):
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.Conv2d, nn.Conv3d)):
            if any(child._reversed_padding_repeated_twice):
                setattr(module, name, SpatialPeriodic(child))
        else:
            periodic_convolutions(child)


class FactorizedEncoder(nn.Module):
    """Shared frame CNN, followed by temporal attention at each compressed spatial site."""
    def __init__(self, dims, in_chans, num_frames, temporal_mean=False):
        super().__init__()
        c, d = dims[2], dims[-1]
        self.dims = dims
        self.spatial = nn.Sequential(nn.Conv2d(in_chans, dims[1], 4, 2, 1), nn.GELU(),
                                     nn.Conv2d(dims[1], c, 4, 2, 1), ResidualBlock(c, 2))
        self.reduce = nn.Sequential(nn.Conv2d(c, d, 2, 2), ResidualBlock(d, 2))
        self.time = None if temporal_mean else nn.MultiheadAttention(d, 4, batch_first=True)
        self.position = None if temporal_mean else nn.Parameter(torch.randn(num_frames, d) * .02)
        self.middle = nn.Identity()
        self.last = nn.Sequential(nn.Conv2d(d, d, 2, 2), ResidualBlock(d, 2),
                                  nn.Identity(), ResidualBlock(d, 2))

    @chunk_inference
    def forward(self, x, return_stages=False):
        if self.training and torch.is_grad_enabled() and x.size(0) >= 32 and x.size(2) in (8, 12, 16):
            # Frame CNN and temporal attention act independently on each clip.
            # Reassemble every clip before computing any batch-level objective.
            maps = [checkpoint(self._encode, clips, return_stages=return_stages,
                               use_reentrant=False) for clips in x.split(8)]
            return concatenate_chunks(maps)
        return self._encode(x, return_stages)

    def _encode(self, x, return_stages=False):
        b, _, t, _, _ = x.shape
        raw = self.spatial(x.transpose(1, 2).flatten(0, 1))
        early = raw.reshape(b, t, *raw.shape[1:]).transpose(1, 2)
        reduced = self.reduce(raw)
        _, d, h, w = reduced.shape
        tokens = reduced.reshape(b, t, d, h, w).permute(0, 3, 4, 1, 2).reshape(-1, t, d)
        if self.time is None:
            summary = tokens.mean(1)
        else:
            ordered = tokens + self.position
            if tokens.is_cuda and tokens.size(0) > 65535:
                # Each spatial site is independent. Bound older CUDA SDPA launches.
                pooled = torch.cat([
                    self.time(ordered[start:start + 32768, -1:],
                              ordered[start:start + 32768], tokens[start:start + 32768],
                              need_weights=False)[0]
                    for start in range(0, tokens.size(0), 32768)
                ], dim=0)
            else:
                pooled, _ = self.time(ordered[:, -1:], ordered, tokens, need_weights=False)
            summary = pooled[:, 0] + tokens.mean(1)
        middle = self.middle(summary.reshape(b, h, w, d).permute(0, 3, 1, 2))
        final = self.last(middle)
        return (final, (early, middle)) if return_stages else final


class PooledEncoder(nn.Module):
    def __init__(self, base, mode, channels, bins):
        super().__init__()
        self.base = base
        self.mode = mode
        self.bins = bins
        width = channels * bins
        self.dims = [*base.dims[:-1], width]
        self.head = nn.Conv2d(base.dims[-1], channels, 1)
        self.pool_scores = nn.Conv2d(channels, bins, 1, bias=False) if mode == "attention_readout" else None

    @chunk_inference
    def forward(self, context):
        dense = self.head(self.base(context))
        if self.mode == "attention_readout":
            weights = self.pool_scores(dense).flatten(2).softmax(dim=-1)
            output = weights @ dense.flatten(2).transpose(1, 2)
        elif self.mode == "grid_vector_readout":
            output = adaptive_avg_pool2d(dense, (2, 4))
        elif self.mode == "mean_readout":
            return dense.mean((-2, -1), keepdim=True)
        elif self.mode == "mean_std_readout":
            variance, mean = torch.var_mean(dense, dim=(-2, -1), unbiased=False)
            output = torch.stack((mean, (variance + 1e-6).sqrt()), dim=-1)
        else:
            ordered = dense.flatten(2).sort(dim=-1).values
            output = adaptive_avg_pool1d(ordered, self.bins)
        return output.reshape(dense.size(0), self.dims[-1], 1, 1)


def build_encoder(cfg):
    model = cfg["model"]
    data = cfg["dataset"]
    architecture = model["architecture"]
    vector = architecture in {
        "attention_readout", "grid_vector_readout", "mean_readout", "mean_std_readout", "quantile_readout",
    }
    backbone = model.get("readout_backbone", "factorized") if vector else architecture
    dims, channels, frames = model["dims"], data["num_chans"], data["num_frames"]
    if backbone == "conv":
        base = ConvEncoder(dims=dims, in_chans=channels, num_frames=frames,
                           num_res_blocks=model["num_res_blocks"])
    elif backbone in {"factorized", "factorized_mean"}:
        base = FactorizedEncoder(dims, channels, frames, temporal_mean=backbone == "factorized_mean")
        if cfg.get("research", {}).get("revision", 1) >= 2:
            periodic_convolutions(base)
    else:
        raise ValueError(f"Unknown encoder: {architecture}")

    if not vector:
        return base
    return PooledEncoder(base, architecture, model["readout_channels"], model["readout_bins"])


def build_predictor(encoder):
    if isinstance(encoder, PooledEncoder):
        width = encoder.dims[-1]
        return nn.Sequential(nn.Flatten(), nn.Linear(width, 128), nn.GELU(),
                             nn.Linear(128, width), nn.Unflatten(1, (width, 1, 1)))
    return ConvPredictor(list(reversed(encoder.dims))[:2])


def encode_views(encoder, context, target):
    # Factorized maps can share one forward pass; the loss batches are unchanged.
    if isinstance(encoder, FactorizedEncoder) and torch.is_grad_enabled():
        return encoder(torch.cat((context, target), dim=0)).split((len(context), len(target)), dim=0)
    return encoder(context), encoder(target)
