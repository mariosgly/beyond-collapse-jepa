# Extracted from helenqu/physical-representation-learning. See PROVENANCE.json.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .encoder_execution import chunk_inference

# B = batch size, C = channels at the current layer, T = frames, H/W = height/width.
# *S stands for the axes (T, H, W) in a 3D block or (H, W) in a 2D block.

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))  # (C,)
        self.bias = nn.Parameter(torch.zeros(normalized_shape))  # (C,)
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            # (B, *S, C) -> (B, *S, C), normalizing over C at each position.
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)  # (B, C, *S) -> (B, 1, *S)
            s = (x - u).pow(2).mean(1, keepdim=True)  # (B, C, *S) -> (B, 1, *S)
            x = (x - u) / torch.sqrt(s + self.eps)  # (B, C, *S), broadcasting over C
            weight_expanded = self.weight.view(self.weight.shape[0], *([1] * (x.dim() - 2)))  # (C, 1, 1, 1) or (C, 1, 1)
            bias_expanded = self.bias.view(self.bias.shape[0], *([1] * (x.dim() - 2)))  # same shape as weight_expanded
            x = weight_expanded * x + bias_expanded  # (B, C, *S)
            return x  # (B, C, *S)

class ResidualBlock(nn.Module):
    def __init__(self, embed_dim, num_spatial_dims=3, layer_scale_init_value=1e-6, drop_path=0.):
        super().__init__()
        self.num_spatial_dims = num_spatial_dims

        self.conv = nn.Conv3d(embed_dim, embed_dim, kernel_size=7, padding=3, groups=embed_dim) if num_spatial_dims == 3 else nn.Conv2d(embed_dim, embed_dim, kernel_size=7, padding=3, groups=embed_dim)
        self.norm = LayerNorm(embed_dim, data_format="channels_last")
        self.pwconv1 = nn.Linear(embed_dim, 4 * embed_dim) # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * embed_dim, embed_dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((embed_dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = nn.Identity()
        if drop_path > 0:
            from timm.models.layers import DropPath

            self.drop_path = DropPath(drop_path)

    def forward(self, x):
        input = x  # (B, C, *S), saved for the residual addition
        x = self.conv(x)  # (B, C, *S) -> (B, C, *S) with kernel 7 and padding 3
        x = x.permute(0, 2, 3, 4, 1) if self.num_spatial_dims == 3 else x.permute(0, 2, 3, 1)  # (B, C, *S) -> (B, *S, C)
        x = self.norm(x)  # (B, *S, C)
        x = self.pwconv1(x)  # (B, *S, C) -> (B, *S, 4C)
        x = self.act(x)  # (B, *S, 4C)
        x = self.pwconv2(x)  # (B, *S, 4C) -> (B, *S, C)
        if self.gamma is not None:
            x = self.gamma * x  # (C,) broadcasts over (B, *S, C)
        x = x.permute(0, 4, 1, 2, 3) if self.num_spatial_dims == 3 else x.permute(0, 3, 1, 2)  # (B, *S, C) -> (B, C, *S)

        x = input + self.drop_path(x)  # both branches have shape (B, C, *S)
        return x  # (B, C, *S)

class ConvEncoder(nn.Module):
    def __init__(self,
                 in_chans=2,
                 num_res_blocks=[3, 3, 9, 3],
                 dims=[96, 192, 384, 768],
                 num_frames=4):
        super().__init__()
        stem = nn.Sequential(
            # (B, in_chans, T, H, W) -> (B, dims[0], T, H, W)
            nn.Conv3d(in_chans, dims[0], kernel_size=(1, 4, 4), padding='same'),
            LayerNorm(dims[0], data_format="channels_first"),  # (B, dims[0], T, H, W)
        )

        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(stem)
        self.num_frames = num_frames

        if num_frames == 16:
            for i in range(len(dims)-1):
                self.downsample_layers.append(
                    nn.Sequential(
                        LayerNorm(dims[i], data_format="channels_first"),  # (B, dims[i], T, H, W)
                        # -> (B, dims[i+1], T//2, H//2, W//2). Four halvings take T from 16 to 1.
                        nn.Conv3d(in_channels=dims[i], out_channels=dims[i+1], kernel_size=2, stride=2)
                    )
                )
    
            self.res_blocks = nn.ModuleList()
            for i in range(len(dims)):
                self.res_blocks.append(
                    nn.Sequential(
                        *[ResidualBlock(dims[i], num_spatial_dims=3 if i < len(dims)-1 else 2) for _ in range(num_res_blocks[i])]
                    )
                )

        elif num_frames in (4, 8, 12):
            for i in range(3):
                if num_frames == 8:
                    # Consume all eight frames: 8 -> 4 -> 2 -> 1.
                    stride = kernel_size = 2
                elif num_frames == 12:
                    # Consume all twelve frames: 12 -> 6 -> 3 -> 1.
                    stride = (2 if i < 2 else 3, 2, 2)
                    kernel_size = stride
                else:
                    stride = 2 if i % 2 == 0 else (1, 2, 2)
                    kernel_size = 2 if i % 2 == 0 else (1, 2, 2)
                self.downsample_layers.append(
                    nn.Sequential(
                        LayerNorm(dims[i], data_format="channels_first"),  # (B, dims[i], T, H, W)
                        # Halve space; reduce time to one before the 2D stages.
                        nn.Conv3d(in_channels=dims[i], out_channels=dims[i+1], kernel_size=kernel_size, stride=stride)
                    )
                )
            for i in range(3, len(dims)-1): # downsample spatial only
                self.downsample_layers.append(
                    nn.Sequential(
                        LayerNorm(dims[i], data_format="channels_first"),  # (B, dims[i], H, W)
                        # -> (B, dims[i+1], H//2, W//2)
                        nn.Conv2d(in_channels=dims[i], out_channels=dims[i+1], kernel_size=2, stride=2)
                    )
                )
            
            self.res_blocks = nn.ModuleList()
            for i in range(len(dims)):
                self.res_blocks.append(
                    nn.Sequential(
                        *[ResidualBlock(dims[i], num_spatial_dims=3 if i < 3 else 2) for _ in range(num_res_blocks[i])]
                    )
                )

        else:
            raise ValueError(f"Currently supports 4, 8, 12 and 16 frames, input num_frames: {num_frames}")
        
        self.dims = dims

    @chunk_inference
    def forward(self, x, return_stages=False, **kwargs):
        # Shape after each stage for configs/active_matter.yaml, starting at (B, 11, 4, 224, 224)
        #   0  (B,  16, 4, 224, 224)   stem
        #   1  (B,  32, 2, 112, 112)   halve T, H and W
        #   2  (B,  64, 2,  56,  56)   halve H and W
        #   3  (B, 128,     28,  28)   halve T, H and W, then squeeze T=1
        #   4  (B, 128,     14,  14)   2D convolution halves H and W
        stages = []
        for i in range(len(self.dims)):
            x = self.downsample_layers[i](x)  # (B, dims[i], T, H, W) in 3D or (B, dims[i], H, W) in 2D
            x = x.squeeze(2)  # (B, C, 1, H, W) -> (B, C, H, W) when time reaches one frame
            if self.num_frames in (8, 12, 16) and i < 2 and self.training and torch.is_grad_enabled():
                # Recompute high-resolution activations to keep eight simultaneous windows for the loss.
                for block in self.res_blocks[i]:
                    x = checkpoint(block, x, use_reentrant=False)
            else:
                x = self.res_blocks[i](x)
            if return_stages and i in (2, 3):
                stages.append(x)
        return (x, stages) if return_stages else x

class ConvPredictor(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.scale_factor = 2

        # C = dims[0] here, the encoder's final channel count. H and W are the latent map dimensions.
        self.conv = nn.Sequential(
            # (B, C, H, W) -> (B, 2C, H+1, W+1) since kernel 2 has one pixel of padding on each side
            nn.Conv2d(dims[0], dims[0]*self.scale_factor, kernel_size=2, padding=1),
            ResidualBlock(dims[0]*self.scale_factor, num_spatial_dims=2),  # (B, 2C, H+1, W+1)
            # (B, 2C, H+1, W+1) -> (B, C, H, W) with kernel 2 and no padding
            nn.Conv2d(dims[0]*self.scale_factor, dims[0], kernel_size=2)
        )

    def forward(self, x):
        x = self.conv(x)  # configured path: (B, 128, 14, 14) -> (B, 256, 15, 15) -> (B, 128, 14, 14)
        return x  # (B, C, H, W)
