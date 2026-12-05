"""Feature transforms and Fourier filtering used by the unfolding backbone."""

import math
import numbers

import torch
from einops import rearrange
from timm.layers import DropPath
from torch import nn


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, seq_length=256, embedding_dim=512):
        super(LearnedPositionalEncoding, self).__init__()

        self.position_embeddings = nn.Parameter(
            torch.zeros(1, seq_length, embedding_dim)
        )  # 8x

    def forward(self, x, position_ids=None):

        position_embeddings = self.position_embeddings
        return x + position_embeddings


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GlobalFilter(nn.Module):
    def __init__(self, dim, h=14, w=8):
        super().__init__()
        self.complex_weight = nn.Parameter(
            torch.randn(h, h // 2 + 1, dim, 2, dtype=torch.float32) * 0.02
        )
        self.w = w
        self.h = h

    def forward(self, x, spatial_size=None):
        B, N, C = x.shape
        if spatial_size is None:
            a = b = int(math.sqrt(N))
        else:
            a, b = spatial_size

        x = x.view(B, a, b, C)
        x = x.to(torch.float32)

        x = torch.fft.rfft2(x, dim=(1, 2), norm="ortho")

        weight = torch.view_as_complex(self.complex_weight.clone().contiguous())
        x = x * weight
        x = torch.fft.irfft2(x, s=(a, b), dim=(1, 2), norm="ortho")

        x = x.reshape(B, N, C)

        return x


class FourierFilterLayer(nn.Module):
    def __init__(
        self,
        dim,
        mlp_ratio=4.0,
        drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        h=14,
        w=8,
    ):
        super(FourierFilterLayer, self).__init__()
        self.norm1 = norm_layer(dim)
        self.filter = GlobalFilter(dim, h=h, w=w)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x):
        x = x + self.drop_path(self.mlp(self.norm2(self.filter(self.norm1(x)))))
        return x


class FourierFilterBlock(nn.Module):
    def __init__(
        self, in_Channel, h, w, dropout_rate=0.0, mlp_ratio=4.0, norm_layer=nn.LayerNorm
    ):
        # input B,C,H,W
        super(FourierFilterBlock, self).__init__()
        self.h = h
        self.w = w
        H_Multi_W = h * w
        self.seq_length = H_Multi_W
        self.embedding_dim = in_Channel
        self.drop_rate = dropout_rate
        self.position_encoding = LearnedPositionalEncoding(
            self.seq_length, self.embedding_dim
        )
        self.pe_dropout = nn.Dropout(p=self.drop_rate)

        self.blocks = FourierFilterLayer(
            dim=self.embedding_dim,
            mlp_ratio=mlp_ratio,
            drop=self.drop_rate,
            drop_path=self.drop_rate,
            h=h,
            w=w,
        )
        self.norm = norm_layer(self.embedding_dim)

    def reshape_output(self, x):
        x = x.view(
            x.size(0),
            int(self.h),
            int(self.w),
            self.embedding_dim,
        )  # B,16,16,512
        x = x.permute(0, 3, 1, 2).contiguous()

        return x

    def forward(self, x):
        B, c, h, w = x.shape

        x = x.permute(0, 2, 3, 1).contiguous()  # B,c,h,w->B,h,w,c
        x = x.view(x.size(0), -1, c)  # B,16,16,512->B,16*16,512

        x = self.position_encoding(x)
        x = self.pe_dropout(x)
        x = self.blocks(x)

        x = self.norm(x)

        x = self.reshape_output(x)

        return x


def to_3d(x):
    return rearrange(x, "b c h w -> b (h w) c")


def to_4d(x, h, w):
    return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == "BiasFree":
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


def features_to_tokens(x, norm=None):
    B, C, H, W = x.shape
    x = x.view(B, C, -1).transpose(1, 2)
    if norm:
        x = norm(x)
    return x
