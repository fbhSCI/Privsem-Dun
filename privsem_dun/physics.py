# -*- coding: utf-8 -*-
"""Physics operators for TR-SSTV / TR-SIGMamba self-supervised CASSI training.

The functions here use the same shifted-sum SD-CASSI convention as the common
`init_meas` implementation: x [B,C,H,W] -> y [B,1,H,W + shift*(C-1)].
They are used inside the unfolding model where an explicit adjoint gradient is
needed at every stage.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def _expand_mask(
    mask: torch.Tensor, b: int, c: int, h: int, w: int, dtype, device
) -> torch.Tensor:
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).repeat(c, 1, 1)
    if mask.ndim == 3:
        if mask.shape[0] != c and mask.shape[-1] == c:
            mask = mask.permute(2, 0, 1).contiguous()
        if mask.shape[0] == 1:
            mask = mask.repeat(c, 1, 1)
        mask = mask.unsqueeze(0)
    if mask.ndim == 4:
        pass
    else:
        raise ValueError(
            f"Unsupported mask ndim {mask.ndim}, shape={tuple(mask.shape)}"
        )
    mask = mask.to(device=device, dtype=dtype)
    if mask.shape[0] == 1 and b > 1:
        mask = mask.repeat(b, 1, 1, 1)
    if mask.shape[1] != c:
        raise ValueError(f"Mask channel mismatch: mask={tuple(mask.shape)}, C={c}")
    # Crop/pad to target H,W.
    mh, mw = mask.shape[-2], mask.shape[-1]
    if mh < h or mw < w:
        mask = F.pad(mask, (0, max(0, w - mw), 0, max(0, h - mh)), mode="replicate")
    mask = mask[:, :, :h, :w]
    return torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0).contiguous()


def cassi_forward_op(
    x: torch.Tensor, mask: torch.Tensor, shift_step: int = 2
) -> torch.Tensor:
    """Forward SD-CASSI operator A(x)."""
    if x.ndim != 4:
        raise ValueError(f"x must be [B,C,H,W], got {tuple(x.shape)}")
    b, c, h, w = x.shape
    mask = _expand_mask(mask, b, c, h, w, x.dtype, x.device)
    y = x.new_zeros((b, 1, h, w + shift_step * (c - 1)))
    coded = x * mask
    for band in range(c):
        s = band * shift_step
        y[:, 0, :, s : s + w] += coded[:, band]
    return torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0)


def cassi_adjoint_op(
    y: torch.Tensor, mask: torch.Tensor, width: int, bands: int, shift_step: int = 2
) -> torch.Tensor:
    """Adjoint SD-CASSI operator A^T(y)."""
    if y.ndim == 3:
        y = y.unsqueeze(1)
    if y.ndim != 4 or y.shape[1] != 1:
        raise ValueError(f"y must be [B,1,H,Wm], got {tuple(y.shape)}")
    b, _, h, wm = y.shape
    mask = _expand_mask(mask, b, bands, h, width, y.dtype, y.device)
    x = y.new_zeros((b, bands, h, width))
    for band in range(bands):
        s = band * shift_step
        crop = y[:, 0, :, s : s + width]
        if crop.shape[-1] != width:
            crop = F.pad(crop, (0, width - crop.shape[-1]), mode="replicate")
        x[:, band] = crop * mask[:, band]
    return torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)


def shift_back_init(
    y: torch.Tensor,
    mask: torch.Tensor,
    width: int,
    bands: int,
    shift_step: int = 2,
    eps: float = 1e-4,
) -> torch.Tensor:
    """A simple normalized adjoint / shift-back initialization."""
    if y.ndim == 3:
        y = y.unsqueeze(1)
    b, _, h, _ = y.shape
    mask_e = _expand_mask(mask, b, bands, h, width, y.dtype, y.device)
    x = y.new_zeros((b, bands, h, width))
    denom = mask_e.abs().clamp_min(eps)
    for band in range(bands):
        s = band * shift_step
        crop = y[:, 0, :, s : s + width]
        if crop.shape[-1] != width:
            crop = F.pad(crop, (0, width - crop.shape[-1]), mode="replicate")
        x[:, band] = crop / denom[:, band]
    return torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def hsi_to_rgb_simple(
    x: torch.Tensor, band_indices: Tuple[int, int, int] | None = None
) -> torch.Tensor:
    """Project HSI to pseudo RGB. This mirrors the project convention used in prior scripts."""
    b, c, h, w = x.shape
    if band_indices is None:
        # R,G,B roughly long/middle/short visible. Keep identical to previous code style.
        band_indices = (
            min(c - 1, int(c * 0.70)),
            min(c - 1, int(c * 0.45)),
            min(c - 1, int(c * 0.20)),
        )
    rgb = x[:, list(band_indices)]
    rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
    return rgb.clamp(0.0, 1.0)


def rgb_backproject_simple(
    rgb_residual: torch.Tensor,
    bands: int,
    band_indices: Tuple[int, int, int] | None = None,
) -> torch.Tensor:
    """Adjoint of the simple band-pick RGB projection.

    It places RGB residuals back to the corresponding spectral bands and applies
    a small smoothing over band dimension to avoid impulsive updates.
    """
    b, _, h, w = rgb_residual.shape
    if band_indices is None:
        band_indices = (
            min(bands - 1, int(bands * 0.70)),
            min(bands - 1, int(bands * 0.45)),
            min(bands - 1, int(bands * 0.20)),
        )
    out = rgb_residual.new_zeros((b, bands, h, w))
    for i, idx in enumerate(band_indices):
        out[:, idx] += rgb_residual[:, i]
    # smooth to neighboring bands so RGB constraint does not only affect 3 bands
    if bands >= 5:
        kernel = torch.tensor(
            [0.10, 0.20, 0.40, 0.20, 0.10], dtype=out.dtype, device=out.device
        ).view(1, 1, 5)
        z = out.permute(0, 2, 3, 1).reshape(-1, 1, bands)
        z = F.pad(z, (2, 2), mode="replicate")
        z = F.conv1d(z, kernel)
        out = z.reshape(b, h, w, bands).permute(0, 3, 1, 2).contiguous()
    return out


def spatial_gradients(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return dx, dy


def spectral_gradient(x: torch.Tensor) -> torch.Tensor:
    return x[:, 1:] - x[:, :-1]
