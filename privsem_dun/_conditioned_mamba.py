# -*- coding: utf-8 -*-
"""
Formula-level text-conditioned Mamba core.

This file implements the equations discussed for spatial text-conditioned Mamba:

    Delta_t^spa = Delta_t + phi_Delta^spa(t_spa)
    B_t^spa     = B_t * sigma(phi_B^spa(t_spa))
    C_t^spa     = C_t * sigma(phi_C^spa(t_spa))

For stability, the multiplicative gates are implemented as 2 * sigmoid(.), so
zero-initialized text projections recover the original Mamba at initialization.

Put this file into: SS_UIE_model/text_conditioned_mh_mamba.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ._mamba import ExtendedMamba, tokens_to_features


class TextConditionedExtendedMamba(ExtendedMamba):
    """ExtendedMamba with direct text conditioning on selective-scan parameters.

    The parent ExtendedMamba already builds x_proj/dt_proj/A/B/C/D for spatial
    selective scan. This subclass keeps all original parameters and adds three
    text projections that directly modulate Delta, B and C before selective_scan.

    Args:
        text_dim: dimension of projected spatial text embedding.
        text_delta_scale: scale for additive Delta modulation. Keep small.
        enable_text_branch_ctx: additionally inject text into low-rank branch
            fusion context; this is zero-initialized and baseline-safe.
    """

    def __init__(
        self,
        *args,
        text_dim: int = 256,
        text_delta_scale: float = 0.05,
        enable_text_branch_ctx: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.text_dim = int(text_dim)
        self.text_delta_scale = float(text_delta_scale)
        self.enable_text_branch_ctx = bool(enable_text_branch_ctx)

        # phi_Delta^spa(t_spa): [B, k*d_inner_branch]
        self.spa_delta_proj = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.scan_count * self.d_inner_branch),
        )

        # phi_B^spa(t_spa): [B, k*d_state]
        self.spa_B_proj = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.scan_count * self.d_state),
        )

        # phi_C^spa(t_spa): [B, k*d_state]
        self.spa_C_proj = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.scan_count * self.d_state),
        )

        # Optional branch fusion context injection.
        self.spa_branch_ctx_proj = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.d_model),
        )

        self._reset_text_conditioning_parameters()

    def _reset_text_conditioning_parameters(self):
        # Baseline-preserving initialization:
        # Delta add = 0; B/C gates = 2*sigmoid(0)=1.
        for m in [
            self.spa_delta_proj[-1],
            self.spa_B_proj[-1],
            self.spa_C_proj[-1],
            self.spa_branch_ctx_proj[-1],
        ]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _normalize_text(self, spa_text: torch.Tensor | None, batch: int, dtype, device):
        if spa_text is None:
            return None
        if spa_text.dim() == 1:
            spa_text = spa_text.unsqueeze(0)
        if spa_text.shape[0] == 1 and batch > 1:
            spa_text = spa_text.repeat(batch, 1)
        if spa_text.shape[0] != batch:
            spa_text = spa_text[:batch]
            if spa_text.shape[0] < batch:
                pad = spa_text[-1:].repeat(batch - spa_text.shape[0], 1)
                spa_text = torch.cat([spa_text, pad], dim=0)
        return spa_text.to(device=device, dtype=dtype)

    def _apply_spatial_text_conditioning(self, dts, Bs, Cs, spa_text):
        """Apply the formula-level text modulation.

        dts: [B, k, d_inner_branch, L]
        Bs:  [B, k, d_state, L]
        Cs:  [B, k, d_state, L]
        """
        if spa_text is None:
            return dts, Bs, Cs

        Bsz, k, _, _ = dts.shape
        text = self._normalize_text(spa_text, Bsz, dts.dtype, dts.device)
        if text is None:
            return dts, Bs, Cs

        # Delta_t^spa = Delta_t + phi_Delta^spa(t_spa)
        delta_add = self.spa_delta_proj(text).view(Bsz, k, self.d_inner_branch, 1)
        dts = dts + self.text_delta_scale * delta_add

        # B_t^spa = B_t * sigma(phi_B^spa(t_spa)).
        # Use 2*sigmoid(.) to initialize to identity when phi=0.
        B_gate = 2.0 * torch.sigmoid(
            self.spa_B_proj(text).view(Bsz, k, self.d_state, 1)
        )
        C_gate = 2.0 * torch.sigmoid(
            self.spa_C_proj(text).view(Bsz, k, self.d_state, 1)
        )
        Bs = Bs * B_gate
        Cs = Cs * C_gate
        return dts, Bs, Cs

    def forward(self, hidden_states, x_size, spa_text: torch.Tensor | None = None):
        """Forward with optional spatial text conditioning.

        hidden_states: [B, L, D]
        x_size: (H, W)
        spa_text: [B, text_dim]
        return: [B, d_model, H, W]
        """
        batch, seqlen, dim = hidden_states.shape
        h, w = x_size

        def in_proj_function(hs):
            xz = rearrange(
                self.in_proj.weight @ rearrange(hs, "b l d -> d (b l)"),
                "d (b l) -> b d l",
                l=seqlen,
            )
            if self.in_proj.bias is not None:
                xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")
            return xz

        xz = in_proj_function(hidden_states)
        if not self.disable_z_branch:
            x, z = xz.chunk(2, dim=1)
        else:
            x, z = xz, None

        # Depthwise local mixing before scan.
        if self.conv_2d:
            x = rearrange(x, "b d (h w) -> b d h w", h=h, w=w)
        x = self.conv(x)
        if self.conv_2d:
            x = rearrange(x, "b d h w -> b d (h w)")
        else:
            x = x[..., :seqlen]
        x = self.act(x)

        # Scan transform: [B, k, Ck, L]
        x_scan = self.scan_transform.apply_scan_transform(x, x_size)
        k = self.scan_count

        # Generate Delta/B/C from image tokens.
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", x_scan, self.x_proj_weight)
        dts, Bs, Cs = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2
        )
        dts = torch.einsum(
            "b k r l, k d r -> b k d l",
            dts.view(batch, k, -1, seqlen),
            self.dt_projs_weight,
        )

        # =========================================================
        # Formula-level spatial-text conditioning.
        #   Delta_t^spa = Delta_t + phi_Delta^spa(t_spa)
        #   B_t^spa     = B_t * 2*sigmoid(phi_B^spa(t_spa))
        #   C_t^spa     = C_t * 2*sigmoid(phi_C^spa(t_spa))
        # =========================================================
        dts, Bs, Cs = self._apply_spatial_text_conditioning(dts, Bs, Cs, spa_text)

        xs = x_scan.float().view(batch, -1, seqlen)
        dts = dts.contiguous().float().view(batch, -1, seqlen)
        Bs = Bs.float().view(batch, k, -1, seqlen)
        Cs = Cs.float().view(batch, k, -1, seqlen)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        y_dir = self.selective_scan_fn(
            xs,
            dts,
            As,
            Bs,
            Cs,
            Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(batch, k, -1, seqlen)

        # Low-rank branch fusion, with optional text-conditioned context.
        branch_ctx = hidden_states.mean(dim=1)
        if self.enable_text_branch_ctx and spa_text is not None:
            text = self._normalize_text(
                spa_text, batch, branch_ctx.dtype, branch_ctx.device
            )
            branch_ctx = branch_ctx + 0.1 * torch.tanh(self.spa_branch_ctx_proj(text))
        y_dir = self.low_rank_branch_fuse(y_dir, branch_ctx)

        # Restore scan paths.
        y = self.scan_transform.restore_scan_transform(y_dir, x_size)
        y = rearrange(y, "b d l -> b l d")
        y = self.out_norm(y)

        if not self.disable_z_branch:
            z = rearrange(z, "b d l -> b l d")
            y = y * F.silu(z)

        y = tokens_to_features(y, x_size)
        out = self.out_conv(y)
        return out
