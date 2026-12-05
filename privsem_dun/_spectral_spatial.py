# -*- coding: utf-8 -*-
"""
Formula-level text-conditioned SF blocks for FM_Mamba / Mamba_SPECAT.

Main components:
1. SpatialTextConditionedMambaFormerBlock:
   spatial text directly modulates Delta/B/C of ExtendedMamba selective scan.
2. SpectralTextConditionedBandMamba:
   spectral text modulates band/channel state propagation along channel dimension.
3. TextGuidedCrossDomainFusion:
   dynamic fusion of Fourier, spatial-Mamba and spectral-BandMamba branches.
4. SpectralSpatialBlock:
   drop-in replacement for SF_Block, but forward requires spa_txt/spe_txt.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from einops import repeat

from ._conditioned_mamba import TextConditionedExtendedMamba
from ._fourier import FourierFilterBlock, LayerNorm, features_to_tokens
from ._mamba import selective_scan
from ._scan import ScanTransform


class SpatialTextConditionedMambaFormerBlock(nn.Module):
    """MambaFormerBlock whose Mamba core is conditioned by spatial text."""

    def __init__(
        self, dim, layernorm_type, scan_transform, text_dim=256, use_checkpoint=False
    ):
        super().__init__()
        self.norm1 = LayerNorm(dim, layernorm_type)
        self.mamba = TextConditionedExtendedMamba(
            d_model=dim,
            scan_transform=scan_transform,
            text_dim=text_dim,
            use_checkpoint=use_checkpoint,
            use_dir_mix=True,
            ctx_source="scan",
        )
        self.norm2 = LayerNorm(dim, layernorm_type)
        self.skip_scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor, spa_text: Optional[torch.Tensor] = None):
        if x.dtype == torch.float16:
            x = x.float()
        _, _, h, w = x.shape
        x_size = (h, w)
        pre_x = x
        x = self.mamba(features_to_tokens(self.norm1(x)), x_size, spa_text=spa_text)
        x = x + self.skip_scale * pre_x
        return self.norm2(x)


class SpectralTextConditionedBandMamba(nn.Module):
    """Spectral text-conditioned state propagation along channel/band tokens.

    Given x in [B, C, H, W], each channel is treated as a spectral/latent-band
    token z_lambda. We run a bidirectional selective scan along lambda and let
    spectral text modulate Delta/B/C:

        Delta_lambda^spe = Delta_lambda + phi_Delta^spe(t_spe)
        B_lambda^spe     = B_lambda * 2*sigmoid(phi_B^spe(t_spe))
        C_lambda^spe     = C_lambda * 2*sigmoid(phi_C^spe(t_spe))

    A token-wise gate implements:

        g_lambda^spe = sigmoid(phi_spe([z_lambda, t_spe, p_lambda]))

    implemented as a text-biased Conv1d gate over spectral tokens.
    """

    def __init__(
        self,
        channels: int,
        text_dim: int = 256,
        token_dim: int = 32,
        d_state: int = 16,
        dt_rank: int = 6,
        text_delta_scale: float = 0.05,
    ):
        super().__init__()
        self.channels = int(channels)
        self.text_dim = int(text_dim)
        self.token_dim = int(token_dim)
        self.d_state = int(d_state)
        self.dt_rank = int(dt_rank)
        self.K = 2
        self.text_delta_scale = float(text_delta_scale)

        # scalar channel token -> token_dim sequence features
        self.in_proj = nn.Conv1d(1, token_dim, kernel_size=1, bias=True)
        self.local_mix = nn.Sequential(
            nn.Conv1d(token_dim, token_dim, 3, padding=1, groups=token_dim, bias=True),
            nn.SiLU(),
            nn.Conv1d(token_dim, token_dim, 1, bias=True),
        )
        self.local_gamma = nn.Parameter(torch.tensor(0.0))

        self.pos_mlp = nn.Sequential(
            nn.Linear(1, 8), nn.SiLU(), nn.Linear(8, token_dim)
        )

        self.x_proj = nn.Parameter(
            torch.empty(self.K, self.dt_rank + 2 * self.d_state, token_dim)
        )
        nn.init.xavier_uniform_(self.x_proj)

        self.dt_proj_weight = nn.Parameter(torch.empty(self.K, token_dim, self.dt_rank))
        self.dt_proj_bias = nn.Parameter(torch.zeros(self.K, token_dim))
        nn.init.xavier_uniform_(self.dt_proj_weight)

        # S4-style A/D init.
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32),
            "n -> d n",
            d=self.K * token_dim,
        )
        self.A_logs = nn.Parameter(torch.log(A))
        self.A_logs._no_weight_decay = True
        self.Ds = nn.Parameter(torch.ones(self.K * token_dim))
        self.Ds._no_weight_decay = True

        # Text modulation of Delta/B/C.
        self.spe_delta_proj = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, self.K * token_dim)
        )
        self.spe_B_proj = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, self.K * self.d_state)
        )
        self.spe_C_proj = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, self.K * self.d_state)
        )

        # g_lambda^spe = sigma(phi([z_lambda, t_spe, p_lambda]))
        # We inject t_spe as token_dim bias and use Conv1d for per-lambda gates.
        self.spe_text_bias = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, token_dim)
        )
        self.lambda_gate = nn.Conv1d(token_dim, 1, kernel_size=1, bias=True)

        # scan output -> channel gate
        self.out_proj = nn.Conv1d(token_dim, 1, kernel_size=1, bias=True)
        self.out_norm = nn.LayerNorm(channels)
        self.res_scale = nn.Parameter(torch.tensor(0.0))

        self._reset_text_parameters()
        self.selective_scan = selective_scan

    def _reset_text_parameters(self):
        for mod in [
            self.spe_delta_proj[-1],
            self.spe_B_proj[-1],
            self.spe_C_proj[-1],
            self.spe_text_bias[-1],
        ]:
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
        nn.init.zeros_(self.lambda_gate.weight)
        nn.init.zeros_(self.lambda_gate.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _normalize_text(self, spe_text: torch.Tensor | None, batch: int, dtype, device):
        if spe_text is None:
            return None
        if spe_text.dim() == 1:
            spe_text = spe_text.unsqueeze(0)
        if spe_text.shape[0] == 1 and batch > 1:
            spe_text = spe_text.repeat(batch, 1)
        if spe_text.shape[0] != batch:
            spe_text = spe_text[:batch]
            if spe_text.shape[0] < batch:
                spe_text = torch.cat(
                    [spe_text, spe_text[-1:].repeat(batch - spe_text.shape[0], 1)],
                    dim=0,
                )
        return spe_text.to(device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, spe_text: Optional[torch.Tensor] = None):
        B, C, H, W = x.shape
        dtype = x.dtype

        # z_lambda: scalar token for each latent spectral/channel dimension.
        z_raw = x.mean(dim=(2, 3), keepdim=False).unsqueeze(1)  # [B,1,C]
        u = self.in_proj(z_raw)  # [B,D,C]

        # position p_lambda
        pos = torch.linspace(-1, 1, steps=C, device=x.device, dtype=u.dtype).view(
            1, C, 1
        )
        pe = self.pos_mlp(pos).permute(0, 2, 1).contiguous()  # [1,D,C]
        u = u + pe
        u = u + torch.tanh(self.local_gamma).to(u.dtype) * self.local_mix(u)

        text = self._normalize_text(spe_text, B, u.dtype, u.device)

        if text is not None:
            text_bias = self.spe_text_bias(text).unsqueeze(-1)  # [B,D,1]
            u_text = u + text_bias
        else:
            u_text = u

        # Bidirectional sequence.
        xsc = torch.stack([u_text, torch.flip(u_text, dims=[-1])], dim=1)  # [B,2,D,C]

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xsc, self.x_proj)
        dts, Bs, Cs = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2
        )
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_proj_weight)

        if text is not None:
            # Delta_lambda^spe = Delta_lambda + phi_Delta^spe(t_spe)
            delta_add = self.spe_delta_proj(text).view(B, self.K, self.token_dim, 1)
            dts = dts + self.text_delta_scale * delta_add
            # B/C multiplicative gates, identity at init.
            B_gate = 2.0 * torch.sigmoid(
                self.spe_B_proj(text).view(B, self.K, self.d_state, 1)
            )
            C_gate = 2.0 * torch.sigmoid(
                self.spe_C_proj(text).view(B, self.K, self.d_state, 1)
            )
            Bs = Bs * B_gate
            Cs = Cs * C_gate

        xs = xsc.float().view(B, -1, C)
        dts_f = dts.float().contiguous().view(B, -1, C)
        Bs_f = Bs.float().contiguous().view(B, self.K, -1, C)
        Cs_f = Cs.float().contiguous().view(B, self.K, -1, C)
        As = -torch.exp(self.A_logs.float())
        Ds = self.Ds.float()
        dt_bias = self.dt_proj_bias.float().view(-1)

        y = self.selective_scan(
            xs,
            dts_f,
            As,
            Bs_f,
            Cs_f,
            Ds,
            delta_bias=dt_bias,
            delta_softplus=True,
        ).view(B, self.K, self.token_dim, C)

        y = y[:, 0] + torch.flip(y[:, 1], dims=[-1])  # [B,D,C]

        # g_lambda^spe = sigma(phi([z_lambda, t_spe, p_lambda]))
        lambda_gate = 2.0 * torch.sigmoid(
            self.lambda_gate(u_text)
        )  # [B,1,C], identity at init
        y = y * lambda_gate

        gate = self.out_proj(y).squeeze(1)  # [B,C]
        gate = self.out_norm(gate).view(B, C, 1, 1)
        gate = torch.tanh(gate).to(dtype)

        # baseline-safe residual spectral modulation
        return x * (1.0 + torch.tanh(self.res_scale).to(dtype) * gate)


class TextGuidedCrossDomainFusion(nn.Module):
    """Text-guided fusion of frequency, spatial-Mamba and spectral-Mamba branches."""

    def __init__(self, channels: int, text_dim: int = 256, hidden: int = 128):
        super().__init__()
        self.channels = int(channels)
        self.text_dim = int(text_dim)
        self.branch_proj = nn.Sequential(
            nn.Linear(channels * 3 + text_dim * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        # equal weights at initialization
        nn.init.zeros_(self.branch_proj[-1].weight)
        nn.init.zeros_(self.branch_proj[-1].bias)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _pool(x):
        return x.mean(dim=(2, 3))

    def forward(self, f_freq, f_spa, f_spe, spa_text=None, spe_text=None):
        B, C, _, _ = f_freq.shape
        if spa_text is None:
            spa_text = torch.zeros(
                B, self.text_dim, device=f_freq.device, dtype=f_freq.dtype
            )
        if spe_text is None:
            spe_text = torch.zeros(
                B, self.text_dim, device=f_freq.device, dtype=f_freq.dtype
            )
        if spa_text.dtype != f_freq.dtype:
            spa_text = spa_text.to(dtype=f_freq.dtype)
            spe_text = spe_text.to(dtype=f_freq.dtype)

        desc = torch.cat(
            [
                self._pool(f_freq),
                self._pool(f_spa),
                self._pool(f_spe),
                spa_text,
                spe_text,
            ],
            dim=1,
        )
        w = torch.softmax(self.branch_proj(desc), dim=1)  # [B,3]
        out = (
            w[:, 0].view(B, 1, 1, 1) * f_freq
            + w[:, 1].view(B, 1, 1, 1) * f_spa
            + w[:, 2].view(B, 1, 1, 1) * f_spe
        )
        # residual projection starts at zero, so initial output is pure weighted fusion.
        out = out + self.out_proj(out)
        return out, w


class SpectralSpatialUnit(nn.Module):
    """Three-branch text-conditioned SF unit.

    Branches:
      1) Fourier/frequency branch: FourierFilterBlock
      2) Spatial text-conditioned Mamba branch: Delta/B/C modulated by spatial text
      3) Spectral text-conditioned Band Mamba branch: Delta/B/C/g_lambda modulated by spectral text
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        drop_path,
        H,
        W,
        text_dim=256,
        layernorm_type="WithBias",
        use_checkpoint=False,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.H = H
        self.W = W
        self.text_dim = text_dim

        self.Spec_block = FourierFilterBlock(in_channels, H, W, dropout_rate=drop_path)

        scan_transform = ScanTransform(
            in_channels=in_channels,
            scan_type="phase_interleave",
            scan_count=4,
            merge_method="concate",
            phase_step=2,
            phase_axis="x",
            phase_snake=True,
            phase_order_list=[[0, 1], [1, 0], [0, 1], [1, 0]],
            dwconv_mode="pre",
            kernel_list=[1, 3, 5, 7],
        )

        self.mh_mamba = SpatialTextConditionedMambaFormerBlock(
            dim=in_channels,
            layernorm_type=layernorm_type,
            scan_transform=scan_transform,
            text_dim=text_dim,
            use_checkpoint=use_checkpoint,
        )

        self.spectral_mamba = SpectralTextConditionedBandMamba(
            channels=in_channels,
            text_dim=text_dim,
            token_dim=min(64, max(16, in_channels // 2)),
            d_state=16,
            dt_rank=6,
        )

        # Keep original conv1_1 name for partial pretrained loading.
        self.conv1_1 = nn.Conv2d(in_channels, in_channels * 2, kernel_size=1, bias=True)
        self.conv_spe = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=True)
        self.fusion = TextGuidedCrossDomainFusion(in_channels, text_dim=text_dim)

    def forward(
        self,
        x,
        spa_text: Optional[torch.Tensor] = None,
        spe_text: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        spec_x, mamba_x = torch.split(
            self.conv1_1(x), (self.in_channels, self.in_channels), dim=1
        )
        spe_x = self.conv_spe(x)

        # Frequency branch.
        spec_x = self.Spec_block(spec_x) + spec_x

        # Spatial text-conditioned Mamba branch: text enters Delta/B/C.
        mamba_x = self.mh_mamba(mamba_x, spa_text=spa_text) + mamba_x

        # Spectral text-conditioned Band-Mamba branch: text enters Delta/B/C/g_lambda.
        spe_x = self.spectral_mamba(spe_x, spe_text=spe_text) + spe_x

        fusion_x, weights = self.fusion(
            spec_x, mamba_x, spe_x, spa_text=spa_text, spe_text=spe_text
        )
        out = x + fusion_x
        if return_aux:
            return out, {"fusion_weights": weights}
        return out


class SpectralSpatialBlock(nn.Module):
    """Stack of SpectralSpatialUnit."""

    def __init__(
        self,
        in_channels,
        out_channels,
        num_blocks=1,
        drop_path=0.0,
        H=128,
        W=128,
        text_dim=256,
        layernorm_type="WithBias",
        use_checkpoint=False,
        **kwargs,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                SpectralSpatialUnit(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    drop_path=drop_path,
                    H=H,
                    W=W,
                    text_dim=text_dim,
                    layernorm_type=layernorm_type,
                    use_checkpoint=use_checkpoint,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        x,
        spa_text: Optional[torch.Tensor] = None,
        spe_text: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        mask=None,
    ):
        aux_list = []
        for block in self.blocks:
            if return_aux:
                x, aux = block(x, spa_text=spa_text, spe_text=spe_text, return_aux=True)
                aux_list.append(aux)
            else:
                x = block(x, spa_text=spa_text, spe_text=spe_text, return_aux=False)
        if return_aux:
            return x, aux_list
        return x
