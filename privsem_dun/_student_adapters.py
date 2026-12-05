"""Spectral priors, wavelength conditioning and cross-stage residual adapters."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from ._spectral_spatial import SpectralTextConditionedBandMamba


class RGBSpectralPrior(nn.Module):
    """Build a spectral cube from RGB only, with a zero-init learned residual."""

    def __init__(self, bands: int = 28, hidden: int = 48):
        super().__init__()
        self.bands = int(bands)
        self.correction = nn.Sequential(
            nn.Conv2d(3 + self.bands, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, self.bands, 1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.log_mix = nn.Parameter(torch.tensor(-3.0))

    def _interpolated_rgb_cube(self, rgb: torch.Tensor) -> torch.Tensor:
        # Visible bands progress approximately from B through G to R.
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        t = torch.linspace(0.0, 1.0, self.bands, device=rgb.device, dtype=rgb.dtype)
        short = b + (g - b) * (t[: self.bands // 2] / 0.5).view(1, -1, 1, 1)
        long_t = t[self.bands // 2 :]
        long = g + (r - g) * ((long_t - 0.5) / 0.5).view(1, -1, 1, 1)
        return torch.cat([short, long], dim=1).clamp(0, 1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        base = self._interpolated_rgb_cube(rgb.clamp(0, 1))
        delta = 0.15 * torch.tanh(self.correction(torch.cat([rgb, base], dim=1)) / 0.15)
        mix = torch.sigmoid(self.log_mix).clamp(0.0, 0.25)
        return (base + mix * delta).clamp(0, 1)


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _spectral_basis(rank: int, bands: int) -> torch.Tensor:
    """Smooth deterministic atoms provide a live path at zero-output init."""
    wavelength = torch.linspace(-1.0, 1.0, bands)
    candidates = [
        torch.ones_like(wavelength),
        wavelength,
        wavelength.square() - wavelength.square().mean(),
    ]
    harmonic = 1
    while len(candidates) < rank:
        candidates.append(torch.sin(math.pi * harmonic * wavelength))
        if len(candidates) < rank:
            candidates.append(torch.cos(math.pi * harmonic * wavelength))
        harmonic += 1
    basis = torch.stack(candidates[:rank], dim=0)
    return F.normalize(basis, dim=-1, eps=1e-6)


class CrossStageResidualAdapter(nn.Module):
    """Observation-driven low-rank and dense correction shared by all stages."""

    def __init__(
        self,
        bands: int = 28,
        text_dim: int = 256,
        stages: int = 3,
        rank: int = 8,
        hidden: int = 40,
        max_residual: float = 0.12,
    ) -> None:
        super().__init__()
        self.bands = int(bands)
        self.stages = int(stages)
        self.rank = int(rank)
        self.max_residual = float(max_residual)

        # Ten interpretable maps summarize current reconstruction, both
        # observation residuals, the RGB prior and the cross-stage displacement.
        self.spatial_stem = nn.Sequential(
            nn.Conv2d(10, hidden, 3, padding=1),
            _group_norm(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.Conv2d(hidden, rank, 1),
        )
        self.local_token_projection = nn.Sequential(
            nn.LayerNorm(text_dim * 2),
            nn.Linear(text_dim * 2, rank),
        )
        self.band_token_projection = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, rank),
        )
        nn.init.zeros_(self.band_token_projection[-1].weight)
        nn.init.zeros_(self.band_token_projection[-1].bias)

        dense_channels = bands * 4 + 3
        self.dense_stem = nn.Sequential(
            nn.Conv2d(dense_channels, hidden, 1),
            _group_norm(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.Conv2d(hidden, bands, 1),
        )
        self.fusion = nn.Conv2d(bands * 2, bands, 1)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

        self.confidence = nn.Sequential(
            nn.Conv2d(10, hidden // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden // 2, 1, 1),
        )
        nn.init.zeros_(self.confidence[-1].weight)
        nn.init.constant_(self.confidence[-1].bias, 1.0)

        self.stage_embedding = nn.Parameter(torch.zeros(stages, rank))
        self.stage_log_mix = nn.Parameter(torch.full((stages,), -1.5))
        self.register_buffer(
            "base_spectral_atoms",
            _spectral_basis(rank, bands),
            persistent=True,
        )

    @staticmethod
    def _spatial_summary(
        current: torch.Tensor,
        previous: torch.Tensor,
        meas_corr: torch.Tensor,
        rgb_corr: torch.Tensor,
        prior_cube: torch.Tensor,
        rgb: torch.Tensor,
    ) -> torch.Tensor:
        stage_delta = current - previous
        rgb_gray = rgb.mean(dim=1, keepdim=True)
        grad_x = F.pad(
            (rgb_gray[..., 1:] - rgb_gray[..., :-1]).abs(),
            (0, 1, 0, 0),
        )
        grad_y = F.pad(
            (rgb_gray[..., 1:, :] - rgb_gray[..., :-1, :]).abs(),
            (0, 0, 0, 1),
        )
        return torch.cat(
            (
                current.mean(dim=1, keepdim=True),
                current.float().var(dim=1, keepdim=True, unbiased=False).sqrt(),
                meas_corr.mean(dim=1, keepdim=True),
                meas_corr.abs().mean(dim=1, keepdim=True),
                rgb_corr.abs().mean(dim=1, keepdim=True),
                (prior_cube - current).mean(dim=1, keepdim=True),
                rgb_gray,
                grad_x + grad_y,
                stage_delta.mean(dim=1, keepdim=True),
                stage_delta.abs().mean(dim=1, keepdim=True),
            ),
            dim=1,
        )

    def forward(
        self,
        current: torch.Tensor,
        previous: torch.Tensor,
        meas_corr: torch.Tensor,
        rgb_corr: torch.Tensor,
        prior_cube: torch.Tensor,
        rgb: torch.Tensor,
        prompt_aux: Dict[str, torch.Tensor],
        stage_index: int,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        summary = self._spatial_summary(
            current,
            previous,
            meas_corr,
            rgb_corr,
            prior_cube,
            rgb,
        )
        spatial_coefficients = self.spatial_stem(summary)

        visual_tokens = prompt_aux.get("visual_patch_tokens")
        cassi_tokens = prompt_aux.get("cassi_local_tokens")
        if visual_tokens is not None and cassi_tokens is not None:
            local_tokens = self.local_token_projection(
                torch.cat((visual_tokens.float(), cassi_tokens.float()), dim=-1)
            )
            token_count = int(local_tokens.shape[1])
            side = int(round(token_count**0.5))
            if side * side == token_count:
                local_map = local_tokens.transpose(1, 2).reshape(
                    current.shape[0],
                    self.rank,
                    side,
                    side,
                )
                spatial_coefficients = spatial_coefficients + F.interpolate(
                    local_map,
                    size=current.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
        spatial_coefficients = torch.tanh(
            spatial_coefficients
            + self.stage_embedding[stage_index].view(1, self.rank, 1, 1)
        )

        spectral_atoms = (
            self.base_spectral_atoms.to(current)
            .unsqueeze(0)
            .expand(
                current.shape[0],
                -1,
                -1,
            )
        )
        band_tokens = prompt_aux.get("spectral_band_tokens")
        if band_tokens is not None:
            token_atoms = self.band_token_projection(band_tokens.float()).transpose(
                1, 2
            )
            spectral_atoms = spectral_atoms + 0.10 * token_atoms.to(spectral_atoms)
        spectral_atoms = F.normalize(spectral_atoms, dim=-1, eps=1e-6)
        low_rank = torch.einsum(
            "brhw,brc->bchw",
            spatial_coefficients,
            spectral_atoms,
        ) / math.sqrt(float(self.rank))

        dense = self.dense_stem(
            torch.cat(
                (
                    current,
                    meas_corr,
                    rgb_corr,
                    prior_cube - current,
                    rgb,
                ),
                dim=1,
            )
        )
        raw_correction = self.fusion(torch.cat((low_rank, dense), dim=1))
        confidence = torch.sigmoid(self.confidence(summary))
        mix = 0.25 * torch.sigmoid(self.stage_log_mix[stage_index])
        correction = (
            self.max_residual
            * mix
            * confidence
            * torch.tanh(raw_correction / self.max_residual)
        )
        candidate = (current + correction).clamp(0.0, 1.0)
        return candidate, {
            "raw_correction": raw_correction,
            "correction": candidate - current,
            "spatial_coefficients": spatial_coefficients,
            "spectral_atoms": spectral_atoms,
            "confidence": confidence,
            "mix": mix,
        }


class WavelengthConditionedMamba(SpectralTextConditionedBandMamba):
    """Inject wavelength-aware observation tokens into spectral state scans."""

    def __init__(
        self,
        *args,
        band_context_dim: int = 256,
        max_context_mix: float = 0.25,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.band_context_dim = int(band_context_dim)
        self.max_context_mix = float(max_context_mix)
        self.band_context_norm = nn.LayerNorm(self.band_context_dim)
        self.band_context_proj = nn.Linear(
            self.band_context_dim,
            self.token_dim,
            bias=False,
        )
        self.band_context_gate = nn.Linear(self.band_context_dim, 1)
        nn.init.xavier_uniform_(self.band_context_proj.weight)
        nn.init.zeros_(self.band_context_gate.weight)
        nn.init.zeros_(self.band_context_gate.bias)
        self.band_context_scale = nn.Parameter(torch.tensor(0.0))
        self._runtime_band_tokens: Optional[torch.Tensor] = None
        self._last_context_mix = torch.tensor(0.0)

    def set_runtime_band_tokens(
        self,
        band_tokens: Optional[torch.Tensor],
    ) -> None:
        self._runtime_band_tokens = band_tokens

    def _band_context(
        self,
        channels: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        tokens = self._runtime_band_tokens
        self._runtime_band_tokens = None
        if tokens is None:
            return None
        if tokens.ndim != 3:
            raise ValueError("spectral_band_tokens must have shape [B, bands, dim]")
        if tokens.shape[1] != channels:
            tokens = F.interpolate(
                tokens.transpose(1, 2),
                size=channels,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        normalized = self.band_context_norm(tokens.float())
        context = self.band_context_proj(normalized).transpose(1, 2)
        reliability = 2.0 * torch.sigmoid(self.band_context_gate(normalized)).transpose(
            1, 2
        )
        context = context * reliability
        context = context - context.mean(dim=-1, keepdim=True)
        context = (
            context
            / context.square()
            .mean(
                dim=(1, 2),
                keepdim=True,
            )
            .clamp_min(1e-6)
            .sqrt()
        )
        return context.to(device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        spe_text: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        dtype = x.dtype
        z_raw = x.mean(dim=(2, 3), keepdim=False).unsqueeze(1)
        u = self.in_proj(z_raw)

        position = torch.linspace(
            -1,
            1,
            steps=channels,
            device=x.device,
            dtype=u.dtype,
        ).view(1, channels, 1)
        positional = self.pos_mlp(position).permute(0, 2, 1).contiguous()
        u = u + positional
        u = u + torch.tanh(self.local_gamma).to(u.dtype) * self.local_mix(u)

        band_context = self._band_context(
            channels,
            dtype=u.dtype,
            device=u.device,
        )
        context_mix = self.max_context_mix * torch.tanh(self.band_context_scale)
        self._last_context_mix = context_mix.detach()
        if band_context is not None:
            u = u + context_mix.to(u.dtype) * band_context

        text = self._normalize_text(spe_text, batch, u.dtype, u.device)
        if text is not None:
            text_bias = self.spe_text_bias(text).unsqueeze(-1)
            u_text = u + text_bias
        else:
            u_text = u

        x_sequence = torch.stack(
            (u_text, torch.flip(u_text, dims=[-1])),
            dim=1,
        )
        projected = torch.einsum(
            "b k d l, k c d -> b k c l",
            x_sequence,
            self.x_proj,
        )
        dts, Bs, Cs = torch.split(
            projected,
            [self.dt_rank, self.d_state, self.d_state],
            dim=2,
        )
        dts = torch.einsum(
            "b k r l, k d r -> b k d l",
            dts,
            self.dt_proj_weight,
        )
        if text is not None:
            delta_add = self.spe_delta_proj(text).view(
                batch,
                self.K,
                self.token_dim,
                1,
            )
            dts = dts + self.text_delta_scale * delta_add
            B_gate = 2.0 * torch.sigmoid(
                self.spe_B_proj(text).view(
                    batch,
                    self.K,
                    self.d_state,
                    1,
                )
            )
            C_gate = 2.0 * torch.sigmoid(
                self.spe_C_proj(text).view(
                    batch,
                    self.K,
                    self.d_state,
                    1,
                )
            )
            Bs = Bs * B_gate
            Cs = Cs * C_gate

        xs = x_sequence.float().view(batch, -1, channels)
        dts_float = dts.float().contiguous().view(batch, -1, channels)
        Bs_float = (
            Bs.float()
            .contiguous()
            .view(
                batch,
                self.K,
                -1,
                channels,
            )
        )
        Cs_float = (
            Cs.float()
            .contiguous()
            .view(
                batch,
                self.K,
                -1,
                channels,
            )
        )
        As = -torch.exp(self.A_logs.float())
        Ds = self.Ds.float()
        dt_bias = self.dt_proj_bias.float().view(-1)
        output = self.selective_scan(
            xs,
            dts_float,
            As,
            Bs_float,
            Cs_float,
            Ds,
            delta_bias=dt_bias,
            delta_softplus=True,
        ).view(batch, self.K, self.token_dim, channels)
        output = output[:, 0] + torch.flip(output[:, 1], dims=[-1])
        wavelength_gate = 2.0 * torch.sigmoid(self.lambda_gate(u_text))
        output = output * wavelength_gate
        gate = self.out_proj(output).squeeze(1)
        gate = self.out_norm(gate).view(batch, channels, 1, 1)
        gate = torch.tanh(gate).to(dtype)

        # The inherited implementation initializes both out_proj and
        # res_scale to zero, which makes each factor block the other's
        # gradient forever. A small fixed derivative path keeps the output
        # exactly unchanged while out_proj is zero, yet lets it receive a
        # gradient on the first update.
        legacy_mix = 0.01 + torch.tanh(self.res_scale)
        routed = x * (1.0 + legacy_mix.to(dtype) * gate)
        if band_context is not None:
            direct_gate = torch.tanh(band_context.mean(dim=1)).view(
                batch, channels, 1, 1
            )
            routed = routed * (1.0 + context_mix.to(dtype) * direct_gate.to(dtype))
        return routed
