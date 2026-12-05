"""Privileged language conditioning for 28-band KAIST simulation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ._proximal import CrossModalOTSemanticGate, ResidualGatedProximalAdapter
from ._text_conditioning import (
    DictionaryConditionedDenoiser,
    FrozenCLIPAdapter,
    LanguageOnlyCLIPAdapter,
)
from .physics import (
    cassi_adjoint_op,
    cassi_forward_op,
    hsi_to_rgb_simple,
    rgb_backproject_simple,
    shift_back_init,
)
from .refinement import (
    ObservationRefinement,
    SensingRefinement,
    rgb_adjoint,
    rgb_forward,
)


def extract_privileged_prior(meta: dict[str, Any]) -> dict[str, float]:
    """Mirror the selected teacher's runtime weak-prior extraction."""
    if not isinstance(meta, dict):
        meta = {}

    weak = meta.get("newtext_v4_weak", {})
    if isinstance(weak, dict):
        curve = weak.get("weak_color_curve_28", [])
        if isinstance(curve, list) and len(curve) == 28:
            values = np.asarray(curve, dtype=np.float32)
            if np.all(np.isfinite(values)):
                first = max(1, len(values) // 3)
                second = max(first + 1, 2 * len(values) // 3)
                return {
                    "short": float(values[:first].mean()),
                    "middle": float(values[first:second].mean()),
                    "long": float(values[second:].mean()),
                    "confidence": float(weak.get("weak_prior_confidence", 0.45)),
                }

    spectral = meta.get("spectral_prior", {})
    if isinstance(spectral, dict) and {
        "short_visible",
        "middle_visible",
        "long_visible",
    } <= set(spectral):
        return {
            "short": float(spectral.get("short_visible", 0.33)),
            "middle": float(spectral.get("middle_visible", 0.50)),
            "long": float(spectral.get("long_visible", 0.67)),
            "confidence": float(
                spectral.get("spectral_confidence", spectral.get("confidence", 0.8))
            ),
        }

    global_prior = meta.get("global_prior", {})
    if isinstance(global_prior, dict):
        grouped = global_prior.get("spectral_group_prior", {})
        if isinstance(grouped, dict) and grouped:
            return {
                "short": float(grouped.get("short_visible", 0.33)),
                "middle": float(grouped.get("middle_visible", 0.50)),
                "long": float(grouped.get("long_visible", 0.67)),
                "confidence": float(grouped.get("confidence", 0.8)),
            }

    statistics = meta.get("spectral_statistics", {})
    if isinstance(statistics, dict):
        for key in ("global", "patch"):
            group = statistics.get(key, {})
            means = (
                group.get("normalized_group_means", {})
                if isinstance(group, dict)
                else {}
            )
            if isinstance(means, dict) and means:
                return {
                    "short": float(means.get("short_visible", 0.33)),
                    "middle": float(means.get("middle_visible", 0.50)),
                    "long": float(means.get("long_visible", 0.67)),
                    "confidence": 0.95,
                }

    return {"short": 0.33, "middle": 0.50, "long": 0.67, "confidence": 0.5}


def privileged_prior_cube(
    rgb: torch.Tensor,
    metas: list[dict[str, Any]],
    bands: int = 28,
) -> torch.Tensor:
    luminance = rgb.mean(1, keepdim=True)
    curves = []
    for meta in metas:
        prior = extract_privileged_prior(meta)
        short = torch.tensor(prior["short"], device=rgb.device, dtype=rgb.dtype)
        middle = torch.tensor(prior["middle"], device=rgb.device, dtype=rgb.dtype)
        long = torch.tensor(prior["long"], device=rgb.device, dtype=rgb.dtype)
        position = torch.linspace(0.0, 1.0, bands, device=rgb.device, dtype=rgb.dtype)
        curve = torch.where(
            position <= 0.5,
            short + (middle - short) * position / 0.5,
            middle + (long - middle) * (position - 0.5) / 0.5,
        )
        curves.append(curve / curve.max().clamp_min(1e-6))
    curve = torch.stack(curves).view(len(metas), bands, 1, 1)
    return (luminance.repeat(1, bands, 1, 1) * curve).clamp(0, 1)


def text_confidence(
    metas: list[dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    values = []
    for meta in metas:
        if not isinstance(meta, dict):
            values.append(0.8)
            continue
        if "text_weight" in meta:
            try:
                text_weight = float(meta["text_weight"])
            except (TypeError, ValueError):
                text_weight = 1.0
        else:
            text_weight = (
                0.0 if meta.get("gpt_status", "") == "failed_policy_or_api" else 1.0
            )
        values.append(extract_privileged_prior(meta)["confidence"] * text_weight)
    return torch.tensor(values, device=device, dtype=dtype).clamp(0, 1)


def rgb_correction(x, rgb, mix):
    if mix <= 0:
        return rgb_backproject_simple(hsi_to_rgb_simple(x) - rgb, 28)
    exact = rgb_adjoint(rgb_forward(x) - rgb)
    if mix >= 1:
        return exact
    legacy = rgb_backproject_simple(hsi_to_rgb_simple(x) - rgb, 28)
    return (1 - mix) * legacy + mix * exact


def proxy(x, meas, mask, rgb):
    return (cassi_forward_op(x, mask) - meas).abs().flatten(1).mean(1) + 0.25 * (
        rgb_forward(x) - rgb
    ).abs().flatten(1).mean(1)


class PrivilegedUnfoldingBackbone(nn.Module):
    def __init__(
        self,
        bands: int = 28,
        stages: int = 3,
        hidden: int = 28,
        clip_name: str = "openai/clip-vit-base-patch32",
        clip_dim: int = 256,
        shift_step: int = 2,
        image_size: int = 256,
        prox_blocks: int = 1,
        use_checkpoint: bool = False,
        use_rgb_injection: bool = True,
        stage_text_strength: float = 0.10,
        use_cot_semantic_gate: bool = False,
        cot_grid_size: int = 16,
        cot_sinkhorn_iters: int = 4,
        cot_tau: float = 0.07,
        dictionary_path: str | Path | None = None,
    ):
        super().__init__()
        self.bands = int(bands)
        self.stages = int(stages)
        self.shift_step = int(shift_step)
        self.stage_text_strength = float(stage_text_strength)
        self.use_cot_semantic_gate = bool(use_cot_semantic_gate)

        clip = FrozenCLIPAdapter(clip_name=clip_name, out_dim=clip_dim, max_length=77)
        self.clip = LanguageOnlyCLIPAdapter(clip, out_dim=clip_dim)

        self.denoisers = nn.ModuleList(
            [
                DictionaryConditionedDenoiser(
                    bands=bands,
                    dim=hidden,
                    text_dim=clip_dim,
                    image_size=image_size,
                    prox_blocks=prox_blocks,
                    use_checkpoint=use_checkpoint,
                    use_rgb_injection=use_rgb_injection,
                    use_cot_semantic_gate=use_cot_semantic_gate,
                    cot_grid_size=cot_grid_size,
                    cot_sinkhorn_iters=cot_sinkhorn_iters,
                    cot_tau=cot_tau,
                    dictionary_path=dictionary_path,
                )
                for _ in range(stages)
            ]
        )

        self.log_delta = nn.Parameter(torch.log(torch.full((stages,), 0.16)))
        self.log_mu = nn.Parameter(torch.log(torch.full((stages,), 0.08)))
        self.log_eta = nn.Parameter(torch.log(torch.full((stages,), 0.80)))
        self.log_rgbw = nn.Parameter(torch.log(torch.full((stages,), 0.25)))
        self.log_accel_momentum = nn.Parameter(torch.full((stages,), -5.0))
        self.log_accel_residual = nn.Parameter(torch.full((stages,), -5.5))
        self.log_prox_adapter_mix = nn.Parameter(torch.full((stages,), -2.5))
        self.prox_adapters = nn.ModuleList(
            [
                ResidualGatedProximalAdapter(bands=bands, hidden=max(32, hidden * 2))
                for _ in range(stages)
            ]
        )

        self.stage_ctrl = nn.Sequential(
            nn.LayerNorm(clip_dim * 3),
            nn.Linear(clip_dim * 3, clip_dim),
            nn.SiLU(),
            nn.Linear(clip_dim, stages * 4),
        )

        nn.init.zeros_(self.stage_ctrl[-1].weight)
        nn.init.zeros_(self.stage_ctrl[-1].bias)
        self.enable_spatial_ot = (
            os.environ.get("NEWTEXT_V8_ENABLE_SPATIAL_OT", "1") != "0"
        )


class TeacherUnfolding(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.physics_mix = 0.0

    def forward(self, meas, mask, rgb, metas, spatial, spectral):
        m = self.backbone
        batch, _, _, width = rgb.shape
        x = shift_back_init(meas, mask, width, 28, 2)
        prior = privileged_prior_cube(rgb, metas)
        descriptor, valid = m.clip.runtime_descriptor(spectral, meas.device, batch)
        for denoiser in m.denoisers:
            denoiser.set_runtime_descriptor(descriptor, valid)
        rgb_latent = m.clip.encode_image(rgb)
        spa = m.clip.encode_text(spatial, meas.device, batch)
        spe = m.clip.encode_text(spectral, meas.device, batch)
        tokens, token_mask = m.clip.encode_text_tokens(spatial, meas.device, batch)
        spe_tokens, spe_mask = m.clip.encode_text_tokens(spectral, meas.device, batch)
        confidence = text_confidence(metas, rgb.device, rgb.dtype)
        if float(confidence.max().detach()) <= 0:
            spa, spe = torch.zeros_like(spa), torch.zeros_like(spe)
            tokens, spe_tokens = torch.zeros_like(tokens), torch.zeros_like(spe_tokens)
        if not m.enable_spatial_ot:
            tokens, token_mask = None, None
        ctrl = m.stage_ctrl(torch.cat((rgb_latent, spa, spe), 1)).view(
            batch, m.stages, 4
        )
        z, u, prev_z, prev_fp = x.clone(), torch.zeros_like(x), None, None
        for stage in range(m.stages):
            strength = m.stage_text_strength
            delta = (
                F.softplus(m.log_delta[stage] + strength * ctrl[:, stage, 0])
                .view(batch, 1, 1, 1)
                .clamp(1e-4, 0.8)
            )
            mu = (
                F.softplus(m.log_mu[stage] + strength * ctrl[:, stage, 1])
                .view(batch, 1, 1, 1)
                .clamp(1e-4, 0.8)
            )
            eta = (
                torch.sigmoid(m.log_eta[stage] + strength * ctrl[:, stage, 2])
                .view(batch, 1, 1, 1)
                .clamp(0.05, 1.0)
            )
            rgbw = (
                torch.sigmoid(m.log_rgbw[stage] + strength * ctrl[:, stage, 3])
                .view(batch, 1, 1, 1)
                .clamp(0.01, 1.0)
            )
            momentum = torch.sigmoid(m.log_accel_momentum[stage]).clamp(0, 0.25)
            residual = torch.sigmoid(m.log_accel_residual[stage]).clamp(0, 0.15)
            prox_mix = torch.sigmoid(m.log_prox_adapter_mix[stage]).clamp(0, 0.20)
            grad_c = cassi_adjoint_op(cassi_forward_op(x, mask) - meas, mask, width, 28)
            grad_r = rgb_correction(x, rgb, self.physics_mix)
            x_half = (x - delta * (grad_c + rgbw * grad_r + mu * (x - z - u))).clamp(
                0, 1
            )
            prox_input = x_half + u
            kwargs = dict(
                text_tokens=tokens,
                text_token_mask=token_mask,
                text_confidence=confidence,
                semantic_gate_scale=0.25,
                return_aux=False,
            )
            kwargs.update(spectral_tokens=spe_tokens, spectral_token_mask=spe_mask)
            z_new = m.denoisers[stage](prox_input, rgb, prior, spa, spe, **kwargs)
            fp = z_new - prox_input
            mc = cassi_adjoint_op(meas - cassi_forward_op(z_new, mask), mask, width, 28)
            mc = 0.20 * torch.tanh(mc / 0.20)
            rc = -rgb_correction(z_new, rgb, self.physics_mix)
            candidate = (
                z_new + prox_mix * m.prox_adapters[stage](z_new, fp, mc, rc)
            ).clamp(0, 1)
            score = proxy(z_new, meas, mask, rgb)
            gain = (score - proxy(candidate, meas, mask, rgb)) / score.abs().clamp_min(
                1e-4
            )
            trust = torch.sigmoid(20 * gain).view(batch, 1, 1, 1).detach()
            z_new = (z_new + trust * (candidate - z_new)).clamp(0, 1)
            fp = z_new - prox_input
            if prev_z is not None:
                candidate = (
                    z_new + momentum * (z_new - prev_z) - residual * (fp - prev_fp)
                ).clamp(0, 1)
                accepted = (
                    (
                        proxy(candidate, meas, mask, rgb)
                        <= proxy(z_new, meas, mask, rgb) * 1.0001
                    )
                    .to(x.dtype)
                    .view(batch, 1, 1, 1)
                    .detach()
                )
                z_new = (accepted * candidate + (1 - accepted) * z_new).clamp(0, 1)
            u = u + eta * (x_half - z_new)
            x = z = prev_z = z_new
            prev_fp = z_new - prox_input
        return z


class DisabledSpatialGate(CrossModalOTSemanticGate):
    def forward(self, features, *args, return_aux=False, **kwargs):
        return (features, {}) if return_aux else features


class PrivilegedTeacher(ObservationRefinement):
    """Teacher for caller-supplied training annotations and observations."""

    def __init__(
        self,
        clip_name="openai/clip-vit-base-patch32",
        *,
        image_size=256,
        use_checkpoint=True,
        dictionary_path: str | Path | None = None,
    ):
        super().__init__()
        backbone = PrivilegedUnfoldingBackbone(
            bands=28,
            stages=3,
            hidden=28,
            prox_blocks=1,
            clip_name=clip_name,
            shift_step=2,
            image_size=image_size,
            use_checkpoint=use_checkpoint,
            use_cot_semantic_gate=True,
            cot_grid_size=16,
            cot_sinkhorn_iters=5,
            cot_tau=0.08,
            dictionary_path=dictionary_path,
        )
        for denoiser in backbone.denoisers:
            denoiser.cot_semantic_gate_full.__class__ = DisabledSpatialGate
        self.base = TeacherUnfolding(backbone).requires_grad_(False).eval()
        refine = SensingRefinement()
        self.decoder = refine.decoder
        self.fixed_decoder = refine.fixed_decoder
        self.fixed_detail = refine.fixed_detail
        self.observation_descent = refine.observation_descent
        self.decoder.requires_grad_(True)
        self.observation_descent.requires_grad_(True)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, measurement, mask, rgb, metadata, spatial_text, spectral_text):
        with torch.no_grad():
            raw = self.base(
                measurement, mask, rgb, metadata, spatial_text, spectral_text
            )
        return super().forward(raw, measurement, mask, rgb)
