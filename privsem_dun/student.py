"""Text-free spectral reconstruction from measurement, mask and RGB."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ._proximal import (
    ResidualGatedProximalAdapter,
    SemanticProximalDenoiser,
    weak_proxy_score,
)
from ._student_adapters import (
    CrossStageResidualAdapter,
    RGBSpectralPrior,
    WavelengthConditionedMamba,
)
from ._visual_prompts import RoutedVisualPromptEncoder
from .physics import (
    cassi_adjoint_op,
    cassi_forward_op,
    hsi_to_rgb_simple,
    rgb_backproject_simple,
    shift_back_init,
)
from .refinement import SensingRefinement


class StudentUnfolding(nn.Module):
    """Three-stage reconstruction from CASSI and RGB observations."""

    def __init__(
        self,
        bands: int = 28,
        stages: int = 3,
        hidden: int = 28,
        text_dim: int = 256,
        shift_step: int = 2,
        image_size: int = 256,
        prox_blocks: int = 1,
        use_checkpoint: bool = True,
        stage_text_strength: float = 0.10,
        cot_grid_size: int = 16,
        cot_sinkhorn_iters: int = 5,
        cot_tau: float = 0.08,
        clip_name: str = "openai/clip-vit-base-patch32",
        residual_rank: int = 8,
        residual_hidden: int = 40,
        residual_max: float = 0.12,
        initial_rgb_mix: float = 0.04488,
        initial_spatial_mix: float = 0.448,
        initial_spectral_mix: float = 0.04488,
        initial_transport_mix: float = 0.04488,
    ) -> None:
        super().__init__()
        self._init_stages(
            bands=bands,
            stages=stages,
            hidden=hidden,
            text_dim=text_dim,
            shift_step=shift_step,
            image_size=image_size,
            prox_blocks=prox_blocks,
            use_checkpoint=use_checkpoint,
            stage_text_strength=stage_text_strength,
            cot_grid_size=cot_grid_size,
            cot_sinkhorn_iters=cot_sinkhorn_iters,
            cot_tau=cot_tau,
        )
        self.observation_encoder = RoutedVisualPromptEncoder(
            bands=bands,
            text_dim=text_dim,
            hidden=96,
            token_grid=4,
            clip_name=clip_name,
            initial_rgb_mix=initial_rgb_mix,
            initial_spatial_mix=initial_spatial_mix,
            initial_spectral_mix=initial_spectral_mix,
            initial_transport_mix=initial_transport_mix,
        )
        self.residual_prototype_adapter = CrossStageResidualAdapter(
            bands=bands,
            text_dim=text_dim,
            stages=stages,
            rank=residual_rank,
            hidden=residual_hidden,
            max_residual=residual_max,
        )

        for denoiser in self.denoisers:
            previous = denoiser.band_mamba
            routed = WavelengthConditionedMamba(
                channels=previous.channels,
                text_dim=previous.text_dim,
                token_dim=previous.token_dim,
                d_state=previous.d_state,
                dt_rank=previous.dt_rank,
                text_delta_scale=previous.text_delta_scale,
                band_context_dim=text_dim,
            )
            routed.load_state_dict(previous.state_dict(), strict=False)
            denoiser.band_mamba = routed
            denoiser.register_forward_pre_hook(self._route_band_tokens)

    def _route_band_tokens(
        self,
        denoiser: nn.Module,
        _inputs,
    ) -> None:
        prompt_aux = getattr(self.observation_encoder, "_last_prompt_aux", {})
        denoiser.band_mamba.set_runtime_band_tokens(
            prompt_aux.get("spectral_band_tokens")
        )

    def _init_stages(
        self,
        bands: int = 28,
        stages: int = 3,
        hidden: int = 28,
        text_dim: int = 256,
        shift_step: int = 2,
        image_size: int = 256,
        prox_blocks: int = 1,
        use_checkpoint: bool = True,
        stage_text_strength: float = 0.10,
        cot_grid_size: int = 16,
        cot_sinkhorn_iters: int = 5,
        cot_tau: float = 0.08,
    ):
        self.bands = int(bands)
        self.stages = int(stages)
        self.shift_step = int(shift_step)
        self.stage_text_strength = float(stage_text_strength)

        self.rgb_prior_generator = RGBSpectralPrior(
            bands=bands, hidden=max(32, hidden * 2)
        )

        self.denoisers = nn.ModuleList(
            [
                SemanticProximalDenoiser(
                    bands=bands,
                    dim=hidden,
                    text_dim=text_dim,
                    image_size=image_size,
                    prox_blocks=prox_blocks,
                    use_checkpoint=use_checkpoint,
                    use_rgb_injection=True,
                    use_cot_semantic_gate=True,
                    cot_grid_size=cot_grid_size,
                    cot_sinkhorn_iters=cot_sinkhorn_iters,
                    cot_tau=cot_tau,
                )
                for _ in range(stages)
            ]
        )

        self.log_delta = nn.Parameter(torch.log(torch.full((stages,), 0.16)))
        self.log_mu = nn.Parameter(torch.log(torch.full((stages,), 0.08)))
        self.log_eta = nn.Parameter(torch.log(torch.full((stages,), 0.80)))
        self.log_rgbw = nn.Parameter(torch.log(torch.full((stages,), 0.25)))
        self.log_prox_adapter_mix = nn.Parameter(torch.full((stages,), -2.5))
        self.prox_adapters = nn.ModuleList(
            [
                ResidualGatedProximalAdapter(bands=bands, hidden=max(32, hidden * 2))
                for _ in range(stages)
            ]
        )

        self.stage_ctrl = nn.Sequential(
            nn.LayerNorm(text_dim * 3),
            nn.Linear(text_dim * 3, text_dim),
            nn.SiLU(),
            nn.Linear(text_dim, stages * 4),
        )
        nn.init.zeros_(self.stage_ctrl[-1].weight)
        nn.init.zeros_(self.stage_ctrl[-1].bias)

    def forward(
        self,
        input_meas: torch.Tensor,
        mask: torch.Tensor,
        rgb_prior: torch.Tensor,
        semantic_gate_scale: float | torch.Tensor = 0.25,
        return_aux: bool = False,
    ):
        batch = input_meas.shape[0]
        width = int(rgb_prior.shape[-1])
        x = shift_back_init(
            input_meas,
            mask,
            width,
            self.bands,
            self.shift_step,
        )
        observation_latents = self.observation_encoder(x, rgb_prior)
        prompt_aux = getattr(self.observation_encoder, "_last_prompt_aux", {})
        prior_cube = self.rgb_prior_generator(rgb_prior)

        rgb_latent = observation_latents["rgb_latent"]
        spatial_latent = observation_latents["spatial_latent"]
        spectral_latent = observation_latents["spectral_latent"]
        transport_tokens = observation_latents["transport_tokens"]
        transport_mask = observation_latents["transport_mask"]
        latent_confidence = observation_latents["latent_confidence"]
        ctrl = self.stage_ctrl(
            torch.cat((rgb_latent, spatial_latent, spectral_latent), dim=1)
        ).view(batch, self.stages, 4)

        z = x.clone()
        u = torch.zeros_like(x)
        stage_outputs = []
        pre_residual_stage_outputs = []
        residual_corrections = []
        residual_adapter_aux = []
        stage_params = []
        denoiser_features = []
        fusion_weights = []
        cot_strengths = []
        cot_entropies = []

        for stage_index in range(self.stages):
            strength = self.stage_text_strength
            delta = (
                F.softplus(
                    self.log_delta[stage_index] + strength * ctrl[:, stage_index, 0]
                )
                .view(batch, 1, 1, 1)
                .clamp(1e-4, 0.8)
            )
            mu = (
                F.softplus(
                    self.log_mu[stage_index] + strength * ctrl[:, stage_index, 1]
                )
                .view(batch, 1, 1, 1)
                .clamp(1e-4, 0.8)
            )
            eta = (
                torch.sigmoid(
                    self.log_eta[stage_index] + strength * ctrl[:, stage_index, 2]
                )
                .view(batch, 1, 1, 1)
                .clamp(0.05, 1.0)
            )
            rgb_w = (
                torch.sigmoid(
                    self.log_rgbw[stage_index] + strength * ctrl[:, stage_index, 3]
                )
                .view(batch, 1, 1, 1)
                .clamp(0.01, 1.0)
            )
            prox_mix = (
                torch.sigmoid(self.log_prox_adapter_mix[stage_index])
                .view(1, 1, 1, 1)
                .clamp(0.0, 0.20)
            )

            y_pred = cassi_forward_op(x, mask, self.shift_step)
            grad_c = cassi_adjoint_op(
                y_pred - input_meas,
                mask,
                width,
                self.bands,
                self.shift_step,
            )
            grad_rgb = rgb_backproject_simple(
                hsi_to_rgb_simple(x) - rgb_prior,
                self.bands,
            )
            grad_penalty = mu * (x - z - u)
            x_half = (x - delta * (grad_c + rgb_w * grad_rgb + grad_penalty)).clamp(
                0.0, 1.0
            )
            prox_input = x_half + u

            z_out = self.denoisers[stage_index](
                prox_input,
                rgb_prior,
                prior_cube,
                spatial_latent,
                spectral_latent,
                text_tokens=transport_tokens,
                text_token_mask=transport_mask,
                text_confidence=latent_confidence,
                semantic_gate_scale=semantic_gate_scale,
                return_aux=return_aux,
            )
            if return_aux:
                z_new, denoiser_aux = z_out
                denoiser_features.append(denoiser_aux)
                if denoiser_aux.get("fusion_weights") is not None:
                    fusion_weights.append(denoiser_aux["fusion_weights"])
                if "cot_gate_strength" in denoiser_aux:
                    cot_strengths.append(denoiser_aux["cot_gate_strength"])
                if "cot_transport_entropy" in denoiser_aux:
                    cot_entropies.append(denoiser_aux["cot_transport_entropy"])
            else:
                z_new = z_out

            fixed_point_residual = z_new - prox_input
            meas_residual = input_meas - cassi_forward_op(
                z_new,
                mask,
                self.shift_step,
            )
            meas_corr = cassi_adjoint_op(
                meas_residual,
                mask,
                width,
                self.bands,
                self.shift_step,
            )
            meas_corr = 0.20 * torch.tanh(meas_corr / 0.20)
            rgb_corr = rgb_backproject_simple(
                rgb_prior - hsi_to_rgb_simple(z_new),
                self.bands,
            )
            adapter_corr = self.prox_adapters[stage_index](
                z_new,
                fixed_point_residual,
                meas_corr,
                rgb_corr,
            )
            z_candidate = (z_new + prox_mix * adapter_corr).clamp(0.0, 1.0)
            base_score = weak_proxy_score(
                z_new,
                input_meas,
                mask,
                rgb_prior,
                self.shift_step,
            )
            candidate_score = weak_proxy_score(
                z_candidate,
                input_meas,
                mask,
                rgb_prior,
                self.shift_step,
            )
            gain = (base_score - candidate_score) / base_score.abs().clamp_min(1e-4)
            proximal_trust = (
                torch.sigmoid(20.0 * gain)
                .view(
                    batch,
                    1,
                    1,
                    1,
                )
                .detach()
            )
            z_new = (z_new + proximal_trust * (z_candidate - z_new)).clamp(0.0, 1.0)

            pre_residual = z_new

            residual_candidate, residual_aux = self.residual_prototype_adapter(
                pre_residual,
                x,
                meas_corr,
                rgb_corr,
                prior_cube,
                rgb_prior,
                prompt_aux,
                stage_index,
            )
            base_score = weak_proxy_score(
                pre_residual,
                input_meas,
                mask,
                rgb_prior,
                self.shift_step,
            )
            residual_score = weak_proxy_score(
                residual_candidate,
                input_meas,
                mask,
                rgb_prior,
                self.shift_step,
            )
            residual_gain = (base_score - residual_score) / base_score.abs().clamp_min(
                1e-4
            )
            # A nonzero floor lets privileged residual KD teach corrections in
            # the CASSI null space while the observation proxy remains a guard.
            residual_trust = (
                (0.20 + 0.80 * torch.sigmoid(16.0 * residual_gain))
                .view(batch, 1, 1, 1)
                .detach()
            )
            z_refined = (
                pre_residual + residual_trust * (residual_candidate - pre_residual)
            ).clamp(0.0, 1.0)

            residual_aux["trust"] = residual_trust
            residual_aux["applied_correction"] = z_refined - pre_residual
            pre_residual_stage_outputs.append(pre_residual)
            residual_corrections.append(z_refined - pre_residual)
            residual_adapter_aux.append(residual_aux)

            u = u + eta * (x_half - z_refined)
            x = z_refined
            z = z_refined
            stage_outputs.append(z_refined)
            stage_params.append(
                {
                    "delta": delta.mean().detach(),
                    "mu": mu.mean().detach(),
                    "eta": eta.mean().detach(),
                    "rgb_w": rgb_w.mean().detach(),
                    "adapter_trust": proximal_trust.mean(),
                    "residual_trust": residual_trust.mean(),
                    "residual_mix": residual_aux["mix"].detach(),
                }
            )

        if not return_aux:
            return z

        aux = {
            "rgb_latent": rgb_latent,
            "spatial_latent": spatial_latent,
            "spectral_latent": spectral_latent,
            "transport_tokens": transport_tokens,
            "latent_confidence": latent_confidence,
            "latent_mix": observation_latents["latent_mix"],
            "prior_cube": prior_cube,
            "stage_outputs": stage_outputs,
            "pre_residual_stage_outputs": pre_residual_stage_outputs,
            "residual_corrections": residual_corrections,
            "residual_adapter_aux": residual_adapter_aux,
            "stage_params": stage_params,
            "denoiser_features": denoiser_features,
            "dc_mode": "text_free_unfolding",
            "runtime_text_required": z.new_zeros(()),
        }
        aux.update(prompt_aux)
        if fusion_weights:
            aux["fusion_weights"] = torch.stack(fusion_weights).mean(0)
        if cot_strengths:
            aux["cot_gate_strength"] = torch.stack(cot_strengths).mean()
        if cot_entropies:
            aux["cot_transport_entropy"] = torch.stack(cot_entropies).mean()
        return z, aux


class IdentityTransportGate(nn.Module):
    def forward(self, features, *args, return_aux=False, **kwargs):
        return (features, {}) if return_aux else features


class TextFreeStudent(nn.Module):
    def __init__(self, student, head):
        super().__init__()
        self.student, self.head = student, head
        self.gate_scale = 0.25

    def forward(self, meas, mask, rgb):
        raw = self.student(meas, mask, rgb, semantic_gate_scale=self.gate_scale)
        return raw if self.head is None else self.head(raw, meas, mask, rgb)


def make_student(
    clip_name="openai/clip-vit-base-patch32",
    *,
    refinement=True,
    image_size=256,
    use_checkpoint=True,
):
    """Construct the text-free graph. Load trained parameters separately."""
    backbone = StudentUnfolding(
        bands=28,
        stages=3,
        hidden=28,
        prox_blocks=1,
        shift_step=2,
        image_size=image_size,
        use_checkpoint=use_checkpoint,
        cot_grid_size=16,
        cot_sinkhorn_iters=5,
        cot_tau=0.08,
        clip_name=clip_name,
        residual_rank=8,
        residual_hidden=40,
        residual_max=0.12,
        initial_rgb_mix=0.04488,
        initial_spatial_mix=0.448,
        initial_spectral_mix=0.04488,
        initial_transport_mix=0.04488,
    )
    for denoiser in backbone.denoisers:
        denoiser.cot_semantic_gate_full = IdentityTransportGate()
    backbone.observation_encoder.clip_vision.requires_grad_(False).eval()
    for name, parameter in backbone.named_parameters():
        if name.endswith("log_visual_prompt_mix"):
            parameter.requires_grad_(False)
    model = TextFreeStudent(backbone, SensingRefinement() if refinement else None)
    return model.eval()
