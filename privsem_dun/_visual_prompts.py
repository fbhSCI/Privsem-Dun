"""Image-conditioned latent prompts for the reconstruction student."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn


class ObservationLatentEncoder(nn.Module):
    """Infer compact global and transport latents from measurement and RGB."""

    def __init__(
        self,
        bands: int = 28,
        text_dim: int = 256,
        hidden: int = 96,
        token_grid: int = 4,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.token_grid = int(token_grid)
        self.token_count = self.token_grid * self.token_grid

        self.stem = nn.Sequential(
            nn.Conv2d(bands + 3, 64, 5, stride=2, padding=2),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, hidden, 3, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
        )

        def global_head():
            head = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, text_dim),
            )
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            return head

        self.rgb_head = global_head()
        self.spatial_head = global_head()
        self.spectral_head = global_head()
        self.transport_head = nn.Conv2d(hidden, text_dim, 1)
        nn.init.zeros_(self.transport_head.weight)
        nn.init.zeros_(self.transport_head.bias)

        self.confidence_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.confidence_head.weight)
        nn.init.constant_(self.confidence_head.bias, 1.38629436)
        self.log_latent_mix = nn.Parameter(torch.tensor(-2.5))

        # These are ordinary learned student parameters.  They may be
        # initialized from an older distilled checkpoint, but require no
        # external text or scene metadata at inference.
        self.rgb_anchor = nn.Parameter(torch.zeros(1, text_dim))
        self.spatial_anchor = nn.Parameter(torch.zeros(1, text_dim))
        self.spectral_anchor = nn.Parameter(torch.zeros(1, text_dim))
        self.transport_anchor = nn.Parameter(torch.zeros(1, self.token_count, text_dim))

    @torch.no_grad()
    def set_anchor_latents(
        self,
        spa: torch.Tensor,
        spe: torch.Tensor,
        tokens: torch.Tensor,
        rgb: Optional[torch.Tensor] = None,
    ) -> None:
        self.spatial_anchor.copy_(spa[:1].to(self.spatial_anchor))
        self.spectral_anchor.copy_(spe[:1].to(self.spectral_anchor))
        if rgb is not None:
            self.rgb_anchor.copy_(rgb[:1].to(self.rgb_anchor))

        tok = tokens[:1]
        if tok.shape[1] != self.token_count:
            idx = (
                torch.linspace(
                    0, max(0, tok.shape[1] - 1), self.token_count, device=tok.device
                )
                .round()
                .long()
            )
            tok = tok[:, idx]
        self.transport_anchor.copy_(tok.to(self.transport_anchor))

    def forward(
        self, backprojection: torch.Tensor, rgb: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        feat = self.stem(torch.cat([backprojection, rgb], dim=1))
        pooled = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        batch = feat.shape[0]
        mix = torch.sigmoid(self.log_latent_mix).clamp(0.0, 0.35)

        rgb_latent = F.normalize(
            self.rgb_anchor.expand(batch, -1) + mix * self.rgb_head(pooled), dim=-1
        )
        spatial_latent = F.normalize(
            self.spatial_anchor.expand(batch, -1) + mix * self.spatial_head(pooled),
            dim=-1,
        )
        spectral_latent = F.normalize(
            self.spectral_anchor.expand(batch, -1) + mix * self.spectral_head(pooled),
            dim=-1,
        )

        transport_delta = self.transport_head(
            F.adaptive_avg_pool2d(feat, self.token_grid)
        )
        transport_delta = transport_delta.flatten(2).transpose(1, 2)
        transport_tokens = F.normalize(
            self.transport_anchor.expand(batch, -1, -1) + mix * transport_delta, dim=-1
        )
        transport_mask = torch.ones(
            batch, self.token_count, device=feat.device, dtype=torch.bool
        )
        confidence = torch.sigmoid(self.confidence_head(pooled)).view(batch)

        return {
            "rgb_latent": rgb_latent,
            "spatial_latent": spatial_latent,
            "spectral_latent": spectral_latent,
            "transport_tokens": transport_tokens,
            "transport_mask": transport_mask,
            "latent_confidence": confidence,
            "latent_mix": mix,
        }


def _zero_last_linear(module: nn.Sequential) -> None:
    for layer in reversed(module):
        if isinstance(layer, nn.Linear):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
            return
    raise ValueError("Expected at least one Linear layer")


class VisualPromptEncoder(ObservationLatentEncoder):
    """Augment the legacy observation latents with pretrained visual prompts."""

    def __init__(
        self,
        bands: int = 28,
        text_dim: int = 256,
        hidden: int = 96,
        token_grid: int = 4,
        clip_name: str = "openai/clip-vit-base-patch32",
    ) -> None:
        super().__init__(
            bands=bands,
            text_dim=text_dim,
            hidden=hidden,
            token_grid=token_grid,
        )
        from transformers import CLIPVisionModelWithProjection

        self.bands = int(bands)
        self.clip_name = str(clip_name)
        self.clip_vision = CLIPVisionModelWithProjection.from_pretrained(clip_name)
        for parameter in self.clip_vision.parameters():
            parameter.requires_grad_(False)
        self.clip_vision.eval()

        projection_dim = int(self.clip_vision.config.projection_dim)
        vision_dim = int(self.clip_vision.config.hidden_size)
        self.register_buffer(
            "clip_mean",
            torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "clip_std",
            torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1),
            persistent=False,
        )

        # This topology exactly matches the privileged teacher's vision adapter
        # and can therefore be initialized from the validated teacher checkpoint.
        self.visual_adapter = nn.Sequential(
            nn.LayerNorm(projection_dim),
            nn.Linear(projection_dim, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        self.patch_adapter = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )

        wavelength = torch.linspace(0.0, 1.0, self.bands)
        wavelength_features = torch.stack(
            (
                wavelength,
                wavelength.square(),
                torch.sin(torch.pi * wavelength),
                torch.cos(torch.pi * wavelength),
            ),
            dim=-1,
        )
        self.register_buffer(
            "wavelength_features",
            wavelength_features,
            persistent=True,
        )
        self.band_stat_projection = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        self.wavelength_projection = nn.Sequential(
            nn.Linear(4, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        band_layer = nn.TransformerEncoderLayer(
            d_model=text_dim,
            nhead=8,
            dim_feedforward=text_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.band_transformer = nn.TransformerEncoder(band_layer, num_layers=2)
        self.band_pool_query = nn.Parameter(torch.zeros(1, 1, text_dim))
        nn.init.normal_(self.band_pool_query, std=0.02)

        self.cassi_local = nn.Sequential(
            nn.Conv2d(self.bands, 64, 5, stride=2, padding=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, text_dim, 3, stride=2, padding=1),
            nn.GroupNorm(8, text_dim),
            nn.GELU(),
        )

        global_input_dim = text_dim * 3
        self.rgb_visual_delta = nn.Sequential(
            nn.LayerNorm(text_dim * 2),
            nn.Linear(text_dim * 2, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        self.spatial_visual_delta = nn.Sequential(
            nn.LayerNorm(global_input_dim),
            nn.Linear(global_input_dim, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        self.spectral_visual_delta = nn.Sequential(
            nn.LayerNorm(global_input_dim),
            nn.Linear(global_input_dim, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        self.transport_visual_delta = nn.Sequential(
            nn.LayerNorm(text_dim * 2),
            nn.Linear(text_dim * 2, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        for module in (
            self.rgb_visual_delta,
            self.spatial_visual_delta,
            self.spectral_visual_delta,
            self.transport_visual_delta,
        ):
            _zero_last_linear(module)

        # A zero residual already preserves the base output exactly.  The bounded
        # gate prevents a newly trained prompt head from abruptly overwhelming
        # the validated observation latents.
        self.log_visual_prompt_mix = nn.Parameter(torch.tensor(-2.20))
        self.max_visual_prompt_mix = 0.45

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip_vision.eval()
        return self

    def _preprocess_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        image = F.interpolate(
            rgb.clamp(0.0, 1.0),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        mean = self.clip_mean.to(device=image.device, dtype=image.dtype)
        std = self.clip_std.to(device=image.device, dtype=image.dtype)
        return (image - mean) / std

    @staticmethod
    def _band_statistics(backprojection: torch.Tensor) -> torch.Tensor:
        mean = backprojection.mean(dim=(2, 3))
        variance = (
            backprojection.float()
            .var(
                dim=(2, 3),
                unbiased=False,
            )
            .clamp_min(1e-10)
        )
        std = variance.sqrt().to(backprojection.dtype)
        maximum = backprojection.amax(dim=(2, 3))
        minimum = backprojection.amin(dim=(2, 3))
        grad_x = (
            (backprojection[..., 1:] - backprojection[..., :-1]).abs().mean(dim=(2, 3))
        )
        grad_y = (
            (backprojection[..., 1:, :] - backprojection[..., :-1, :])
            .abs()
            .mean(dim=(2, 3))
        )
        spectral_prev = torch.cat(
            (backprojection[:, :1], backprojection[:, :-1]),
            dim=1,
        )
        spectral_next = torch.cat(
            (backprojection[:, 1:], backprojection[:, -1:]),
            dim=1,
        )
        spectral_first = (spectral_next - spectral_prev).abs().mean(dim=(2, 3))
        spectral_second = (
            (spectral_next - 2.0 * backprojection + spectral_prev)
            .abs()
            .mean(dim=(2, 3))
        )
        return torch.stack(
            (
                mean,
                std,
                maximum,
                minimum,
                grad_x,
                grad_y,
                spectral_first,
                spectral_second,
            ),
            dim=-1,
        )

    def _visual_features(
        self,
        rgb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            output = self.clip_vision(
                pixel_values=self._preprocess_rgb(rgb),
                output_hidden_states=False,
                return_dict=True,
            )
        global_feature = F.normalize(
            self.visual_adapter(output.image_embeds.float()),
            dim=-1,
        )
        patch_feature = self.patch_adapter(output.last_hidden_state[:, 1:].float())
        patch_feature = F.normalize(patch_feature, dim=-1)
        return global_feature, patch_feature

    def _spectral_features(
        self,
        backprojection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        statistics = self._band_statistics(backprojection).float()
        wavelength = self.wavelength_features.to(
            device=statistics.device,
            dtype=statistics.dtype,
        )
        band_tokens = self.band_stat_projection(statistics)
        band_tokens = band_tokens + self.wavelength_projection(wavelength)[None]
        band_tokens = self.band_transformer(band_tokens)
        query = F.normalize(self.band_pool_query.to(band_tokens), dim=-1)
        key = F.normalize(band_tokens, dim=-1)
        attention = torch.softmax(
            torch.matmul(
                query.expand(band_tokens.shape[0], -1, -1), key.transpose(1, 2)
            )
            / 0.10,
            dim=-1,
        )
        pooled = torch.matmul(attention, band_tokens).squeeze(1)
        return F.normalize(pooled, dim=-1), F.normalize(band_tokens, dim=-1)

    def _local_tokens(
        self,
        backprojection: torch.Tensor,
        patch_feature: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = backprojection.shape[0]
        patch_side = int(round(patch_feature.shape[1] ** 0.5))
        patch_map = patch_feature.transpose(1, 2).reshape(
            batch,
            patch_feature.shape[-1],
            patch_side,
            patch_side,
        )
        patch_map = F.adaptive_avg_pool2d(
            patch_map,
            (self.token_grid, self.token_grid),
        )
        cassi_map = F.adaptive_avg_pool2d(
            self.cassi_local(backprojection.float()),
            (self.token_grid, self.token_grid),
        )
        patch_tokens = patch_map.flatten(2).transpose(1, 2)
        cassi_tokens = cassi_map.flatten(2).transpose(1, 2)
        return patch_tokens, cassi_tokens

    @torch.no_grad()
    def initialize_teacher_visual_adapter(
        self,
        teacher_state: Dict[str, torch.Tensor],
    ) -> list[str]:
        """Load the frozen teacher's learned CLIP image adapter when available."""
        loaded = []
        target_state = self.visual_adapter.state_dict()
        prefixes = (
            "clip.vision_adapter.",
            "module.clip.vision_adapter.",
        )
        copied = {}
        for target_key in target_state:
            for prefix in prefixes:
                source_key = prefix + target_key
                if source_key in teacher_state:
                    copied[target_key] = teacher_state[source_key]
                    loaded.append(source_key)
                    break
        if copied:
            self.visual_adapter.load_state_dict(copied, strict=True)
        return loaded

    def forward(
        self,
        backprojection: torch.Tensor,
        rgb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        legacy = super().forward(backprojection, rgb)
        visual_global, visual_patches = self._visual_features(rgb)
        spectral_global, band_tokens = self._spectral_features(backprojection)
        patch_tokens, cassi_tokens = self._local_tokens(
            backprojection,
            visual_patches,
        )

        legacy_rgb = legacy["rgb_latent"]
        legacy_spatial = legacy["spatial_latent"]
        legacy_spectral = legacy["spectral_latent"]
        legacy_transport = legacy["transport_tokens"]
        global_context = torch.cat(
            (visual_global, spectral_global, legacy_rgb),
            dim=-1,
        )
        local_context = torch.cat((patch_tokens, cassi_tokens), dim=-1)
        mix = (
            self.max_visual_prompt_mix * torch.sigmoid(self.log_visual_prompt_mix)
        ).to(dtype=legacy_rgb.dtype)

        rgb_delta = self.rgb_visual_delta(
            torch.cat((visual_global, legacy_rgb), dim=-1)
        )
        spatial_delta = self.spatial_visual_delta(global_context)
        spectral_delta = self.spectral_visual_delta(global_context)
        transport_delta = self.transport_visual_delta(local_context)

        legacy["rgb_latent"] = F.normalize(
            legacy_rgb + mix * rgb_delta.to(legacy_rgb),
            dim=-1,
        )
        legacy["spatial_latent"] = F.normalize(
            legacy_spatial + mix * spatial_delta.to(legacy_spatial),
            dim=-1,
        )
        legacy["spectral_latent"] = F.normalize(
            legacy_spectral + mix * spectral_delta.to(legacy_spectral),
            dim=-1,
        )
        legacy["transport_tokens"] = F.normalize(
            legacy_transport + mix * transport_delta.to(legacy_transport),
            dim=-1,
        )
        legacy["visual_global"] = visual_global
        legacy["spectral_observation_global"] = spectral_global
        legacy["spectral_band_tokens"] = band_tokens
        legacy["visual_patch_tokens"] = patch_tokens
        legacy["cassi_local_tokens"] = cassi_tokens
        legacy["visual_prompt_mix"] = mix
        self._last_prompt_aux = {
            "visual_global": visual_global,
            "spectral_observation_global": spectral_global,
            "spectral_band_tokens": band_tokens,
            "visual_patch_tokens": patch_tokens,
            "cassi_local_tokens": cassi_tokens,
            "visual_prompt_mix": mix,
            "visual_rgb_delta_rms": rgb_delta.float().square().mean().sqrt(),
            "visual_spatial_delta_rms": spatial_delta.float().square().mean().sqrt(),
            "visual_spectral_delta_rms": spectral_delta.float().square().mean().sqrt(),
            "visual_transport_delta_rms": transport_delta.float()
            .square()
            .mean()
            .sqrt(),
        }
        return legacy


BRANCH_NAMES = ("rgb", "spatial", "spectral", "transport")


def _mix_to_logit(mix: float, maximum: float) -> float:
    ratio = min(max(float(mix) / float(maximum), 1e-6), 1.0 - 1e-6)
    return math.log(ratio / (1.0 - ratio))


class RoutedVisualPromptEncoder(VisualPromptEncoder):
    """Observation prompt encoder with independent reliability-aware gates."""

    def __init__(
        self,
        *args,
        initial_rgb_mix: float = 0.04488,
        initial_spatial_mix: float = 0.448,
        initial_spectral_mix: float = 0.04488,
        initial_transport_mix: float = 0.04488,
        reliability_scale: float = 0.25,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        initial_mixes = (
            initial_rgb_mix,
            initial_spatial_mix,
            initial_spectral_mix,
            initial_transport_mix,
        )
        self.prompt_branch_logits = nn.Parameter(
            torch.tensor(
                [
                    _mix_to_logit(value, self.max_visual_prompt_mix)
                    for value in initial_mixes
                ],
                dtype=torch.float32,
            )
        )
        self.reliability_scale = float(reliability_scale)
        self.branch_reliability = nn.Sequential(
            nn.LayerNorm(self.text_dim * 3),
            nn.Linear(self.text_dim * 3, 128),
            nn.GELU(),
            nn.Linear(128, len(BRANCH_NAMES)),
        )
        nn.init.zeros_(self.branch_reliability[-1].weight)
        nn.init.zeros_(self.branch_reliability[-1].bias)

        # Retain this legacy parameter for strict V26 checkpoint migration, but
        # do not let the obsolete shared gate compete with the branch router.
        self.log_visual_prompt_mix.requires_grad_(False)

    def branch_mixes(self, global_context: torch.Tensor) -> torch.Tensor:
        base = self.max_visual_prompt_mix * torch.sigmoid(self.prompt_branch_logits)
        reliability = torch.tanh(self.branch_reliability(global_context.float()))
        multiplier = torch.exp(self.reliability_scale * reliability)
        return (base.view(1, len(BRANCH_NAMES)) * multiplier).clamp(
            0.0, self.max_visual_prompt_mix
        )

    def forward(
        self,
        backprojection: torch.Tensor,
        rgb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # Bypass VisualPromptEncoder.forward so the four deltas are not
        # prematurely tied to its legacy shared scalar.
        legacy = ObservationLatentEncoder.forward(self, backprojection, rgb)
        visual_global, visual_patches = self._visual_features(rgb)
        spectral_global, band_tokens = self._spectral_features(backprojection)
        patch_tokens, cassi_tokens = self._local_tokens(
            backprojection,
            visual_patches,
        )

        legacy_rgb = legacy["rgb_latent"]
        legacy_spatial = legacy["spatial_latent"]
        legacy_spectral = legacy["spectral_latent"]
        legacy_transport = legacy["transport_tokens"]
        global_context = torch.cat(
            (visual_global, spectral_global, legacy_rgb),
            dim=-1,
        )
        local_context = torch.cat((patch_tokens, cassi_tokens), dim=-1)
        branch_mix = self.branch_mixes(global_context)

        rgb_delta = self.rgb_visual_delta(
            torch.cat((visual_global, legacy_rgb), dim=-1)
        )
        spatial_delta = self.spatial_visual_delta(global_context)
        spectral_delta = self.spectral_visual_delta(global_context)
        transport_delta = self.transport_visual_delta(local_context)

        def mix_view(index: int, reference: torch.Tensor) -> torch.Tensor:
            shape = (reference.shape[0],) + (1,) * (reference.ndim - 1)
            return branch_mix[:, index].view(shape).to(reference)

        legacy["rgb_latent"] = F.normalize(
            legacy_rgb + mix_view(0, rgb_delta) * rgb_delta.to(legacy_rgb),
            dim=-1,
        )
        legacy["spatial_latent"] = F.normalize(
            legacy_spatial
            + mix_view(1, spatial_delta) * spatial_delta.to(legacy_spatial),
            dim=-1,
        )
        legacy["spectral_latent"] = F.normalize(
            legacy_spectral
            + mix_view(2, spectral_delta) * spectral_delta.to(legacy_spectral),
            dim=-1,
        )
        legacy["transport_tokens"] = F.normalize(
            legacy_transport
            + mix_view(3, transport_delta) * transport_delta.to(legacy_transport),
            dim=-1,
        )
        legacy["visual_global"] = visual_global
        legacy["spectral_observation_global"] = spectral_global
        legacy["spectral_band_tokens"] = band_tokens
        legacy["visual_patch_tokens"] = patch_tokens
        legacy["cassi_local_tokens"] = cassi_tokens
        legacy["visual_prompt_mix"] = branch_mix.mean()
        legacy["visual_prompt_branch_mix"] = branch_mix
        self._last_prompt_aux = {
            "visual_global": visual_global,
            "spectral_observation_global": spectral_global,
            "spectral_band_tokens": band_tokens,
            "visual_patch_tokens": patch_tokens,
            "cassi_local_tokens": cassi_tokens,
            "visual_prompt_mix": branch_mix.mean(),
            "visual_prompt_branch_mix": branch_mix,
            "visual_rgb_delta_rms": rgb_delta.float().square().mean().sqrt(),
            "visual_spatial_delta_rms": (spatial_delta.float().square().mean().sqrt()),
            "visual_spectral_delta_rms": (
                spectral_delta.float().square().mean().sqrt()
            ),
            "visual_transport_delta_rms": (
                transport_delta.float().square().mean().sqrt()
            ),
        }
        return legacy
