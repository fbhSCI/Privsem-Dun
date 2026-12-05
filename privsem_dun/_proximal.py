"""Semantic proximal denoising and cross-modal Sinkhorn transport."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from ._spectral_spatial import SpectralSpatialBlock, SpectralTextConditionedBandMamba
from .physics import cassi_forward_op


def hsi_to_rgb_loss_projection(x: torch.Tensor) -> torch.Tensor:
    """RGB projection matching the weak RGB loss convention in training."""
    _, c, _, _ = x.shape
    ridx = min(c - 1, int(round(0.82 * (c - 1))))
    gidx = min(c - 1, int(round(0.50 * (c - 1))))
    bidx = min(c - 1, int(round(0.18 * (c - 1))))
    return x[:, [ridx, gidx, bidx]].clamp(0, 1)


def weak_proxy_score(
    x: torch.Tensor,
    input_meas: torch.Tensor,
    mask: torch.Tensor,
    rgb_prior: torch.Tensor,
    shift_step: int,
) -> torch.Tensor:
    """Measurement and RGB residual score used to gate proximal updates."""
    meas_res = cassi_forward_op(x, mask, shift_step=shift_step) - input_meas
    rgb_res = hsi_to_rgb_loss_projection(x) - rgb_prior
    return meas_res.abs().flatten(1).mean(dim=1) + 0.25 * rgb_res.abs().flatten(1).mean(
        dim=1
    )


class ResidualGatedProximalAdapter(nn.Module):
    """Small residual adapter for prox outputs, initialized as an identity path."""

    def __init__(self, bands: int, hidden: int = 48):
        super().__init__()
        bands = int(bands)
        hidden = int(max(16, hidden))
        self.net = nn.Sequential(
            nn.Conv2d(bands * 4, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, bands, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        z: torch.Tensor,
        fp_residual: torch.Tensor,
        meas_corr: torch.Tensor,
        rgb_corr: torch.Tensor,
    ) -> torch.Tensor:
        cues = torch.cat(
            [
                z,
                fp_residual.clamp(-0.25, 0.25),
                meas_corr.clamp(-0.25, 0.25),
                rgb_corr.clamp(-0.25, 0.25),
            ],
            dim=1,
        )
        corr = self.net(cues)
        return 0.10 * torch.tanh(corr / 0.10)


class SpatialSpectralTextGate(nn.Module):
    def __init__(self, channels: int, text_dim: int):
        super().__init__()
        self.spa_proj = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, channels * 2)
        )
        self.spe_proj = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, channels * 2)
        )

        nn.init.zeros_(self.spa_proj[-1].weight)
        nn.init.zeros_(self.spa_proj[-1].bias)
        nn.init.zeros_(self.spe_proj[-1].weight)
        nn.init.zeros_(self.spe_proj[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        spa_text: Optional[torch.Tensor],
        spe_text: Optional[torch.Tensor],
        enable_spatial: bool = True,
        enable_spectral: bool = True,
    ) -> torch.Tensor:
        b, c, _, _ = x.shape
        gamma = x.new_zeros((b, c))
        beta = x.new_zeros((b, c))
        if enable_spatial and spa_text is not None:
            sg, sb = self.spa_proj(spa_text).chunk(2, dim=1)
            gamma = gamma + 0.5 * sg
            beta = beta + 0.5 * sb
        if enable_spectral and spe_text is not None:
            eg, eb = self.spe_proj(spe_text).chunk(2, dim=1)
            gamma = gamma + 0.5 * eg
            beta = beta + 0.5 * eb
        gamma = gamma.view(b, c, 1, 1)
        beta = beta.view(b, c, 1, 1)
        return x * (1.0 + gamma) + beta


class RGBInjection(nn.Module):
    def __init__(self, feat_ch: int, text_dim: int):
        super().__init__()
        self.rgb_proj = nn.Conv2d(3, feat_ch, 3, padding=1)
        self.gate = nn.Sequential(
            nn.LayerNorm(text_dim * 2 + feat_ch),
            nn.Linear(text_dim * 2 + feat_ch, feat_ch),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.gate[1].weight)
        nn.init.constant_(self.gate[1].bias, -2.0)

    def forward(
        self,
        feat: torch.Tensor,
        rgb: torch.Tensor,
        spa: torch.Tensor,
        spe: torch.Tensor,
    ) -> torch.Tensor:
        rgb = F.interpolate(
            rgb, size=feat.shape[-2:], mode="bilinear", align_corners=False
        )
        rf = self.rgb_proj(rgb)
        desc = torch.cat([feat.mean(dim=(2, 3)), spa, spe], dim=1)
        w = self.gate(desc).view(feat.shape[0], feat.shape[1], 1, 1)
        return feat + w * rf


class CrossModalOTSemanticGate(nn.Module):
    # short visible dominant, smooth spectrum, blue object, bright background

    # visual patch→text token
    # visual patch→text token

    # cross-modal optimal-transport semantic gating module
    def __init__(
        self,
        channels: int,
        text_dim: int = 256,
        grid_size: int = 16,
        sinkhorn_iters: int = 4,
        tau: float = 0.07,
        init_alpha: float = 0.12,
    ):
        super().__init__()
        self.channels = int(channels)
        self.text_dim = int(text_dim)
        self.grid_size = int(grid_size)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.tau = float(tau)

        self.visual_proj = nn.Conv2d(channels, text_dim, 1)
        self.semantic_gate = nn.Sequential(
            nn.Conv2d(text_dim, channels, 1),
            nn.Tanh(),
        )
        self.semantic_bias = nn.Conv2d(text_dim, channels, 1)

        nn.init.zeros_(self.semantic_gate[0].weight)
        nn.init.zeros_(self.semantic_gate[0].bias)
        nn.init.zeros_(self.semantic_bias.weight)
        nn.init.zeros_(self.semantic_bias.bias)

        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    @staticmethod
    def _conf(text_confidence, batch: int, device, dtype):
        if text_confidence is None:
            return torch.ones(batch, 1, 1, 1, device=device, dtype=dtype)

        if not torch.is_tensor(text_confidence):
            text_confidence = torch.tensor(text_confidence, device=device, dtype=dtype)

        text_confidence = text_confidence.to(device=device, dtype=dtype)

        if text_confidence.dim() == 0:
            text_confidence = text_confidence.view(1).repeat(batch)

        if text_confidence.dim() > 1:
            text_confidence = text_confidence.view(text_confidence.shape[0], -1).mean(
                dim=1
            )

        if text_confidence.shape[0] == 1 and batch > 1:
            text_confidence = text_confidence.repeat(batch)

        if text_confidence.shape[0] != batch:
            text_confidence = text_confidence[:batch]

        return text_confidence.clamp(0, 1).view(batch, 1, 1, 1)

    def _sinkhorn(
        self, logits: torch.Tensor, token_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        batch, locations, tokens = logits.shape

        if token_mask is None:
            token_mask = torch.ones(
                batch, tokens, device=logits.device, dtype=torch.bool
            )
        else:
            token_mask = token_mask.to(device=logits.device, dtype=torch.bool)

        logits = logits.masked_fill(~token_mask[:, None, :], -1.0e4)

        log_p = logits
        log_mu = torch.full(
            (batch, locations),
            -torch.log(
                torch.tensor(float(locations), device=logits.device, dtype=logits.dtype)
            ),
            device=logits.device,
            dtype=logits.dtype,
        )

        valid = token_mask.float().sum(dim=1).clamp_min(1.0).to(dtype=logits.dtype)
        log_nu = torch.log(
            token_mask.to(dtype=logits.dtype).clamp_min(1e-8)
        ) - torch.log(valid[:, None])

        for _ in range(max(1, self.sinkhorn_iters)):
            log_p = log_p + (log_mu - torch.logsumexp(log_p, dim=2)).unsqueeze(2)
            log_p = log_p + (log_nu - torch.logsumexp(log_p, dim=1)).unsqueeze(1)

        return torch.exp(log_p).clamp_min(0.0)

    def forward(
        self,
        feat: torch.Tensor,
        text_tokens: Optional[torch.Tensor],
        token_mask: Optional[torch.Tensor] = None,
        text_confidence: Optional[torch.Tensor] = None,
        runtime_scale: float | torch.Tensor = 1.0,
        return_aux: bool = False,
    ):
        if text_tokens is None:
            return (feat, {}) if return_aux else feat

        b, c, h, w = feat.shape
        g = min(self.grid_size, h, w)

        pooled = F.adaptive_avg_pool2d(feat, output_size=(g, g))
        visual = self.visual_proj(pooled).flatten(2).transpose(1, 2)
        visual = F.normalize(visual, dim=-1)

        text = F.normalize(text_tokens.to(device=feat.device, dtype=feat.dtype), dim=-1)

        logits = torch.bmm(visual, text.transpose(1, 2)) / max(self.tau, 1e-4)
        p = self._sinkhorn(logits, token_mask)

        semantic = torch.bmm(p * float(g * g), text)
        semantic_grid = (
            semantic.transpose(1, 2).contiguous().view(b, self.text_dim, g, g)
        )
        semantic_map = semantic_grid
        semantic_map = F.interpolate(
            semantic_map, size=(h, w), mode="bilinear", align_corners=False
        )

        gate = self.semantic_gate(semantic_map)
        bias = self.semantic_bias(semantic_map)

        conf = self._conf(text_confidence, b, feat.device, feat.dtype)

        if not torch.is_tensor(runtime_scale):
            runtime_scale = torch.tensor(
                float(runtime_scale), device=feat.device, dtype=feat.dtype
            )

        runtime_scale = runtime_scale.to(device=feat.device, dtype=feat.dtype).clamp(
            0, 1.5
        )
        strength = torch.tanh(self.alpha).to(feat.dtype) * runtime_scale * conf

        out = feat * (1.0 + strength * gate) + strength * bias

        if not return_aux:
            return out

        entropy = -(p.clamp_min(1e-8) * p.clamp_min(1e-8).log()).sum(dim=(1, 2)).mean()
        aux = {
            "cot_transport_entropy": entropy,
            "cot_gate_strength": strength.mean(),
            "cot_semantic_grid": semantic_grid,
        }
        return out, aux


class SemanticProximalDenoiser(nn.Module):
    def __init__(
        self,
        bands: int = 28,
        dim: int = 28,
        text_dim: int = 256,
        image_size: int = 256,
        prox_blocks: int = 1,
        use_checkpoint: bool = False,
        use_rgb_injection: bool = True,
        use_cot_semantic_gate: bool = False,
        cot_grid_size: int = 16,
        cot_sinkhorn_iters: int = 4,
        cot_tau: float = 0.07,
    ):
        super().__init__()
        self.bands = int(bands)
        self.dim = int(dim)
        self.text_dim = int(text_dim)
        self.use_rgb_injection = bool(use_rgb_injection)
        self.use_cot_semantic_gate = bool(use_cot_semantic_gate)

        self.input_adapter = nn.Sequential(
            nn.Conv2d(bands * 2 + 3, bands, 3, padding=1),
            nn.Tanh(),
        )
        self.input_scale = nn.Parameter(torch.tensor(0.04))

        self.embedding_x = nn.Conv2d(bands, dim, 3, padding=1, bias=False)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

        self.encoder1_down_x = nn.Conv2d(
            dim, dim * 2, 4, stride=2, padding=1, bias=False
        )

        self.encoder2_attn = SpectralSpatialBlock(
            in_channels=dim * 2,
            out_channels=dim * 2,
            num_blocks=max(1, prox_blocks),
            drop_path=0.0,
            H=image_size // 2,
            W=image_size // 2,
            text_dim=text_dim,
            use_checkpoint=use_checkpoint,
        )

        self.encoder2_down_x = nn.Conv2d(
            dim * 2, dim * 4, 4, stride=2, padding=1, bias=False
        )

        self.bottleneck = SpectralSpatialBlock(
            in_channels=dim * 4,
            out_channels=dim * 4,
            num_blocks=max(1, prox_blocks),
            drop_path=0.0,
            H=image_size // 4,
            W=image_size // 4,
            text_dim=text_dim,
            use_checkpoint=use_checkpoint,
        )

        self.decoder1_up = nn.ConvTranspose2d(dim * 4, dim * 2, 2, stride=2)
        self.decoder1_fuse = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)

        self.decoder1_attn = SpectralSpatialBlock(
            in_channels=dim * 2,
            out_channels=dim * 2,
            num_blocks=max(1, prox_blocks),
            drop_path=0.0,
            H=image_size // 2,
            W=image_size // 2,
            text_dim=text_dim,
            use_checkpoint=use_checkpoint,
        )

        self.decoder2_up = nn.ConvTranspose2d(dim * 2, dim, 2, stride=2)

        self.final_txt_gate = SpatialSpectralTextGate(dim, text_dim)

        if self.use_cot_semantic_gate:
            self.cot_semantic_gate_dec1 = CrossModalOTSemanticGate(
                dim * 2,
                text_dim=text_dim,
                grid_size=cot_grid_size,
                sinkhorn_iters=cot_sinkhorn_iters,
                tau=cot_tau,
                init_alpha=0.12,
            )
            self.cot_semantic_gate_full = CrossModalOTSemanticGate(
                dim,
                text_dim=text_dim,
                grid_size=cot_grid_size,
                sinkhorn_iters=cot_sinkhorn_iters,
                tau=cot_tau,
                init_alpha=0.08,
            )

        self.output_proj = nn.Conv2d(dim, bands, 3, padding=1, bias=False)
        self.res_scale = nn.Parameter(torch.tensor(0.06))

        if self.use_rgb_injection:
            self.rgb_inj_enc2 = RGBInjection(dim * 2, text_dim)
            self.rgb_inj_bottleneck = RGBInjection(dim * 4, text_dim)
            self.rgb_inj_dec1 = RGBInjection(dim * 2, text_dim)

        self.band_mamba = SpectralTextConditionedBandMamba(
            channels=bands,
            text_dim=text_dim,
            token_dim=32,
            d_state=16,
            dt_rank=6,
        )
        self.enable_spatial_text_path = True
        self.enable_spectral_text_path = True

    def configure_text_paths(
        self,
        spatial_enabled: bool = True,
        spectral_enabled: bool = True,
    ) -> None:
        self.enable_spatial_text_path = bool(spatial_enabled)
        self.enable_spectral_text_path = bool(spectral_enabled)

    @staticmethod
    def _collect_fusion_weights(*aux_lists):
        ws = []
        for aux in aux_lists:
            if isinstance(aux, list):
                for item in aux:
                    if isinstance(item, dict) and "fusion_weights" in item:
                        ws.append(item["fusion_weights"])
        if not ws:
            return None
        return torch.stack(ws, dim=0).mean(dim=0)

    def forward(
        self,
        v: torch.Tensor,
        rgb: torch.Tensor,
        prior: torch.Tensor,
        spa_txt: torch.Tensor,
        spe_txt: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        text_token_mask: Optional[torch.Tensor] = None,
        text_confidence: Optional[torch.Tensor] = None,
        semantic_gate_scale: float | torch.Tensor = 1.0,
        return_aux: bool = False,
    ):
        if prior.shape[-2:] != v.shape[-2:]:
            prior = F.interpolate(
                prior, size=v.shape[-2:], mode="bilinear", align_corners=False
            )

        if rgb.shape[-2:] != v.shape[-2:]:
            rgb = F.interpolate(
                rgb, size=v.shape[-2:], mode="bilinear", align_corners=False
            )

        batch = int(v.shape[0])
        spa_active = spa_txt if self.enable_spatial_text_path else None
        spe_active = spe_txt if self.enable_spectral_text_path else None
        spa_dense = (
            spa_txt
            if self.enable_spatial_text_path and spa_txt is not None
            else v.new_zeros((batch, self.text_dim))
        )
        spe_dense = (
            spe_txt
            if self.enable_spectral_text_path and spe_txt is not None
            else v.new_zeros((batch, self.text_dim))
        )

        delta_in = self.input_adapter(torch.cat([v, prior, rgb], dim=1))
        x_in = (v + torch.tanh(self.input_scale) * delta_in).clamp(0, 1)

        x = self.lrelu(self.embedding_x(x_in))
        x_down1 = self.encoder1_down_x(x)

        if self.use_rgb_injection:
            x_down1 = self.rgb_inj_enc2(x_down1, rgb, spa_dense, spe_dense)

        if return_aux:
            x2, aux_e2 = self.encoder2_attn(
                x_down1,
                spa_text=spa_active,
                spe_text=spe_active,
                return_aux=True,
            )
        else:
            x2 = self.encoder2_attn(
                x_down1,
                spa_text=spa_active,
                spe_text=spe_active,
                return_aux=False,
            )
            aux_e2 = None

        x_down2 = self.encoder2_down_x(x2)

        if self.use_rgb_injection:
            x_down2 = self.rgb_inj_bottleneck(x_down2, rgb, spa_dense, spe_dense)

        if return_aux:
            x_bottleneck, aux_b = self.bottleneck(
                x_down2,
                spa_text=spa_active,
                spe_text=spe_active,
                return_aux=True,
            )
        else:
            x_bottleneck = self.bottleneck(
                x_down2,
                spa_text=spa_active,
                spe_text=spe_active,
                return_aux=False,
            )
            aux_b = None

        x_up1 = self.decoder1_up(x_bottleneck)

        if x_up1.shape[-2:] != x2.shape[-2:]:
            x_up1 = F.interpolate(
                x_up1, size=x2.shape[-2:], mode="bilinear", align_corners=False
            )

        x_cat1 = torch.cat([x_up1, x2], dim=1)
        x_fused1 = self.decoder1_fuse(x_cat1)

        if self.use_rgb_injection:
            x_fused1 = self.rgb_inj_dec1(x_fused1, rgb, spa_dense, spe_dense)

        cot_aux = {}
        cot_strengths_local = []
        cot_entropies_local = []

        def _record_cot(prefix: str, aux_dict):
            if not isinstance(aux_dict, dict):
                return
            if "cot_gate_strength" in aux_dict:
                val = aux_dict["cot_gate_strength"]
                cot_aux[f"{prefix}_cot_gate_strength"] = val
                cot_strengths_local.append(val)
            if "cot_transport_entropy" in aux_dict:
                val = aux_dict["cot_transport_entropy"]
                cot_aux[f"{prefix}_cot_transport_entropy"] = val
                cot_entropies_local.append(val)
            if "cot_semantic_grid" in aux_dict:
                cot_aux[f"{prefix}_cot_semantic_grid"] = aux_dict["cot_semantic_grid"]

        if self.use_cot_semantic_gate:
            if return_aux:
                x_fused1, cot_dec1 = self.cot_semantic_gate_dec1(
                    x_fused1,
                    text_tokens if self.enable_spatial_text_path else None,
                    token_mask=text_token_mask,
                    text_confidence=text_confidence,
                    runtime_scale=semantic_gate_scale,
                    return_aux=True,
                )
                _record_cot("dec1", cot_dec1)
            else:
                x_fused1 = self.cot_semantic_gate_dec1(
                    x_fused1,
                    text_tokens if self.enable_spatial_text_path else None,
                    token_mask=text_token_mask,
                    text_confidence=text_confidence,
                    runtime_scale=semantic_gate_scale,
                    return_aux=False,
                )

        if return_aux:
            x_dec1, aux_d1 = self.decoder1_attn(
                x_fused1,
                spa_text=spa_active,
                spe_text=spe_active,
                return_aux=True,
            )
        else:
            x_dec1 = self.decoder1_attn(
                x_fused1,
                spa_text=spa_active,
                spe_text=spe_active,
                return_aux=False,
            )
            aux_d1 = None

        x_up2 = self.decoder2_up(x_dec1)

        if x_up2.shape[-2:] != x.shape[-2:]:
            x_up2 = F.interpolate(
                x_up2, size=x.shape[-2:], mode="bilinear", align_corners=False
            )

        if self.use_cot_semantic_gate:
            if return_aux:
                x_up2, cot_full = self.cot_semantic_gate_full(
                    x_up2,
                    text_tokens if self.enable_spatial_text_path else None,
                    token_mask=text_token_mask,
                    text_confidence=text_confidence,
                    runtime_scale=semantic_gate_scale,
                    return_aux=True,
                )
                _record_cot("full", cot_full)
            else:
                x_up2 = self.cot_semantic_gate_full(
                    x_up2,
                    text_tokens if self.enable_spatial_text_path else None,
                    token_mask=text_token_mask,
                    text_confidence=text_confidence,
                    runtime_scale=semantic_gate_scale,
                    return_aux=False,
                )

        x_up2 = self.final_txt_gate(
            x_up2,
            spa_active,
            spe_active,
            enable_spatial=self.enable_spatial_text_path,
            enable_spectral=self.enable_spectral_text_path,
        )

        if cot_strengths_local:
            cot_aux["cot_gate_strength"] = torch.stack(cot_strengths_local).mean()
        if cot_entropies_local:
            cot_aux["cot_transport_entropy"] = torch.stack(cot_entropies_local).mean()

        residual = self.output_proj(x_up2)
        z = (x_in + torch.tanh(self.res_scale) * residual).clamp(0, 1)
        z = self.band_mamba(z, spe_text=spe_active).clamp(0, 1)

        if not return_aux:
            return z

        aux = {
            "feat_full": x_up2,
            "feat_mid": x_dec1,
            "fusion_weights": self._collect_fusion_weights(aux_e2, aux_b, aux_d1),
            "spatial_text_path_enabled": x_up2.new_tensor(
                float(self.enable_spatial_text_path)
            ),
            "spectral_text_path_enabled": x_up2.new_tensor(
                float(self.enable_spectral_text_path)
            ),
        }
        aux.update(cot_aux)
        return z, aux
