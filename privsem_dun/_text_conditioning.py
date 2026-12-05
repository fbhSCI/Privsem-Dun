"""CLIP language conditioning and spectral transport for the KAIST teacher."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import CLIPModel, CLIPTokenizer

from ._proximal import SemanticProximalDenoiser


class FrozenCLIPAdapter(nn.Module):
    def __init__(
        self,
        clip_name: str = "openai/clip-vit-base-patch32",
        out_dim: int = 256,
        max_length: int = 77,
    ):
        super().__init__()

        self.clip = CLIPModel.from_pretrained(clip_name)
        self.tokenizer = CLIPTokenizer.from_pretrained(clip_name)

        for p in self.clip.parameters():
            p.requires_grad = False

        hidden = self.clip.config.projection_dim
        text_hidden = int(self.clip.config.text_config.hidden_size)

        self.vision_adapter = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.text_adapter = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.text_token_adapter = nn.Sequential(
            nn.LayerNorm(text_hidden),
            nn.Linear(text_hidden, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

        self.max_length = int(max_length)
        self.register_buffer(
            "mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1),
            persistent=False,
        )

    def _normalize_text_list(self, texts, batch_size: int) -> List[str]:
        if texts is None:
            texts = [""] * batch_size
        if isinstance(texts, str):
            texts = [texts] * batch_size
        texts = list(texts)
        if len(texts) == 1 and batch_size > 1:
            texts = texts * batch_size
        if len(texts) < batch_size:
            texts = texts + [texts[-1] if texts else ""] * (batch_size - len(texts))
        if len(texts) > batch_size:
            texts = texts[:batch_size]
        return texts

    def preprocess_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            rgb.clamp(0, 1), size=(224, 224), mode="bilinear", align_corners=False
        )
        return (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)

    def encode_image(self, rgb: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feat = self.clip.get_image_features(pixel_values=self.preprocess_rgb(rgb))
        feat = F.normalize(feat, dim=-1)
        return F.normalize(self.vision_adapter(feat), dim=-1)

    def encode_text(self, texts, device: torch.device, batch_size: int) -> torch.Tensor:
        texts = self._normalize_text_list(texts, batch_size)
        toks = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            feat = self.clip.get_text_features(**toks)
        feat = F.normalize(feat, dim=-1)
        return F.normalize(self.text_adapter(feat), dim=-1)

    def encode_text_tokens(
        self, texts, device: torch.device, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        texts = self._normalize_text_list(texts, batch_size)
        toks = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            out = self.clip.text_model(
                input_ids=toks.input_ids, attention_mask=toks.attention_mask
            )
            token_feat = out.last_hidden_state

        token_feat = F.normalize(self.text_token_adapter(token_feat), dim=-1)
        token_mask = toks.attention_mask.bool()
        special_ids = [
            self.tokenizer.bos_token_id,
            self.tokenizer.eos_token_id,
            self.tokenizer.pad_token_id,
        ]
        for sid in special_ids:
            if sid is not None:
                token_mask = token_mask & toks.input_ids.ne(int(sid))
        empty = ~token_mask.any(dim=1)
        if empty.any():
            token_mask[empty] = toks.attention_mask.bool()[empty]
        return token_feat, token_mask


DICTIONARY_HEADER = re.compile(r"^\[V9DICT:([^\]]+)\]\s*(.*)$", flags=re.DOTALL)


class LanguageOnlyCLIPAdapter(nn.Module):
    """Encode visual observations and training-only language prompts."""

    def __init__(
        self,
        existing: nn.Module,
        out_dim: int,
        dictionary_size: int = 64,
        queue_size: int = 256,
        contrastive_weight: float = 0.15,
    ):
        super().__init__()
        self.clip = existing.clip
        self.tokenizer = existing.tokenizer
        self.vision_adapter = existing.vision_adapter
        self.text_adapter = existing.text_adapter
        self.text_token_adapter = existing.text_token_adapter
        self.max_length = int(existing.max_length)
        self.register_buffer("mean", existing.mean.detach().clone(), persistent=False)
        self.register_buffer("std", existing.std.detach().clone(), persistent=False)

        self.dictionary_size = int(dictionary_size)
        self.curve_size = 28
        self.spec_dim = self.dictionary_size + self.curve_size + 1
        self.spec_encoder = nn.Sequential(
            nn.LayerNorm(self.spec_dim),
            nn.Linear(self.spec_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        nn.init.zeros_(self.spec_encoder[-1].weight)
        nn.init.zeros_(self.spec_encoder[-1].bias)
        self.log_spec_mix = nn.Parameter(torch.tensor(-1.10))

        self.queue_size = int(max(0, queue_size))
        self.contrastive_weight = float(contrastive_weight)
        if not 0.0 <= self.contrastive_weight <= 1.0:
            raise ValueError(
                f"contrastive_weight must be in [0, 1], got {self.contrastive_weight}"
            )
        self.register_buffer("image_queue", torch.zeros(self.queue_size, out_dim))
        self.register_buffer("text_queue", torch.zeros(self.queue_size, out_dim))
        self.register_buffer("queue_ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("queue_count", torch.zeros((), dtype=torch.long))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def _normalize_text_list(self, texts, batch_size: int) -> List[str]:
        if texts is None:
            texts = [""] * batch_size
        if isinstance(texts, str):
            texts = [texts] * batch_size
        texts = list(texts)
        if len(texts) == 1 and batch_size > 1:
            texts = texts * batch_size
        if len(texts) < batch_size:
            texts.extend([texts[-1] if texts else ""] * (batch_size - len(texts)))
        return [str(value) for value in texts[:batch_size]]

    def preprocess_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        image = F.interpolate(
            rgb.clamp(0, 1), size=(224, 224), mode="bilinear", align_corners=False
        )
        return (image - self.mean.to(image.device, image.dtype)) / self.std.to(
            image.device, image.dtype
        )

    def encode_image(self, rgb: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feature = self.clip.get_image_features(
                pixel_values=self.preprocess_rgb(rgb)
            )
        feature = F.normalize(feature, dim=-1)
        return F.normalize(self.vision_adapter(feature), dim=-1)

    def encode_text(self, texts, device: torch.device, batch_size: int) -> torch.Tensor:
        normalized = self._normalize_text_list(texts, batch_size)
        clean, descriptor, valid = self._parse_descriptors(normalized, device)
        tokens = self.tokenizer(
            clean,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            feature = self.clip.get_text_features(**tokens)
        feature = F.normalize(self.text_adapter(F.normalize(feature, dim=-1)), dim=-1)

        descriptor = descriptor.to(dtype=feature.dtype)
        valid = valid.to(dtype=feature.dtype)
        spectral_delta = torch.tanh(self.spec_encoder(descriptor))
        mix = torch.sigmoid(self.log_spec_mix).to(dtype=feature.dtype)
        return F.normalize(feature + valid * mix * spectral_delta, dim=-1)

    def encode_text_tokens(
        self,
        texts,
        device: torch.device,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        normalized = self._normalize_text_list(texts, batch_size)
        clean, _, _ = self._parse_descriptors(normalized, device)
        tokens = self.tokenizer(
            clean,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            output = self.clip.text_model(
                input_ids=tokens.input_ids,
                attention_mask=tokens.attention_mask,
            )
        token_feature = F.normalize(
            self.text_token_adapter(output.last_hidden_state), dim=-1
        )
        return token_feature, tokens.attention_mask.bool()

    def _parse_descriptors(
        self,
        texts: Sequence[str],
        device: torch.device,
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        clean: List[str] = []
        descriptors: List[List[float]] = []
        valid: List[float] = []
        for text in texts:
            match = DICTIONARY_HEADER.match(str(text).strip())
            if match is None:
                clean.append(str(text))
                descriptors.append([0.0] * self.spec_dim)
                valid.append(0.0)
                continue

            parts = match.group(1).split("|")
            if len(parts) != 3:
                raise ValueError("V9DICT must contain weights, curve, and confidence")
            weights = [float(value) for value in parts[0].split(",") if value.strip()]
            curve = [float(value) for value in parts[1].split(",") if value.strip()]
            confidence = float(parts[2])
            if len(weights) != self.dictionary_size:
                raise ValueError(
                    f"Expected {self.dictionary_size} dictionary weights, got {len(weights)}"
                )
            if len(curve) != self.curve_size:
                raise ValueError(
                    f"Expected {self.curve_size} curve values, got {len(curve)}"
                )
            values = weights + curve + [confidence]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("V9DICT contains a non-finite value")
            clean.append(match.group(2).strip())
            descriptors.append(values)
            valid.append(max(0.0, min(1.0, confidence)))

        descriptor_tensor = torch.tensor(
            descriptors, device=device, dtype=torch.float32
        )
        valid_tensor = torch.tensor(valid, device=device, dtype=torch.float32).view(
            -1, 1
        )
        return clean, descriptor_tensor, torch.zeros_like(valid_tensor)

    def runtime_descriptor(
        self,
        texts,
        device: torch.device,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        normalized = self._normalize_text_list(texts, batch_size)
        _, descriptor, valid = self._parse_descriptors(normalized, device)
        return descriptor, valid


class BandTextOptimalTransportPrompt(nn.Module):
    """Align spectral-language tokens with the 28 reconstruction bands."""

    def __init__(
        self,
        bands: int = 28,
        text_dim: int = 256,
        prompt_rank: int = 8,
        sinkhorn_iters: int = 5,
        tau: float = 0.08,
        max_gain: float = 0.10,
        max_bias: float = 0.015,
        runtime_denom: float = 0.25,
    ):
        super().__init__()
        self.bands = int(bands)
        self.text_dim = int(text_dim)
        self.prompt_rank = int(prompt_rank)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.tau = float(tau)
        self.max_gain = float(max_gain)
        self.max_bias = float(max_bias)
        self.runtime_denom = max(float(runtime_denom), 1e-6)

        basis, wavelengths = self._load_prompt_basis(self.bands, self.prompt_rank)
        self.spectral_prompt_bank = nn.Parameter(torch.from_numpy(basis))
        self.register_buffer(
            "wavelengths_nm", torch.from_numpy(wavelengths), persistent=True
        )

        self.stat_projection = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, text_dim),
            nn.SiLU(),
            nn.Linear(text_dim, text_dim),
        )
        self.basis_projection = nn.Sequential(
            nn.LayerNorm(prompt_rank),
            nn.Linear(prompt_rank, text_dim),
            nn.SiLU(),
            nn.Linear(text_dim, text_dim),
        )
        self.wavelength_projection = nn.Sequential(
            nn.Linear(4, text_dim),
            nn.SiLU(),
            nn.Linear(text_dim, text_dim),
        )
        self.modulator = nn.Sequential(
            nn.LayerNorm(text_dim * 4),
            nn.Linear(text_dim * 4, text_dim),
            nn.SiLU(),
            nn.Linear(text_dim, 2),
        )
        nn.init.zeros_(self.modulator[-1].weight)
        nn.init.zeros_(self.modulator[-1].bias)
        self.log_strength = nn.Parameter(torch.tensor(-1.20))

    @staticmethod
    def _fallback_basis(bands: int, rank: int) -> np.ndarray:
        positions = np.linspace(0.0, 1.0, bands, dtype=np.float32)
        centers = np.linspace(0.0, 1.0, rank, dtype=np.float32)
        width = max(0.10, 1.25 / max(rank - 1, 1))
        basis = np.exp(-0.5 * ((positions[None, :] - centers[:, None]) / width) ** 2)
        return (basis / np.maximum(basis.max(axis=1, keepdims=True), 1e-6)).astype(
            np.float32
        )

    @classmethod
    def _load_prompt_basis(cls, bands: int, rank: int):
        path = os.environ.get("PRIVSEM_DUN_PROMPT_BASIS") or os.environ.get(
            "NEWTEXT_V8_BASIS"
        )
        basis = None
        wavelengths = None
        if path:
            with np.load(path, allow_pickle=False) as artifact:
                candidate = np.asarray(
                    artifact.get("spectral_basis_28"), dtype=np.float32
                )
                wave_candidate = np.asarray(
                    artifact.get("wavelengths_nm"), dtype=np.float32
                )
            if candidate.shape == (rank, bands) and np.all(np.isfinite(candidate)):
                basis = candidate
            if wave_candidate.shape == (bands,) and np.all(np.isfinite(wave_candidate)):
                wavelengths = wave_candidate
        if basis is None:
            basis = cls._fallback_basis(bands, rank)
        if wavelengths is None:
            wavelengths = np.linspace(450.0, 650.0, bands, dtype=np.float32)
        return basis.astype(np.float32), wavelengths.astype(np.float32)

    @staticmethod
    def _confidence(value, batch: int, device, dtype) -> torch.Tensor:
        if value is None:
            return torch.ones(batch, 1, device=device, dtype=dtype)
        value = torch.as_tensor(value, device=device, dtype=dtype)
        if value.ndim == 0:
            value = value.repeat(batch)
        value = value.reshape(value.shape[0], -1).mean(dim=1)
        if value.shape[0] == 1 and batch > 1:
            value = value.repeat(batch)
        return value[:batch].clamp(0.0, 1.0).view(batch, 1)

    def _sinkhorn(
        self, logits: torch.Tensor, token_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        batch, bands, tokens = logits.shape
        if token_mask is None:
            token_mask = torch.ones(
                batch, tokens, device=logits.device, dtype=torch.bool
            )
        else:
            token_mask = token_mask.to(device=logits.device, dtype=torch.bool)

        work = logits.float().masked_fill(~token_mask[:, None, :], -1.0e4)
        log_mu = work.new_full((batch, bands), -math.log(float(bands)))
        valid = token_mask.float().sum(dim=1).clamp_min(1.0)
        log_nu = torch.log(token_mask.float().clamp_min(1e-8)) - torch.log(
            valid[:, None]
        )
        log_plan = work
        for _ in range(max(1, self.sinkhorn_iters)):
            log_plan = log_plan + (log_mu - torch.logsumexp(log_plan, dim=2)).unsqueeze(
                2
            )
            log_plan = log_plan + (log_nu - torch.logsumexp(log_plan, dim=1)).unsqueeze(
                1
            )
        plan = torch.exp(log_plan) * token_mask[:, None, :].float()
        return plan.to(dtype=logits.dtype)

    def _band_statistics(self, cube: torch.Tensor) -> torch.Tensor:
        mean = cube.mean(dim=(2, 3))
        std = (
            cube.float().var(dim=(2, 3), unbiased=False).add(1e-8).sqrt().to(cube.dtype)
        )
        grad_x = (cube[..., 1:] - cube[..., :-1]).abs().mean(dim=(2, 3))
        grad_y = (cube[..., 1:, :] - cube[..., :-1, :]).abs().mean(dim=(2, 3))
        return torch.stack([mean, std, grad_x, grad_y], dim=-1)

    def _wavelength_features(self, device, dtype) -> torch.Tensor:
        wave = self.wavelengths_nm.to(device=device, dtype=dtype)
        value = (wave - wave.min()) / (wave.max() - wave.min()).clamp_min(1e-6)
        return torch.stack(
            [
                value,
                value.square(),
                torch.sin(math.pi * value),
                torch.cos(math.pi * value),
            ],
            dim=-1,
        )

    def forward(
        self,
        cube: torch.Tensor,
        spectral_tokens: Optional[torch.Tensor],
        token_mask: Optional[torch.Tensor] = None,
        text_confidence: Optional[torch.Tensor] = None,
        runtime_scale: float | torch.Tensor = 1.0,
        return_aux: bool = False,
    ):
        if spectral_tokens is None:
            return (cube, {}) if return_aux else cube

        batch, bands, _, _ = cube.shape
        if bands != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {bands}")

        stats = self._band_statistics(cube)
        basis = self.spectral_prompt_bank.transpose(0, 1).to(
            device=cube.device, dtype=cube.dtype
        )
        basis = basis.unsqueeze(0).expand(batch, -1, -1)
        wavelength = self._wavelength_features(cube.device, cube.dtype)
        wavelength = wavelength.unsqueeze(0).expand(batch, -1, -1)
        query = (
            self.stat_projection(stats)
            + self.basis_projection(basis)
            + self.wavelength_projection(wavelength)
        )
        query = F.normalize(query, dim=-1)

        text = F.normalize(
            spectral_tokens.to(device=cube.device, dtype=cube.dtype), dim=-1
        )
        logits = torch.bmm(query, text.transpose(1, 2)) / max(self.tau, 1e-4)
        plan = self._sinkhorn(logits, token_mask)
        semantic = torch.bmm(plan * float(self.bands), text)

        fused = torch.cat([query, semantic, query * semantic, query - semantic], dim=-1)
        modulation = self.modulator(fused)
        gain = torch.tanh(modulation[..., 0])
        bias = torch.tanh(modulation[..., 1])

        confidence = self._confidence(text_confidence, batch, cube.device, cube.dtype)
        runtime = torch.as_tensor(runtime_scale, device=cube.device, dtype=cube.dtype)
        runtime = (runtime / self.runtime_denom).clamp(0.0, 1.5)
        if runtime.ndim > 0:
            runtime = runtime.reshape(-1).mean()
        strength = (
            torch.sigmoid(self.log_strength).to(cube.dtype) * runtime * confidence
        )
        strength4d = strength.view(batch, 1, 1, 1)
        output = cube * (1.0 + self.max_gain * strength4d * gain[:, :, None, None])
        output = output + self.max_bias * strength4d * bias[:, :, None, None]
        output = output.clamp(0.0, 1.0)

        if not return_aux:
            return output
        entropy = (
            -(plan.float().clamp_min(1e-8) * plan.float().clamp_min(1e-8).log())
            .sum(dim=(1, 2))
            .mean()
        )
        alignment = (plan.float() * logits.float()).sum(dim=(1, 2)).mean()
        aux = {
            "spectral_ot_entropy": entropy,
            "spectral_ot_alignment": alignment,
            "spectral_prompt_strength": strength.mean(),
            "spectral_prompt_modulation_rms": modulation.float().square().mean().sqrt(),
            "spectral_prompt_confidence": confidence.mean(),
        }
        return output, aux


class SpectralTransportDenoiser(SemanticProximalDenoiser):
    def __init__(self, *args, band_prompt_rank: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.enable_band_prompt = (
            os.environ.get("NEWTEXT_V8_ENABLE_BAND_PROMPT", "1") != "0"
        )
        runtime_denom = float(os.environ.get("NEWTEXT_V8_RUNTIME_DENOM", "0.25"))
        self.band_text_prompt = BandTextOptimalTransportPrompt(
            bands=self.bands,
            text_dim=self.text_dim,
            prompt_rank=band_prompt_rank,
            sinkhorn_iters=int(kwargs.get("cot_sinkhorn_iters", 5)),
            tau=float(kwargs.get("cot_tau", 0.08)),
            runtime_denom=runtime_denom,
        )

    def forward(
        self,
        v: torch.Tensor,
        rgb: torch.Tensor,
        prior: torch.Tensor,
        spa_txt: torch.Tensor,
        spe_txt: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        text_token_mask: Optional[torch.Tensor] = None,
        spectral_tokens: Optional[torch.Tensor] = None,
        spectral_token_mask: Optional[torch.Tensor] = None,
        text_confidence: Optional[torch.Tensor] = None,
        semantic_gate_scale: float | torch.Tensor = 1.0,
        return_aux: bool = False,
    ):
        result = super().forward(
            v,
            rgb,
            prior,
            spa_txt,
            spe_txt,
            text_tokens=text_tokens,
            text_token_mask=text_token_mask,
            text_confidence=text_confidence,
            semantic_gate_scale=semantic_gate_scale,
            return_aux=return_aux,
        )
        if not self.enable_band_prompt:
            return result
        if not return_aux:
            return self.band_text_prompt(
                result,
                spectral_tokens,
                token_mask=spectral_token_mask,
                text_confidence=text_confidence,
                runtime_scale=semantic_gate_scale,
                return_aux=False,
            )

        cube, aux = result
        cube, spectral_aux = self.band_text_prompt(
            cube,
            spectral_tokens,
            token_mask=spectral_token_mask,
            text_confidence=text_confidence,
            runtime_scale=semantic_gate_scale,
            return_aux=True,
        )
        aux.update(spectral_aux)
        return cube, aux


class SpectralDictionaryPrompt(nn.Module):
    """Fuse RGB dictionary retrieval with the current CASSI unfolding state."""

    def __init__(
        self,
        bands: int = 28,
        dictionary_size: int = 64,
        max_gain: float = 0.06,
        max_bias: float = 0.008,
        runtime_denom: float = 0.25,
        dictionary_path: str | Path | None = None,
    ):
        super().__init__()
        self.bands = int(bands)
        self.dictionary_size = int(dictionary_size)
        self.max_gain = float(max_gain)
        self.max_bias = float(max_bias)
        self.runtime_denom = max(float(runtime_denom), 1e-6)

        dictionary, temperature = self._load_dictionary(
            dictionary_path, self.bands, self.dictionary_size
        )
        self.register_buffer(
            "spectral_dictionary_28", torch.from_numpy(dictionary), persistent=True
        )
        self.register_buffer(
            "retrieval_temperature",
            torch.tensor(float(temperature), dtype=torch.float32),
            persistent=True,
        )
        self.modulator = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.modulator[-1].weight)
        nn.init.zeros_(self.modulator[-1].bias)
        self.log_strength = nn.Parameter(torch.tensor(-1.50))
        self.log_cassi_mix = nn.Parameter(torch.tensor(-1.75))
        self.log_dictionary_blend = nn.Parameter(torch.tensor(-1.3862944))

    @staticmethod
    def _load_dictionary(
        path: str | Path | None, bands: int, dictionary_size: int
    ) -> tuple[np.ndarray, float]:
        path = path or os.environ.get("NEWTEXT_V9_DICTIONARY")
        if not path:
            raise ValueError(
                "Supply a training spectral dictionary via dictionary_path."
            )
        with np.load(path, allow_pickle=False) as artifact:
            dictionary = np.asarray(
                artifact["spectral_dictionary_28"], dtype=np.float32
            )
            temperature = float(
                np.asarray(artifact.get("retrieval_temperature", 0.002)).reshape(())
            )
        if dictionary.shape != (dictionary_size, bands):
            raise ValueError(
                f"Expected a spectral dictionary with shape {(dictionary_size, bands)}."
            )
        if not np.isfinite(dictionary).all() or not np.isfinite(temperature):
            raise ValueError(
                "The spectral dictionary and retrieval temperature must be finite."
            )
        return dictionary, max(temperature, 1e-6)

    @staticmethod
    def _normalize_curve(curve: torch.Tensor) -> torch.Tensor:
        curve = curve.clamp_min(0.0)
        return curve / curve.amax(dim=1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def _normalize_weights(weights: torch.Tensor) -> torch.Tensor:
        weights = weights.clamp_min(0.0)
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

    def forward(
        self,
        cube: torch.Tensor,
        descriptor: Optional[torch.Tensor],
        valid: Optional[torch.Tensor],
        runtime_scale: float | torch.Tensor = 1.0,
        return_aux: bool = False,
    ):
        if descriptor is None or valid is None:
            return (cube, {}) if return_aux else cube

        batch, bands, _, _ = cube.shape
        if bands != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {bands}")
        expected = self.dictionary_size + self.bands + 1
        if descriptor.ndim != 2 or descriptor.shape != (batch, expected):
            raise ValueError(
                f"Expected descriptor {(batch, expected)}, got {tuple(descriptor.shape)}"
            )

        descriptor = descriptor.to(device=cube.device, dtype=cube.dtype)
        valid = (
            valid.to(device=cube.device, dtype=cube.dtype)
            .reshape(batch, 1)
            .clamp(0.0, 1.0)
        )
        rgb_weights = self._normalize_weights(descriptor[:, : self.dictionary_size])
        rgb_curve = self._normalize_curve(
            descriptor[:, self.dictionary_size : self.dictionary_size + self.bands]
        )
        confidence = descriptor[:, -1:].clamp(0.0, 1.0) * valid

        dictionary = self._normalize_curve(
            self.spectral_dictionary_28.to(device=cube.device, dtype=cube.dtype)
        )
        current_curve = self._normalize_curve(cube.mean(dim=(2, 3)))
        distance = (
            (current_curve[:, None, :] - dictionary[None, :, :]).square().mean(dim=2)
        )
        temperature = self.retrieval_temperature.to(
            device=cube.device, dtype=cube.dtype
        ).clamp_min(1e-6)
        cassi_weights = torch.softmax(-distance / temperature, dim=1)

        rgb_centered = rgb_curve - rgb_curve.mean(dim=1, keepdim=True)
        current_centered = current_curve - current_curve.mean(dim=1, keepdim=True)
        agreement = (
            F.cosine_similarity(rgb_centered, current_centered, dim=1).add(1.0).mul(0.5)
        )
        agreement = agreement.clamp(0.0, 1.0).view(batch, 1)
        base_cassi_mix = (
            torch.sigmoid(self.log_cassi_mix).to(dtype=cube.dtype).clamp(0.0, 0.35)
        )
        cassi_mix = (
            base_cassi_mix * (0.5 + 0.5 * agreement) * (1.0 + 0.25 * (1.0 - confidence))
        )
        cassi_mix = cassi_mix.clamp(0.0, 0.35)
        fused_weights = self._normalize_weights(
            (1.0 - cassi_mix) * rgb_weights + cassi_mix * cassi_weights
        )
        dictionary_curve = self._normalize_curve(fused_weights @ dictionary)
        dictionary_blend = (
            torch.sigmoid(self.log_dictionary_blend)
            .to(dtype=cube.dtype)
            .clamp(0.05, 0.40)
        )
        target_curve = self._normalize_curve(
            (1.0 - dictionary_blend) * rgb_curve + dictionary_blend * dictionary_curve
        )

        residual = target_curve - current_curve
        features = torch.stack(
            [current_curve, target_curve, residual, residual.abs()],
            dim=-1,
        )
        modulation = self.modulator(features)
        gain = torch.tanh(modulation[..., 0])
        bias = torch.tanh(modulation[..., 1])

        runtime = torch.as_tensor(runtime_scale, device=cube.device, dtype=cube.dtype)
        runtime = (runtime / self.runtime_denom).clamp(0.0, 1.5)
        if runtime.ndim > 0:
            runtime = runtime.reshape(-1).mean()
        strength = (
            torch.sigmoid(self.log_strength).to(dtype=cube.dtype) * runtime * confidence
        )
        output = cube * (
            1.0 + self.max_gain * strength[:, :, None, None] * gain[:, :, None, None]
        )
        output = (
            output + self.max_bias * strength[:, :, None, None] * bias[:, :, None, None]
        )
        output = output.clamp(0.0, 1.0)

        if not return_aux:
            return output
        entropy = -(
            fused_weights.float().clamp_min(1e-8)
            * fused_weights.float().clamp_min(1e-8).log()
        )
        entropy = entropy.sum(dim=1).mean() / max(
            math.log(float(self.dictionary_size)), 1e-8
        )
        consistency = F.smooth_l1_loss(current_curve.float(), target_curve.float())
        aux = {
            "spectral_prompt_strength": strength.mean(),
            "spectral_ot_entropy": entropy,
            "spectral_ot_alignment": agreement.mean(),
            "spectral_prompt_modulation_rms": modulation.float().square().mean().sqrt(),
            "spectral_prompt_confidence": confidence.mean(),
            "dictionary_curve_consistency": consistency,
            "dictionary_cassi_mix": cassi_mix.mean(),
            "dictionary_projection_mix": dictionary_blend,
        }
        return output, aux


class DictionaryConditionedDenoiser(SpectralTransportDenoiser):
    """Condition a proximal denoiser with spectral transport and a training dictionary."""

    def __init__(
        self,
        *args,
        dictionary_size: int = 64,
        dictionary_path: str | Path | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.enable_band_prompt = (
            os.environ.get("NEWTEXT_V9_KEEP_V8_BAND_PROMPT", "1") != "0"
        )
        runtime_denom = float(os.environ.get("NEWTEXT_V9_RUNTIME_DENOM", "0.25"))
        self.dictionary_prompt = SpectralDictionaryPrompt(
            bands=self.bands,
            dictionary_size=dictionary_size,
            dictionary_path=dictionary_path,
            runtime_denom=runtime_denom,
        )
        self._runtime_descriptor: Optional[torch.Tensor] = None
        self._runtime_valid: Optional[torch.Tensor] = None

    def set_runtime_descriptor(
        self,
        descriptor: Optional[torch.Tensor],
        valid: Optional[torch.Tensor],
    ) -> None:
        self._runtime_descriptor = descriptor
        self._runtime_valid = valid

    def forward(
        self,
        v: torch.Tensor,
        rgb: torch.Tensor,
        prior: torch.Tensor,
        spa_txt: torch.Tensor,
        spe_txt: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        text_token_mask: Optional[torch.Tensor] = None,
        spectral_tokens: Optional[torch.Tensor] = None,
        spectral_token_mask: Optional[torch.Tensor] = None,
        text_confidence: Optional[torch.Tensor] = None,
        semantic_gate_scale: float | torch.Tensor = 1.0,
        return_aux: bool = False,
    ):
        result = super().forward(
            v,
            rgb,
            prior,
            spa_txt,
            spe_txt,
            text_tokens=text_tokens,
            text_token_mask=text_token_mask,
            spectral_tokens=spectral_tokens,
            spectral_token_mask=spectral_token_mask,
            text_confidence=text_confidence,
            semantic_gate_scale=semantic_gate_scale,
            return_aux=return_aux,
        )
        if not return_aux:
            return self.dictionary_prompt(
                result,
                self._runtime_descriptor,
                self._runtime_valid,
                runtime_scale=semantic_gate_scale,
                return_aux=False,
            )

        cube, aux = result
        cube, dictionary_aux = self.dictionary_prompt(
            cube,
            self._runtime_descriptor,
            self._runtime_valid,
            runtime_scale=semantic_gate_scale,
            return_aux=True,
        )
        aux.update(dictionary_aux)
        return cube, aux
