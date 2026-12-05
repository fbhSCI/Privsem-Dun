"""Observation-preserving refinement used by the simulation teacher and student."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .physics import _expand_mask, cassi_adjoint_op, cassi_forward_op

RGB_INDICES = RGB = (22, 14, 5)
NONRGB = tuple(i for i in range(28) if i not in RGB)
SHIFT = 2


def rgb_forward(x):
    return x[:, RGB_INDICES]


def rgb_adjoint(residual):
    output = residual.new_zeros(residual.shape[0], 28, *residual.shape[-2:])
    return output.index_copy(
        1, torch.tensor(RGB_INDICES, device=residual.device), residual
    )


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.2 * self.net(x)


class SpectralStructureDecoder(nn.Module):
    """Predict smooth-spectral corrections, retaining the inherited full cube.

    A deterministic DCT basis avoids PCA sign/ordering discontinuities across
    scenes. Only the correction is low rank; the HSI is not rank truncated.
    Zero output weights and nonzero features give identity initialization
    without the earlier double-zero gradient deadlock.
    """

    def __init__(self, bands=28, rank=16, width=32, amplitude=0.2):
        super().__init__()
        if bands != 28 or not 1 <= rank <= bands - 3:
            raise ValueError(
                "This 28-band protocol supports 1..25 non-RGB basis vectors"
            )
        wavelength = torch.arange(bands).float().add(0.5)
        frequency = torch.arange(rank).float()
        basis = torch.cos(math.pi * wavelength[:, None] * frequency[None] / bands)
        basis *= math.sqrt(2 / bands)
        basis[:, 0] /= math.sqrt(2)
        basis[(22, 14, 5), :] = 0
        basis, _ = torch.linalg.qr(basis)
        basis[(22, 14, 5), :] = 0
        signs = basis.gather(0, basis.abs().argmax(0, keepdim=True)).sign()
        basis = basis * signs
        self.register_buffer("basis", basis)
        self.amplitude = amplitude
        self.stem = nn.Conv2d(rank * 3 + 6, width, 3, padding=1)
        self.fine = ResidualBlock(width)
        self.down = nn.Sequential(
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.GELU()
        )
        self.coarse = nn.Sequential(
            ResidualBlock(width * 2), ResidualBlock(width * 2), ResidualBlock(width * 2)
        )
        self.up = nn.Conv2d(width * 2, width, 1)
        self.fuse = ResidualBlock(width)
        self.output = nn.Conv2d(width, rank, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode(self, cube):
        return torch.einsum("ck,bchw->bkhw", self.basis.to(cube), cube)

    def decode(self, coefficients):
        return torch.einsum("ck,bkhw->bchw", self.basis.to(coefficients), coefficients)

    def forward(self, raw, meas, mask, rgb):
        coeff = self.encode(raw)
        local = F.avg_pool2d(coeff, 5, 1, 2, count_include_pad=False)
        residual = meas - cassi_forward_op(raw, mask)
        gradient = cassi_adjoint_op(residual, mask, raw.shape[-1], raw.shape[1])
        gradient = gradient / raw.shape[1]
        rgb_error = rgb - rgb_forward(raw)
        gradient = gradient + rgb_adjoint(rgb_error)
        features = torch.cat(
            (coeff, coeff - local, self.encode(gradient), rgb, rgb_error), 1
        )
        fine = self.fine(F.gelu(self.stem(features)))
        coarse = self.coarse(self.down(fine))
        merged = fine + F.interpolate(
            self.up(coarse), size=fine.shape[-2:], mode="bilinear", align_corners=False
        )
        correction = self.amplitude * torch.tanh(self.output(self.fuse(merged)))
        return (raw + self.decode(correction)).clamp(0, 1)


class CompleteSpectralDecoder(SpectralStructureDecoder):
    def __init__(self, rank=16, width=32):
        super().__init__(rank=rank, width=width)
        if rank != 16:
            raise ValueError("This decoder requires a rank-16 primary spectral basis.")
        complete = SpectralStructureDecoder(rank=25, width=width).basis
        self.register_buffer("complement_basis", complete[:, rank:].clone())
        self.complement_input = nn.Conv2d(3 * (25 - rank), width, 1)
        nn.init.zeros_(self.complement_input.weight)
        nn.init.zeros_(self.complement_input.bias)
        self.complement_output = nn.Conv2d(width, 25 - rank, 3, padding=1)
        nn.init.zeros_(self.complement_output.weight)
        nn.init.zeros_(self.complement_output.bias)

    def forward(self, raw, meas, mask, rgb):
        # Original feature path and summation shapes remain unchanged for parity.
        coeff = self.encode(raw)
        local = F.avg_pool2d(coeff, 5, 1, 2, count_include_pad=False)
        residual = meas - cassi_forward_op(raw, mask)
        gradient = (
            cassi_adjoint_op(residual, mask, raw.shape[-1], raw.shape[1]) / raw.shape[1]
        )
        rgb_error = rgb - rgb_forward(raw)
        gradient = gradient + rgb_adjoint(rgb_error)
        features = torch.cat(
            (coeff, coeff - local, self.encode(gradient), rgb, rgb_error), 1
        )
        extra = torch.einsum("ck,bchw->bkhw", self.complement_basis.to(raw), raw)
        extra_local = F.avg_pool2d(extra, 5, 1, 2, count_include_pad=False)
        extra_gradient = torch.einsum(
            "ck,bchw->bkhw", self.complement_basis.to(gradient), gradient
        )
        extra_features = torch.cat((extra, extra - extra_local, extra_gradient), 1)
        fine = self.fine(
            F.gelu(self.stem(features) + self.complement_input(extra_features))
        )
        coarse = self.coarse(self.down(fine))
        merged = fine + F.interpolate(
            self.up(coarse), size=fine.shape[-2:], mode="bilinear", align_corners=False
        )
        fused = self.fuse(merged)
        correction = self.amplitude * torch.tanh(self.output(fused))
        original = (raw + self.decode(correction)).clamp(0, 1)
        complement = 0.05 * torch.tanh(self.complement_output(fused))
        detail = torch.einsum(
            "ck,bkhw->bchw", self.complement_basis.to(complement), complement
        )
        return (original + detail).clamp(0, 1)


def detail_average(x, size):
    return F.avg_pool2d(x, size, 1, size // 2, count_include_pad=False)


class SensingDetail(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(11, width, 3, padding=1), nn.GroupNorm(3, width), nn.SiLU()
        )
        self.mix = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.SiLU(),
            nn.Conv2d(width, width, 1),
            nn.SiLU(),
        )
        self.output = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def predict_delta(self, inputs):
        features = self.features(inputs)
        features = features + 0.2 * self.mix(features)
        return 0.05 * self.output(features).tanh()

    def forward(self, cube, meas, mask, rgb):
        b, c, h, w = cube.shape
        if c != 28 or rgb.shape != (b, 3, h, w) or mask.requires_grad:
            raise ValueError("Original28-band cube, RGB and fixed calibration required")
        indices = torch.tensor(NONRGB, device=cube.device)
        planes = cube[:, NONRGB]
        left, right = (
            cube[:, (indices - 1).clamp_min(0)],
            cube[:, (indices + 1).clamp_max(27)],
        )
        residual = meas - cassi_forward_op(cube, mask)
        normalizer = meas.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(0.1)
        gradient = cassi_adjoint_op(residual, mask, w, c) / (28 * normalizer)
        aperture = _expand_mask(mask.detach(), b, c, h, w, cube.dtype, cube.device)
        rgb_detail = (rgb - detail_average(rgb, 5))[:, None].expand(
            b, len(NONRGB), 3, h, w
        )
        position = (indices.to(cube) / 27 * 2 - 1)[None, :, None, None].expand_as(
            planes
        )
        inputs = torch.stack(
            (
                planes,
                planes - detail_average(planes, 3),
                planes - detail_average(planes, 9),
                planes - left,
                planes - right,
                gradient[:, NONRGB],
                position,
                aperture[:, NONRGB],
            ),
            2,
        )
        inputs = torch.cat((inputs, rgb_detail), 2).reshape(b * len(NONRGB), 11, h, w)
        # Non-reentrant checkpointing preserves parameter gradients even when
        # a diagnostic input is detached. Evaluation uses the identical CNN.
        delta = (
            checkpoint(self.predict_delta, inputs, use_reentrant=False)
            if torch.is_grad_enabled()
            else self.predict_delta(inputs)
        )
        delta = delta.reshape(b, len(NONRGB), h, w)
        return cube.index_copy(1, indices, (planes + delta).clamp(0, 1))


class SensingDetailDecoder(CompleteSpectralDecoder):
    def __init__(self, source):
        if type(source) is not CompleteSpectralDecoder:
            raise TypeError("Require the inherited wide complete spectral decoder")
        nn.Module.__init__(self)
        self.amplitude = source.amplitude
        for name, module in source.named_children():
            self.add_module(name, module)
        for name, buffer in source.named_buffers(recurse=False):
            self.register_buffer(name, buffer)
        for name, param in source.named_parameters(recurse=False):
            self.register_parameter(name, param)
        # New features are nonzero; only the direct output head is zero.
        # Isolate initialization RNG so paired training keeps the same sampler.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261015)
            self.sensing_detail = SensingDetail()

    def forward(self, raw, meas, mask, rgb):
        cube = super().forward(raw, meas, mask, rgb)
        return self.sensing_detail(cube, meas, mask, rgb)


class SensingDetailWithoutMix(SensingDetail):
    def __init__(self, source):
        nn.Module.__init__(self)
        self.features = source.features
        self.output = source.output

    def predict_delta(self, inputs):
        return 0.05 * self.output(self.features(inputs)).tanh()


def box(x, radius):
    return F.avg_pool2d(x, 2 * radius + 1, 1, radius, count_include_pad=False)


def guide_edges(rgb):
    gx = F.pad(rgb.diff(dim=-1).abs().mean(1, keepdim=True), (0, 1, 0, 0))
    gy = F.pad(rgb.diff(dim=-2).abs().mean(1, keepdim=True), (0, 0, 0, 1))
    return (gx + gy).detach()


class SharedSpatialPrior(nn.Module):
    """Same learned operator for every wavelength; no band-specific GT head."""

    def __init__(self, width=8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(5, width, 3, padding=1),
            nn.GELU(),
            ResidualBlock(width),
            ResidualBlock(width),
        )
        self.output = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def repair(self, planes, guide):
        features = torch.cat(
            (
                planes,
                torch.log1p(50 * planes) / 3.9318256327,
                planes - box(planes, 2),
                planes - box(planes, 8),
                guide,
            ),
            1,
        )
        delta = 0.04 * torch.tanh(self.output(self.features(features)))
        return (planes + delta).clamp(0, 1)

    def forward(self, anchor, rgb):
        b, _, h, w = anchor.shape
        planes = anchor[:, NONRGB].reshape(b * len(NONRGB), 1, h, w)
        guide = (
            guide_edges(rgb)[:, None].expand(b, len(NONRGB), 1, h, w).reshape_as(planes)
        )
        repaired = self.repair(planes, guide).reshape(b, len(NONRGB), h, w)
        return anchor.index_copy(
            1, torch.tensor(NONRGB, device=anchor.device), repaired
        )

    def observed_auxiliary(self, rgb):
        """Denoising targets are observed RGB planes only.

        The selected target channel is excluded from its guidance image, so
        the auxiliary task cannot copy the clean target through that input.
        Only fixed synthetic corruption is added; no HSI error map is used.
        """
        b, _, h, w = rgb.shape
        channels = torch.randint(3, (b,), device=rgb.device)
        rows = torch.arange(b, device=rgb.device)
        target = rgb.detach()[rows, channels][:, None]
        other = torch.stack(
            [
                rgb.detach()[i, [j for j in range(3) if j != int(channels[i])]]
                for i in range(b)
            ]
        )
        offset = (
            F.interpolate(
                torch.randn(b, 1, 4, 4, device=rgb.device),
                (h, w),
                mode="bilinear",
                align_corners=False,
            )
            * 0.006
        )
        gain = 1 + 0.10 * F.interpolate(
            torch.randn(b, 1, 4, 4, device=rgb.device),
            (h, w),
            mode="bilinear",
            align_corners=False,
        )
        sigma = 0.001 + 0.005 * torch.rand(b, 1, 1, 1, device=rgb.device)
        corrupted = (target * gain + offset + sigma * torch.randn_like(target)).clamp(
            0, 1
        )
        prediction = self.repair(corrupted, guide_edges(other))
        return prediction, target, corrupted.detach()


def bounded_observation_residual(reference, logits, mask):
    """Apply a bounded non-RGB residual in the null space of the CASSI operator."""
    if (
        reference.shape != logits.shape
        or reference.ndim != 4
        or reference.shape[1] != 28
    ):
        raise ValueError("Equal B28HW reference and logits required")
    if (
        not reference.is_floating_point()
        or reference.dtype != logits.dtype
        or reference.device != logits.device
    ):
        raise ValueError("Equal floating dtypes and devices required")
    if (
        not torch.isfinite(reference).all()
        or not torch.isfinite(logits).all()
        or not torch.isfinite(mask).all()
    ):
        raise FloatingPointError("Nonfinite null-space candidate input")
    if bool((reference < 0).any() or (reference > 1).any()):
        raise ValueError("Reference must already be in[0,1]; no implicit clipping")
    base = reference.detach()
    b, c, h, w = base.shape
    aperture = _expand_mask(mask.detach(), b, c, h, w, base.dtype, base.device).clone()
    aperture[:, RGB] = 0
    scale = aperture.abs().amax((1, 2, 3), keepdim=True).clamp_min(1)
    radius = torch.minimum(base, 1 - base).clone()
    radius[:, RGB] = 0
    diagonal_weight = radius / (2 * scale)
    values = logits.tanh()
    proposal = aperture * diagonal_weight * values
    denominator = cassi_forward_op(aperture * diagonal_weight, aperture)
    numerator = cassi_forward_op(proposal, aperture)
    mean = torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(torch.finfo(base.dtype).tiny),
        0.0,
    )
    # Each detector bin's mean is a convex combination of bounded logits.
    correction = proposal - diagonal_weight * cassi_adjoint_op(mean, aperture, w, c)
    correction = correction + diagonal_weight * values * (aperture == 0)
    return base + correction


class ObservationGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.amplitude = nn.Parameter(torch.zeros(()))
        self.head = nn.Sequential(
            nn.Conv2d(4, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 1, 1)
        )

    @torch.no_grad()
    def project_amplitude_(self):
        if not torch.isfinite(self.amplitude):
            raise FloatingPointError("Nonfinite observation gain amplitude")
        self.amplitude.clamp_(0.0, 1.0)

    def gain(self, prediction, measurement, mask):
        if not torch.isfinite(self.amplitude) or not 0 <= self.amplitude <= 1:
            raise ValueError("Optimizer must project the scalar amplitude to [0,1]")
        normalizer = (
            measurement.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(0.1)
        )
        residual = (cassi_forward_op(prediction, mask) - measurement) / normalizer
        features = torch.cat(
            (
                residual,
                residual.abs(),
                measurement / normalizer,
                F.avg_pool2d(residual, 7, 1, 3),
            ),
            dim=1,
        ).clamp(-4, 4)
        # At amplitude0 the existing output is exact and its amplitude gradient
        # is alive. The head receives gradients once the scalar opens.
        return self.amplitude * self.head(features).sigmoid()


def shifted_sum(coded):
    b, c, h, w = coded.shape
    columns = coded.permute(0, 2, 3, 1).reshape(b, h * w, c)
    return F.fold(columns, (1, w + SHIFT * (c - 1)), (1, w), stride=(1, SHIFT)).reshape(
        b, 1, h, -1
    )


def unshift(detector, width, bands=28):
    # Tensor.unfold is a strided view, not a materialized im2col buffer.
    result = detector[:, 0].unfold(-1, width, SHIFT).permute(0, 2, 1, 3)
    if result.shape[1] != bands:
        raise ValueError("Detector width does not match the dispersion convention")
    return result


def detector_maximum(aperture):
    b, c, h, w = aperture.shape
    extent = SHIFT * (c - 1)
    indices = torch.arange(w + extent, device=aperture.device)[None, :]
    indices = (
        indices + extent - SHIFT * torch.arange(c, device=aperture.device)[:, None]
    )
    shifted = F.pad(aperture.abs(), (extent, extent)).gather(
        3, indices[None, :, None].expand(b, c, h, -1)
    )
    return shifted.amax(1, keepdim=True)


def prepare(prediction, measurement, mask):
    if (
        prediction.ndim != 4
        or prediction.shape[1] != 28
        or prediction.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Require float32/64 B28HW prediction")
    b, c, h, w = prediction.shape
    if tuple(measurement.shape) != (b, 1, h, w + SHIFT * (c - 1)):
        raise ValueError("Measurement shape mismatch")
    if measurement.dtype != prediction.dtype or measurement.device != prediction.device:
        raise ValueError("Measurement dtype/device mismatch")
    # Mask is calibration, not a trainable variable, as in all V18 trainers.
    if mask.requires_grad:
        raise ValueError("Calibration mask cannot be a learned variable here")
    if not torch.isfinite(mask).all():
        raise FloatingPointError("Nonfinite mask; do not sanitize calibration")
    valid = torch.stack(
        (
            torch.isfinite(prediction).all(),
            torch.isfinite(measurement).all(),
            (prediction >= 0).all(),
            (prediction <= 1).all(),
        )
    )
    if not valid.all():
        raise ValueError("Require finite observations and a prediction in [0,1]")
    aperture = _expand_mask(
        mask.detach(), b, c, h, w, prediction.dtype, prediction.device
    )
    residual = shifted_sum(prediction * aperture) - measurement
    free = aperture.clone()
    free[:, RGB] = 0
    return residual, free


def step_from_residual(prediction, residual, free, gain):
    if not torch.is_tensor(gain):
        gain = prediction.new_tensor(gain)
    if gain.dtype != prediction.dtype or gain.device != prediction.device:
        raise ValueError("Gain dtype/device mismatch")
    if gain.numel() != 1 and gain.shape != residual.shape:
        raise ValueError("Gain must be scalar or detector-grid shaped")
    if not (torch.isfinite(gain).all() & (gain >= 0).all() & (gain <= 1).all()):
        raise ValueError("Gain must be finite and in [0,1]")
    width = prediction.shape[-1]
    adjoint = unshift(residual, width) * free
    mobility = torch.where(adjoint > 0, prediction, 1 - prediction)
    diagonal = shifted_sum(free.square() * mobility)
    denominator = torch.maximum(diagonal, residual.abs() * detector_maximum(free))
    reachable = denominator > 0
    safe = torch.where(reachable, denominator, 1.0)
    scaled = gain * torch.where(reachable, residual / safe, 0.0)
    output = prediction - mobility * unshift(scaled, width) * free
    if not torch.isfinite(output).all():
        raise FloatingPointError("Nonfinite observation descent output")
    return output, dict(residual=residual, effective_gain=gain * diagonal / safe)


def vectorized_observation_step(prediction, measurement, mask, gain):
    residual, free = prepare(prediction, measurement, mask)
    return step_from_residual(prediction, residual, free, gain)


class VectorizedObservationGain(ObservationGain):
    def __init__(self, source=None):
        if source is None:
            super().__init__()
        else:
            # Reuse the original initialized head without consuming more RNG.
            nn.Module.__init__(self)
            self.register_parameter("amplitude", source.amplitude)
            self.add_module("head", source.head)

    def forward(self, prediction, measurement, mask):
        if not (
            torch.isfinite(self.amplitude)
            & (self.amplitude >= 0)
            & (self.amplitude <= 1)
        ):
            raise ValueError("Optimizer must project the scalar amplitude to [0,1]")
        residual, free = prepare(prediction, measurement, mask)
        normalizer = (
            measurement.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(0.1)
        )
        normalized = residual / normalizer
        features = torch.cat(
            (
                normalized,
                normalized.abs(),
                measurement / normalizer,
                F.avg_pool2d(normalized, 7, 1, 3),
            ),
            dim=1,
        ).clamp(-4, 4)
        gain = self.amplitude * self.head(features).sigmoid()
        return step_from_residual(prediction, residual, free, gain)[0]


class ObservationRefinement(nn.Module):
    """Same computation as the teacher's text-free LeanTeacher.refine."""

    def forward(self, raw, meas, mask, rgb):
        with torch.no_grad():
            source = self.fixed_detail(self.fixed_decoder(raw, meas, mask, rgb), rgb)
        proposal = self.decoder(raw, meas, mask, rgb)
        radius = torch.minimum(source, 1 - source)
        logits = 2 * (proposal - source) / (radius + 0.001)
        prediction = bounded_observation_residual(source, logits, mask)
        return self.observation_descent(prediction, meas, mask)

    def train(self, mode=True):
        super().train(mode)
        self.fixed_decoder.eval()
        self.fixed_detail.eval()
        return self


class SensingRefinement(ObservationRefinement):
    """Same forward, including the frozen reference pathway."""

    def __init__(self):
        nn.Module.__init__(self)
        self.decoder = SensingDetailDecoder(CompleteSpectralDecoder(rank=16, width=64))
        self.decoder.sensing_detail = SensingDetailWithoutMix(
            self.decoder.sensing_detail
        )
        self.observation_descent = VectorizedObservationGain()
        self.fixed_decoder = CompleteSpectralDecoder(rank=16, width=64)
        self.fixed_detail = SharedSpatialPrior(width=8)
        self.eval().requires_grad_(False)


def load_refine(checkpoint, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {
        key.removeprefix("head."): value
        for key, value in saved["state"].items()
        if key.startswith("head.")
    }
    head = SensingRefinement()
    head.load_state_dict(state, strict=True)
    return head.to(device)
