"""KAIST simulation objectives for the teacher and text-free student."""

import math

import torch
import torch.nn.functional as F

from ._ssim import create_window, ssim
from .physics import cassi_forward_op
from .refinement import NONRGB, rgb_forward

RGB_BANDS = (22, 14, 5)


GROUPS = tuple(
    tuple(i for i in range(g * 4, g * 4 + 4) if i not in RGB_BANDS) for g in range(7)
)


def observation_regions(rgb):
    """Four spatial quadrants times four observed brightness strata."""
    b, _, h, w = rgb.shape
    light = rgb.detach().mean(1, keepdim=True)
    strata = torch.cat(
        (
            light < 0.01,
            (light >= 0.01) & (light < 0.05),
            (light >= 0.05) & (light < 0.2),
            light >= 0.2,
        ),
        1,
    )
    rows = torch.arange(h, device=rgb.device)[:, None] < h // 2
    cols = torch.arange(w, device=rgb.device)[None, :] < w // 2
    quadrants = torch.stack((rows & cols, rows & ~cols, ~rows & cols, ~rows & ~cols))
    masks = (quadrants[None, :, None] & strata[:, None]).reshape(b, 16, h, w)
    mass = masks.sum((-2, -1))
    weights = masks.to(rgb.dtype) / mass.clamp_min(1)[..., None, None]
    # Ignore tiny, unstable regions; validity depends only on the RGB observation.
    valid = mass >= max(4, h * w // 1024)
    return weights, valid


CYCLE_LENGTH = 12


def bands_for_phase(phase):
    if type(phase) is not int or not 0 <= phase < CYCLE_LENGTH:
        raise ValueError("Integer phase in[0,11] required")
    return tuple(group[phase % len(group)] for group in GROUPS)


LOG_EDGES = (-math.log(1.20), -math.log(1.05), math.log(1.05), math.log(1.20))


FLOOR = 0.005


def _validate(images, reference, rgb):
    if images.ndim != 4 or images.shape != reference.shape or images.shape[1] != 28:
        raise ValueError("Require matching BCHW, 28-band images and fixed reference")
    if rgb.shape != (images.shape[0], 3, *images.shape[-2:]):
        raise ValueError("RGB shape does not match")
    if min(images.shape[-2:]) < 4:
        raise ValueError("Insufficient region size")
    if any(
        t.device != images.device or not t.is_floating_point()
        for t in (images, reference, rgb)
    ):
        raise ValueError("Floating tensors on the same device are required")


def residual_log_ratios(images, reference, rgb, phase):
    _validate(images, reference, rgb)
    bands = bands_for_phase(phase)
    weights, valid = observation_regions(rgb.detach())
    current = torch.einsum("brhw,bghw->brg", weights, images[:, bands]).clamp_min(0)
    with torch.no_grad():
        fixed = torch.einsum(
            "brhw,bghw->brg", weights, reference.detach()[:, bands]
        ).clamp_min(0)
    return ((current + FLOOR) / (fixed + FLOOR)).log(), valid


@torch.no_grad()
def encode_training_categories(training_cube, fixed_reference, observed_rgb, phase):
    for tensor in (training_cube, fixed_reference, observed_rgb):
        if not torch.isfinite(tensor).all() or (tensor < 0).any() or (tensor > 1).any():
            raise ValueError("Original finite training inputs in[0,1] required")
    ratios, valid = residual_log_ratios(
        training_cube.detach(), fixed_reference.detach(), observed_rgb.detach(), phase
    )
    categories = torch.bucketize(ratios, ratios.new_tensor(LOG_EDGES)).to(torch.int64)
    return categories.masked_fill(~valid[..., None], -1)


def interval_violations(ratios, valid, categories):
    if (
        categories.dtype != torch.int64
        or categories.requires_grad
        or categories.shape != ratios.shape
        or categories.device != ratios.device
        or ((categories < -1) | (categories > 4)).any()
    ):
        raise ValueError("Matching detached integer brightness categories required")
    bounds = ratios.new_tensor((-float("inf"),) + LOG_EDGES + (float("inf"),))
    index = categories.clamp_min(0)
    violation = F.relu(bounds[index] - ratios) + F.relu(ratios - bounds[index + 1])
    return violation, valid[..., None] & (categories >= 0)


def ordinal_loss(prediction, fixed_reference, observed_rgb, categories, phase):
    ratios, valid = residual_log_ratios(
        prediction, fixed_reference, observed_rgb, phase
    )
    violation, active = interval_violations(ratios, valid, categories)
    count = active.sum().clamp_min(1)
    return (violation.square() * active).sum() / count, (
        (violation.detach() > 0) & active
    ).sum() / count


def gradient_loss(pred, target):
    values = []
    for scale in (1, 2, 4):
        p = pred if scale == 1 else F.avg_pool2d(pred, scale)
        t = target if scale == 1 else F.avg_pool2d(target, scale)
        values.extend(F.l1_loss(p.diff(dim=d), t.diff(dim=d)) for d in (2, 3))
    return torch.stack(values).mean()


def gaussian_structure(pred, target):
    target = target.detach()
    channels = pred.shape[1]
    window = create_window(11, channels).to(pred)

    def avg(x):
        return F.conv2d(x, window, padding=5, groups=channels)

    mp, mt = avg(pred), avg(target)
    vp = (avg(pred.square()) - mp.square()).clamp_min(0)
    vt = (avg(target.square()) - mt.square()).clamp_min(0)
    cov = avg(pred * target) - mp * mt
    lum = (2 * mp * mt + 0.01**2) / (mp.square() + mt.square() + 0.01**2)
    cs = (2 * cov + 0.03**2) / (vp + vt + 0.03**2)
    return (1 - lum * cs).mean()


def physical_loss(pred, anchor, meas, mask, rgb):
    rms = meas.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(0.1)
    parts = dict(
        measurement=((cassi_forward_op(pred, mask) - meas) / rms).square().mean(),
        trust_ssim=gaussian_structure(pred[:, NONRGB], anchor[:, NONRGB]),
        trust_l1=F.smooth_l1_loss(pred, anchor, beta=0.02),
        trust_gradient=gradient_loss(pred[:, NONRGB], anchor[:, NONRGB]),
        rgb=F.l1_loss(rgb_forward(pred), rgb),
    )
    loss = (
        parts["measurement"]
        + 0.05 * parts["trust_ssim"]
        + 0.02 * parts["trust_l1"]
        + 0.005 * parts["trust_gradient"]
        + parts["rgb"]
    )
    return loss, parts


def local_self_similarity(x):
    """2D MIND-inspired normalized patch SSD; not the original 3D descriptor."""
    h, w = x.shape[-2:]
    padded = F.pad(x, (2, 2, 2, 2), mode="replicate")
    offsets = ((-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (-2, 2), (2, -2), (2, 2))
    distances = []
    for dy, dx in offsets:
        shifted = padded[..., 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
        distances.append(
            F.avg_pool2d((x - shifted).square(), 3, 1, 1, count_include_pad=False)
        )
    distance = torch.stack(distances, 2)
    scale = distance.mean(2, keepdim=True).clamp_min(1e-6)
    distance = distance - distance.min(2, keepdim=True).values
    return torch.exp(-distance / scale)


@torch.no_grad()
def observed_target(anchor, rgb):
    reference = local_self_similarity(anchor[:, NONRGB])
    guides = local_self_similarity(rgb)
    costs = torch.stack(
        [(reference - guides[:, j : j + 1]).square().mean(2) for j in range(3)], 2
    )
    weights = torch.softmax(-costs / 0.05, dim=2)
    target = sum(weights[:, :, j : j + 1] * guides[:, j : j + 1] for j in range(3))
    confidence = torch.exp(-costs.min(2).values / 0.1)
    return reference, target, confidence


def bandwise_structure(pred, anchor, rgb):
    _, target, confidence = observed_target(anchor.detach(), rgb.detach())
    distance = (local_self_similarity(pred[:, NONRGB]) - target).square().mean(2)
    return (distance * confidence).mean((-2, -1)) / 1.75


def compatible_gate(rgb_gradient, weak_gradient):
    if rgb_gradient.shape != weak_gradient.shape or rgb_gradient.ndim != 4:
        raise ValueError("Matching BCHW input gradients required")
    dot = (rgb_gradient * weak_gradient).sum((-2, -1))
    norm = (
        rgb_gradient.square().sum((-2, -1)).sqrt()
        * weak_gradient.square().sum((-2, -1)).sqrt()
    )
    gate = ((dot >= 0) | (norm == 0)).to(rgb_gradient.dtype).detach()
    cosine = torch.where(norm > 0, dot / norm.clamp_min(1e-30), torch.zeros_like(dot))
    return gate, cosine.detach()


TRUST_WEIGHTS = dict(trust_ssim=0.01, trust_l1=0.02, trust_gradient=0.005)


def rejection_gate(pred, anchor, rgb, fixed, categories, phase):
    with torch.enable_grad():
        probe = pred.detach().requires_grad_(True)
        structure = bandwise_structure(probe, anchor, rgb).mean()
        (rgb_gradient,) = torch.autograd.grad(structure, probe)
        weak, _ = ordinal_loss(probe, fixed.detach(), rgb.detach(), categories, phase)
        (weak_gradient,) = torch.autograd.grad(weak, probe)
    gate, cosine = compatible_gate(rgb_gradient[:, NONRGB], weak_gradient[:, NONRGB])
    if not torch.isfinite(cosine).all():
        raise FloatingPointError("Nonfinite energy compatibility")
    return gate, cosine


def energy_teacher_loss(
    pred,
    anchor,
    meas,
    mask,
    rgb,
    *,
    fixed_reference,
    categories,
    phase,
    teacher_prediction,
):
    bands_for_phase(phase)
    if fixed_reference is None or categories is None:
        raise ValueError("Retained detached energy categories required")
    if (
        teacher_prediction is None
        or teacher_prediction.shape != pred.shape
        or teacher_prediction.dtype != pred.dtype
        or teacher_prediction.device != pred.device
        or teacher_prediction.requires_grad
        or not torch.isfinite(teacher_prediction).all()
        or (teacher_prediction < 0).any()
        or (teacher_prediction > 1).any()
    ):
        raise ValueError("Detached original fixed728 teacher required")
    gate, cosine = rejection_gate(pred, anchor, rgb, fixed_reference, categories, phase)
    loss, parts = physical_loss(pred, anchor.detach(), meas, mask, rgb)
    loss = loss + (0.01 - 0.05) * parts["trust_ssim"]
    structure = (bandwise_structure(pred, anchor, rgb) * gate).mean()
    energy, active = ordinal_loss(pred, fixed_reference, rgb, categories, phase)
    zero = pred.new_zeros(())
    parts.update(
        structure_mind=structure,
        structure_observation=structure,
        transfer_acceptance=gate.mean(),
        transfer_cosine=cosine.mean(),
        transfer_rejected=(gate == 0).float().mean(),
        weak_residual_ordinal=energy,
        weak_ordinal_active=active.detach(),
        weak_structural_affinity=zero,
        weak_structural_active=zero,
        weak_contrast=zero,
        weak_contrast_active=zero,
    )
    # Preserve floating-point operation order of the validated candidate, not its removed computations.
    loss = loss + 0.2 * structure + energy + zero + 0.1 * zero
    _, renewed = physical_loss(pred, teacher_prediction.detach(), meas, mask, rgb)
    for name, weight in TRUST_WEIGHTS.items():
        loss = loss + weight * (renewed[name] - parts[name])
        parts["legacy_" + name] = parts[name].detach()
        parts[name] = renewed[name]
    return loss, parts


def distillation_loss(
    prediction, teacher_prediction, measurement, mask, rgb, *, measurement_weight=0.2
):
    """Use measurement and RGB consistency with a frozen teacher's output.

    Use measurement_weight=0.0 for the matched refinement-stage objective.
    """
    target = teacher_prediction.detach()
    terms = {
        "rgb": 0.2 * ((rgb_forward(prediction) - rgb).square().mean() + 1e-8).sqrt(),
        "output": 0.65 * (prediction - target).abs().mean(),
        "output_ssim": 1.5 * (1 - ssim(prediction, target)),
    }
    if measurement_weight:
        residual = cassi_forward_op(prediction, mask) - measurement
        terms["measurement"] = (
            measurement_weight * (residual.square().mean() + 1e-8).sqrt()
        )
    return sum(terms.values()), terms
