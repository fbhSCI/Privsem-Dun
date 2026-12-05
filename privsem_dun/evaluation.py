"""Raw KAIST evaluation for the observation-only simulation student."""

import numpy as np
import torch

from ._ssim import ssim
from .physics import cassi_forward_op
from .refinement import NONRGB, RGB


@torch.inference_mode()
def evaluate_kaist(student, scenes, mask):
    """Evaluate caller-supplied (name, CHW or 1CHW cube) pairs without updating weights."""
    device = next(student.parameters()).device
    mask = mask.to(device=device, dtype=torch.float32)
    rows = []
    student.eval()
    for name, cube in scenes:
        cube = cube.to(device=device, dtype=torch.float32).clamp(0, 1)
        if cube.ndim == 3:
            cube = cube.unsqueeze(0)
        if cube.ndim != 4 or cube.shape[:2] != (1, 28):
            raise ValueError("Each KAIST scene must contain exactly one 28-band HSI.")
        rgb = cube[:, RGB]
        measurement = cassi_forward_op(cube, mask)
        prediction = student(measurement, mask, rgb)
        if prediction.shape != cube.shape or not torch.isfinite(prediction).all():
            raise ValueError("Expected a finite full-resolution 28-band prediction.")

        mse = (prediction - cube).square().mean((2, 3)).clamp_min(1e-12)
        rounded_mse = (prediction * 256).round() - (cube * 256).round()
        rounded_mse = rounded_mse.square().mean((2, 3)).clamp_min(1e-12)
        rows.append(
            {
                "name": name,
                "psnr_rounded": float(
                    (10 * (255**2 / rounded_mse).log10()).clamp_max(120).mean()
                ),
                "ssim": float(ssim(prediction, cube)),
                "nonrgb_ssim": float(ssim(prediction[:, NONRGB], cube[:, NONRGB])),
                "psnr_cube": float((-10 * mse.mean(1).log10()).mean()),
                "nonrgb_psnr": float((-10 * mse[:, NONRGB].log10()).mean()),
                "measurement_rmse": float(
                    (
                        (cassi_forward_op(prediction, mask) - measurement)
                        .square()
                        .mean()
                        + 1e-8
                    ).sqrt()
                ),
                "rgb_l1": float((prediction[:, RGB] - rgb).abs().mean()),
            }
        )

    if not rows:
        raise ValueError("Provide at least one KAIST scene.")
    summary = {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
        if key != "name"
    }
    summary["worst_scene_ssim"] = min(row["ssim"] for row in rows)
    summary["worst_scene_psnr"] = min(row["psnr_rounded"] for row in rows)
    return {"summary": summary, "scenes": rows, "selection": "KAIST-selected raw"}
