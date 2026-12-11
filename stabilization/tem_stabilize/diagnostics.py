"""Diagnostics for comparing stabilization methods, per the review's
recommendation: quantify residual registration error on a genuinely static
reference region, and treat that as the noise floor for downstream motion
analysis. If you don't give an ROI, pick one later by looking at the drift
plot / stabilized video for a patch of vacuum or unchanging support film."""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.registration import phase_cross_correlation


def static_roi_residual(
    frames: np.ndarray, roi: tuple[int, int, int, int], reference_index: int = 0
) -> np.ndarray:
    """Residual subpixel shift of a chosen ROI across an already-corrected video,
    relative to the same ROI in the reference frame. Small values mean the
    correction is doing its job in a region with no real motion to preserve.
    Returns an (N, 2) array of (row, col) residual shift per frame."""
    y0, x0, h, w = roi
    reference_patch = frames[reference_index, y0 : y0 + h, x0 : x0 + w]
    n = frames.shape[0]
    residual = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        patch = frames[i, y0 : y0 + h, x0 : x0 + w]
        shift, _err, _phase = phase_cross_correlation(
            reference_patch, patch, upsample_factor=20
        )
        residual[i] = shift
    return residual


def rms(shifts: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(shifts**2, axis=-1))))


def plot_drift(shifts_by_method: dict[str, np.ndarray], outpath: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for name, shifts in shifts_by_method.items():
        axes[0].plot(shifts[:, 1], label=name)
        axes[1].plot(shifts[:, 0], label=name)
    axes[0].set_ylabel("x shift (px)")
    axes[1].set_ylabel("y shift (px)")
    axes[1].set_xlabel("frame")
    axes[0].legend()
    axes[0].set_title("Measured drift per frame")
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_residual_comparison(residuals_by_method: dict[str, np.ndarray], outpath: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, residual in residuals_by_method.items():
        mag = np.sqrt(np.sum(residual**2, axis=-1))
        ax.plot(mag, label=f"{name} (RMS={rms(residual):.3f}px)")
    ax.set_xlabel("frame")
    ax.set_ylabel("static-ROI residual shift magnitude (px)")
    ax.set_title("Residual registration error on static reference region")
    ax.legend()
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def write_report(
    outpath: str,
    residuals_by_method: dict[str, np.ndarray],
    roi: tuple[int, int, int, int] | None,
) -> None:
    lines = ["TEM Stabilization — Diagnostic Report", ""]
    if roi is None:
        lines.append(
            "No static ROI was given, so residual error could not be measured. "
            "Re-run with --roi x,y,w,h pointing at a patch of the frame with no "
            "real motion (vacuum, unchanging support film) to get a noise floor."
        )
    else:
        lines.append(f"Static reference ROI (x, y, w, h): {roi}")
        lines.append("")
        lines.append(f"{'method':<20}{'RMS residual (px)':>20}{'max residual (px)':>22}")
        for name, residual in residuals_by_method.items():
            mag = np.sqrt(np.sum(residual**2, axis=-1))
            lines.append(f"{name:<20}{rms(residual):>20.4f}{mag.max():>22.4f}")
        lines.append("")
        lines.append(
            "Lower RMS/max residual = tighter correction on a region with no "
            "real motion. Treat the winning method's RMS residual as the noise "
            "floor below which any measured defect displacement is not trustworthy."
        )

    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    Path(outpath).write_text("\n".join(lines), encoding="utf-8")
