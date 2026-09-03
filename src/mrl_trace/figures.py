"""Registered scientific figure names shared by the notebooks and CLI."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "figures"

FIGURES = {
    "measured_relaxation": "measured_relaxation",
    "eligibility_kernel_physics": "eligibility_kernel_physics",
    "kernel_reliability": "kernel_reliability",
    "kernel_reliability_lower": "kernel_reliability",
    "window_external": "window_external",
    "role_swap_task": "role_swap_task",
    "credit_threshold_witness": "credit_threshold_witness",
    "learned_credit": "learned_credit",
    "three_factor_physics": "three_factor_physics",
    "multilayer_agent": "multilayer_agent",
    "multilayer_homeostasis": "multilayer_homeostasis",
    "fig_eligibility_origin": "eligibility_origin",
    "fig_task": "role_swap_task",
    "fig_protocol": "protocol",
    "fig_measured_records": "measured_relaxation",
    "fig_learning": "learned_credit",
    "fig_reliability": "kernel_reliability",
    "fig_s1_window_external": "window_external",
}


def save(fig, stem: str, *, raster: bool = True) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pad = getattr(fig, "_release_pad_inches", None)
    fig.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=pad)
    if raster:
        fig.savefig(
            FIGURE_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=pad)
