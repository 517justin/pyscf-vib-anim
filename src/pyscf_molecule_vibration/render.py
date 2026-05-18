"""Matplotlib rendering for vibration GIFs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


ATOM_COLORS = {
    "H": "#f3f4f6",
    "C": "#2f3437",
    "N": "#3b82f6",
    "O": "#ef4444",
    "F": "#22c55e",
    "S": "#eab308",
    "Cl": "#16a34a",
}

ATOM_SIZES = {
    "H": 260,
    "C": 640,
    "N": 620,
    "O": 620,
    "F": 600,
    "S": 760,
    "Cl": 760,
}

COVALENT_RADII = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "S": 1.05,
    "Cl": 1.02,
}


def bond_pairs(symbols, positions, scale: float = 1.25):
    """Infer simple covalent bonds from covalent radii."""

    pairs = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            cutoff = scale * (COVALENT_RADII.get(symbols[i], 0.75) + COVALENT_RADII.get(symbols[j], 0.75))
            if np.linalg.norm(positions[i] - positions[j]) <= cutoff:
                pairs.append((i, j))
    return pairs


def _project(points, view: str):
    if view == "xy":
        return points[:, 0], points[:, 1]
    if view == "xz":
        return points[:, 0], points[:, 2]
    if view == "yz":
        return points[:, 1], points[:, 2]
    raise ValueError("view must be one of: xy, xz, yz")


def render_vibration_gif(
    symbols,
    positions,
    mode,
    output_path,
    frequency_cm1: float | None = None,
    title: str | None = None,
    amplitude: float = 0.35,
    frames: int = 36,
    interval: int = 55,
    view: str = "xz",
):
    """Render one vibration mode as a GIF."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    symbols = list(symbols)
    base = np.asarray(positions, dtype=float)
    disp = np.asarray(mode, dtype=float)
    pairs = bond_pairs(symbols, base)

    all_points = np.vstack([base + amplitude * disp, base - amplitude * disp])
    x_all, y_all = _project(all_points, view)
    span = max(float(np.ptp(x_all)), float(np.ptp(y_all)), 2.2)
    center_x = float((np.max(x_all) + np.min(x_all)) / 2.0)
    center_y = float((np.max(y_all) + np.min(y_all)) / 2.0)
    pad = 0.45 * span
    xlim = (center_x - span / 2.0 - pad, center_x + span / 2.0 + pad)
    ylim = (center_y - span / 2.0 - pad, center_y + span / 2.0 + pad)

    fig, ax = plt.subplots(figsize=(5.2, 5.2), facecolor="#f8fafc")

    def update(frame):
        ax.clear()
        phase = np.sin(2.0 * np.pi * frame / frames)
        current = base + amplitude * phase * disp
        x, y = _project(current, view)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")

        label = title or "Molecule vibration"
        if frequency_cm1 is not None:
            label = f"{label} | {frequency_cm1:.1f} cm$^{{-1}}$"
        ax.set_title(label, fontsize=12, color="#111827", pad=10)

        for i, j in pairs:
            ax.plot([x[i], x[j]], [y[i], y[j]], color="#7c8794", lw=4.0, solid_capstyle="round", zorder=1)

        for index, symbol in enumerate(symbols):
            color = ATOM_COLORS.get(symbol, "#94a3b8")
            text_color = "#111827" if symbol == "H" else "white"
            ax.scatter(
                x[index],
                y[index],
                s=ATOM_SIZES.get(symbol, 560),
                color=color,
                edgecolors="#111827",
                linewidths=1.2,
                zorder=2,
            )
            ax.text(x[index], y[index], symbol, ha="center", va="center", fontsize=9, weight="bold", color=text_color, zorder=3)

    animation = FuncAnimation(fig, update, frames=frames, interval=interval)
    animation.save(output_path, writer="pillow", dpi=105)
    plt.close(fig)
    return output_path


def render_vibration_arrows_gif(
    symbols,
    positions,
    mode,
    output_path,
    frequency_cm1: float | None = None,
    title: str | None = None,
    amplitude: float = 0.35,
    frames: int = 36,
    interval: int = 55,
    view: str = "xz",
):
    """Render a vibration with displacement arrows drawn from equilibrium."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    symbols = list(symbols)
    base = np.asarray(positions, dtype=float)
    disp = np.asarray(mode, dtype=float)
    pairs = bond_pairs(symbols, base)

    all_points = np.vstack([base + amplitude * disp, base - amplitude * disp])
    x_all, y_all = _project(all_points, view)
    span = max(float(np.ptp(x_all)), float(np.ptp(y_all)), 2.2)
    center_x = float((np.max(x_all) + np.min(x_all)) / 2.0)
    center_y = float((np.max(y_all) + np.min(y_all)) / 2.0)
    pad = 0.45 * span
    xlim = (center_x - span / 2.0 - pad, center_x + span / 2.0 + pad)
    ylim = (center_y - span / 2.0 - pad, center_y + span / 2.0 + pad)

    base_x, base_y = _project(base, view)
    disp_x, disp_y = _project(disp, view)

    fig, ax = plt.subplots(figsize=(5.2, 5.2), facecolor="#f8fafc")

    def update(frame):
        ax.clear()
        phase = np.sin(2.0 * np.pi * frame / frames)
        current = base + amplitude * phase * disp
        x, y = _project(current, view)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")

        label = title or "Vibration arrows"
        if frequency_cm1 is not None:
            label = f"{label} | {frequency_cm1:.1f} cm$^{{-1}}$"
        ax.set_title(label, fontsize=12, color="#111827", pad=10)

        for i, j in pairs:
            ax.plot([base_x[i], base_x[j]], [base_y[i], base_y[j]], color="#cbd5e1", lw=4.0, solid_capstyle="round", zorder=1)
            ax.plot([x[i], x[j]], [y[i], y[j]], color="#64748b", lw=3.0, solid_capstyle="round", zorder=2)

        arrow_scale = amplitude * phase
        ax.quiver(
            base_x,
            base_y,
            disp_x * arrow_scale,
            disp_y * arrow_scale,
            angles="xy",
            scale_units="xy",
            scale=1,
            color="#2563eb",
            width=0.008,
            zorder=4,
        )

        for index, symbol in enumerate(symbols):
            color = ATOM_COLORS.get(symbol, "#94a3b8")
            text_color = "#111827" if symbol == "H" else "white"
            ax.scatter(x[index], y[index], s=ATOM_SIZES.get(symbol, 560), color=color, edgecolors="#111827", linewidths=1.2, zorder=3)
            ax.text(x[index], y[index], symbol, ha="center", va="center", fontsize=9, weight="bold", color=text_color, zorder=5)

    animation = FuncAnimation(fig, update, frames=frames, interval=interval)
    animation.save(output_path, writer="pillow", dpi=105)
    plt.close(fig)
    return output_path


def render_vibration_ghost_gif(
    symbols,
    positions,
    mode,
    output_path,
    frequency_cm1: float | None = None,
    title: str | None = None,
    amplitude: float = 0.35,
    frames: int = 36,
    interval: int = 55,
    view: str = "xz",
):
    """Render a vibration with the equilibrium structure as a translucent ghost."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    symbols = list(symbols)
    base = np.asarray(positions, dtype=float)
    disp = np.asarray(mode, dtype=float)
    pairs = bond_pairs(symbols, base)

    all_points = np.vstack([base + amplitude * disp, base - amplitude * disp])
    x_all, y_all = _project(all_points, view)
    span = max(float(np.ptp(x_all)), float(np.ptp(y_all)), 2.2)
    center_x = float((np.max(x_all) + np.min(x_all)) / 2.0)
    center_y = float((np.max(y_all) + np.min(y_all)) / 2.0)
    pad = 0.45 * span
    xlim = (center_x - span / 2.0 - pad, center_x + span / 2.0 + pad)
    ylim = (center_y - span / 2.0 - pad, center_y + span / 2.0 + pad)
    base_x, base_y = _project(base, view)

    fig, ax = plt.subplots(figsize=(5.2, 5.2), facecolor="#f8fafc")

    def update(frame):
        ax.clear()
        phase = np.sin(2.0 * np.pi * frame / frames)
        current = base + amplitude * phase * disp
        x, y = _project(current, view)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")

        label = title or "Ghost overlay"
        if frequency_cm1 is not None:
            label = f"{label} | {frequency_cm1:.1f} cm$^{{-1}}$"
        ax.set_title(label, fontsize=12, color="#111827", pad=10)

        for i, j in pairs:
            ax.plot([base_x[i], base_x[j]], [base_y[i], base_y[j]], color="#94a3b8", lw=5.0, alpha=0.28, solid_capstyle="round", zorder=1)
            ax.plot([x[i], x[j]], [y[i], y[j]], color="#475569", lw=4.0, solid_capstyle="round", zorder=2)

        for index, symbol in enumerate(symbols):
            color = ATOM_COLORS.get(symbol, "#94a3b8")
            text_color = "#111827" if symbol == "H" else "white"
            ax.scatter(base_x[index], base_y[index], s=ATOM_SIZES.get(symbol, 560), color=color, edgecolors="#64748b", linewidths=1.0, alpha=0.25, zorder=2)
            ax.scatter(x[index], y[index], s=ATOM_SIZES.get(symbol, 560), color=color, edgecolors="#111827", linewidths=1.2, zorder=3)
            ax.text(x[index], y[index], symbol, ha="center", va="center", fontsize=9, weight="bold", color=text_color, zorder=4)

    animation = FuncAnimation(fig, update, frames=frames, interval=interval)
    animation.save(output_path, writer="pillow", dpi=105)
    plt.close(fig)
    return output_path


def render_vibration_3d_gif(
    symbols,
    positions,
    mode,
    output_path,
    frequency_cm1: float | None = None,
    title: str | None = None,
    amplitude: float = 0.35,
    frames: int = 48,
    interval: int = 55,
    rotation_degrees: float = 120.0,
):
    """Render a vibration as a rotating 3D ball-and-stick GIF."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    symbols = list(symbols)
    base = np.asarray(positions, dtype=float)
    disp = np.asarray(mode, dtype=float)
    pairs = bond_pairs(symbols, base)
    center = base.mean(axis=0)
    centered = base - center
    max_range = max(float(np.ptp(centered[:, 0])), float(np.ptp(centered[:, 1])), float(np.ptp(centered[:, 2])), 2.2)
    lim = max_range * 0.75 + amplitude * max(float(np.max(np.linalg.norm(disp, axis=1))), 1.0)

    fig = plt.figure(figsize=(5.2, 5.2), facecolor="#f8fafc")
    ax = fig.add_subplot(111, projection="3d")

    def update(frame):
        ax.clear()
        phase = np.sin(2.0 * np.pi * frame / frames)
        current = centered + amplitude * phase * disp

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=22, azim=frame * rotation_degrees / frames)
        ax.set_axis_off()

        label = title or "Rotating 3D vibration"
        if frequency_cm1 is not None:
            label = f"{label} | {frequency_cm1:.1f} cm$^{{-1}}$"
        ax.set_title(label, fontsize=12, color="#111827", pad=8)

        for i, j in pairs:
            ax.plot(
                [current[i, 0], current[j, 0]],
                [current[i, 1], current[j, 1]],
                [current[i, 2], current[j, 2]],
                color="#64748b",
                lw=3.0,
                solid_capstyle="round",
                zorder=1,
            )

        for index, symbol in enumerate(symbols):
            color = ATOM_COLORS.get(symbol, "#94a3b8")
            ax.scatter(
                current[index, 0],
                current[index, 1],
                current[index, 2],
                s=ATOM_SIZES.get(symbol, 560) * 0.75,
                color=color,
                edgecolors="#111827",
                linewidths=1.0,
                depthshade=True,
                zorder=2,
            )

    animation = FuncAnimation(fig, update, frames=frames, interval=interval)
    animation.save(output_path, writer="pillow", dpi=105)
    plt.close(fig)
    return output_path
