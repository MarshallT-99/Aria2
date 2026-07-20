"""
Visualise Aria Gen2 MPS hand-tracking landmarks on a black background.

The CSV produced by MPS stores, per frame, 21 landmarks per hand in the
device frame (metres) as `tx/ty/tz_<side>_landmark_<i>_device`, plus a
`<side>_tracking_confidence` column that is -1 when the hand is not tracked.

Landmark index -> joint (from projectaria_tools HandLandmark enum):
    0 THUMB_FINGERTIP     7 THUMB_DISTAL        14 RING_PROXIMAL
    1 INDEX_FINGERTIP     8 INDEX_PROXIMAL      15 RING_INTERMEDIATE
    2 MIDDLE_FINGERTIP    9 INDEX_INTERMEDIATE  16 RING_DISTAL
    3 RING_FINGERTIP     10 INDEX_DISTAL        17 PINKY_PROXIMAL
    4 PINKY_FINGERTIP    11 MIDDLE_PROXIMAL     18 PINKY_INTERMEDIATE
    5 WRIST              12 MIDDLE_INTERMEDIATE 19 PINKY_DISTAL
    6 THUMB_INTERMEDIATE 13 MIDDLE_DISTAL       20 PALM_CENTER
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Skeleton connections (pairs of landmark indices), matching the official
# projectaria_tools hand skeleton (palm outline + one line per finger).
_HAND_CONNECTIONS = [
    # palm outline
    (5, 6), (6, 8), (8, 11), (11, 14), (14, 17), (17, 5), (5, 20),
    # thumb
    (5, 6), (6, 7), (7, 0),
    # index
    (5, 8), (8, 9), (9, 10), (10, 1),
    # middle
    (5, 11), (11, 12), (12, 13), (13, 2),
    # ring
    (5, 14), (14, 15), (15, 16), (16, 3),
    # pinky
    (5, 17), (17, 18), (18, 19), (19, 4),
]

_HAND_STYLE = {
    "left":  {"color": "#00e5ff", "label": "left"},   # cyan
    "right": {"color": "#ff6ec7", "label": "right"},  # pink
}


def _landmarks(row: pd.Series, side: str) -> np.ndarray | None:
    """Return a (21, 3) array of landmark positions for `side`, or None if
    the hand is not tracked in this frame."""
    if row.get(f"{side}_tracking_confidence", -1) < 0:
        return None
    pts = np.array(
        [[row[f"t{a}_{side}_landmark_{i}_device"] for a in "xyz"] for i in range(21)],
        dtype=float,
    )
    if not np.isfinite(pts).all():
        return None
    return pts


def visualise_hand_tracking(
    csv_path: str,
    animate: bool = True,
    fps: int = 20,
    save_path: str | None = None,
    show: bool = True,
    elev: float = -70.0,
    azim: float = -90.0,
):
    """Visualise MPS hand-tracking landmarks in 3D on a black background.

    Args:
        csv_path:  Path to `hand_tracking_results.csv`.
        animate:   If True, animate over all frames; otherwise draw the first
                   frame that contains a tracked hand.
        fps:       Playback frame rate for the animation / saved file.
        save_path: If given, write the animation to this path (.mp4 or .gif)
                   instead of / in addition to showing it.
        show:      If True, open an interactive window.
        elev/azim: 3D view angles. The device frame has +y roughly downwards,
                   so the default view flips it to look natural.

    Returns:
        The Matplotlib animation object (or None for a single static frame).
    """
    df = pd.read_csv(csv_path)

    # Keep only frames where at least one hand is tracked.
    tracked = (df.get("left_tracking_confidence", -1) >= 0) | (
        df.get("right_tracking_confidence", -1) >= 0
    )
    df = df[tracked].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("No tracked hand frames found in the CSV.")

    # Compute global bounds so the axes stay fixed during animation.
    all_pts = []
    for _, row in df.iterrows():
        for side in ("left", "right"):
            p = _landmarks(row, side)
            if p is not None:
                all_pts.append(p)
    all_pts = np.concatenate(all_pts, axis=0)
    center = all_pts.mean(axis=0)
    span = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() * 0.6 + 1e-3

    # --- figure / axes styling (black background) ---
    plt.rcParams["figure.facecolor"] = "black"
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("black")

    def _style_axes():
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0, 0, 0, 1.0))
            axis.line.set_color((0.3, 0.3, 0.3, 1.0))
            axis.label.set_color("white")
            axis.set_tick_params(colors="gray")
        ax.grid(False)
        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(center[1] - span, center[1] + span)
        ax.set_zlim(center[2] - span, center[2] + span)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")

    def _draw(frame_idx: int):
        ax.cla()
        _style_axes()
        row = df.iloc[frame_idx]
        ts = row.get("tracking_timestamp_us", np.nan)
        ax.set_title(
            f"Aria hand tracking — frame {frame_idx + 1}/{len(df)}"
            + (f"  (t={ts / 1e6:.2f}s)" if np.isfinite(ts) else ""),
            color="white",
        )
        for side, style in _HAND_STYLE.items():
            pts = _landmarks(row, side)
            if pts is None:
                continue
            ax.scatter(*pts.T, c=style["color"], s=25, depthshade=False)
            for a, b in _HAND_CONNECTIONS:
                seg = pts[[a, b]]
                ax.plot(*seg.T, c=style["color"], lw=2, alpha=0.9)
            ax.scatter(*pts[5], c="white", s=45, depthshade=False)  # wrist marker
        # legend
        handles = [
            plt.Line2D([], [], color=s["color"], marker="o", ls="-", label=s["label"])
            for s in _HAND_STYLE.values()
        ]
        ax.legend(handles=handles, loc="upper right", facecolor="black",
                  edgecolor="gray", labelcolor="white")

    if not animate:
        _draw(0)
        if save_path:
            fig.savefig(save_path, facecolor="black", dpi=150)
            print(f"Saved figure to {save_path}")
        if show:
            plt.show()
        return None

    anim = FuncAnimation(
        fig, _draw, frames=len(df), interval=1000 / fps, blit=False
    )

    if save_path:
        if save_path.lower().endswith(".gif"):
            from matplotlib.animation import PillowWriter
            anim.save(save_path, writer=PillowWriter(fps=fps))
        else:
            anim.save(save_path, fps=fps, dpi=150,
                      savefig_kwargs={"facecolor": "black"})
        print(f"Saved animation to {save_path}")

    if show:
        plt.show()
    return anim


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="Path to hand_tracking_results.csv")
    parser.add_argument("--static", action="store_true",
                        help="Draw only the first tracked frame")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--save", default=None,
                        help="Output file (.mp4 / .gif / .png)")
    parser.add_argument("--no-show", action="store_true",
                        help="Do not open an interactive window")
    args = parser.parse_args()

    visualise_hand_tracking(
        args.csv,
        animate=not args.static,
        fps=args.fps,
        save_path=args.save,
        show=not args.no_show,
    )
