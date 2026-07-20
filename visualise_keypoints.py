"""
visualise_keypoints.py
Overlay Aria MPS hand tracking keypoints onto the RGB camera stream.

The Gen2 Aria glasses run hand tracking on-device (MPS) and embed the results
in the VRS file as a "handtracking" stream.  This script reads those 3D landmark
positions, projects them onto the RGB camera image using the device calibration,
and either saves an annotated video or returns the raw data for further analysis.

Usage (CLI):
    python visualise_keypoints.py --input recording.vrs --output annotated.mp4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from projectaria_tools.core.data_provider import create_vrs_data_provider
from projectaria_tools.core.sensor_data import TimeDomain, SensorDataType

from _core_pybinds.mps import hand_tracking as _ht

# Joint connections as (index_a, index_b) integer pairs
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (int(a), int(b)) for a, b in _ht.kHandJointConnections
]

_LEFT_COLOR  = (255,  64,   0)   # BGR orange
_RIGHT_COLOR = (255, 255,   0)   # BGR yellow
_DOT_RADIUS  = 6
_LINE_THICKNESS = 2

# Used when FPS cannot be derived from VRS metadata
_DEFAULT_FPS = 30.0


class _LazyVideoWriter:
    """Initialise cv2.VideoWriter on the first frame so dimensions are known."""

    def __init__(self, path: Path, fps: float) -> None:
        self._path = path
        self._fps = fps
        self._writer: cv2.VideoWriter | None = None

    def write(self, bgr: np.ndarray) -> None:
        if self._writer is None:
            h, w = bgr.shape[:2]
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = cv2.VideoWriter(
                str(self._path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self._fps,
                (w, h),
            )
        self._writer.write(bgr)

    def release(self) -> None:
        if self._writer:
            self._writer.release()
            self._writer = None


def _project_landmarks(
    landmark_positions_device, camera_calib
) -> list[tuple[int, int] | None]:
    """
    Project 3D device-frame landmarks to 2D pixel coordinates.
    Returns a list aligned with the 21 landmark indices; entries are None when
    a point projects behind the camera or outside the field of view.
    """
    T_camera_device = camera_calib.get_transform_device_camera().inverse()
    pixels: list[tuple[int, int] | None] = []
    for pt_device in landmark_positions_device:
        pt_camera = T_camera_device @ pt_device
        px = camera_calib.project(pt_camera)
        pixels.append((int(px[0]), int(px[1])) if px is not None else None)
    return pixels


def _draw_hand(frame: np.ndarray, pixels: list, color: tuple) -> None:
    """Draw landmark dots and skeleton connections onto *frame* in-place."""
    for a, b in HAND_CONNECTIONS:
        if pixels[a] is not None and pixels[b] is not None:
            cv2.line(frame, pixels[a], pixels[b], color, _LINE_THICKNESS)
    for p in pixels:
        if p is not None:
            cv2.circle(frame, p, _DOT_RADIUS, color, -1)


def visualise_keypoints(
    vrs_path: "Path | str",
    output_path: "Path | str | None" = None,
    display: bool = False,
    display_scale: float = 0.4,
) -> list[dict]:
    """
    Read hand tracking keypoints from a Gen2 Aria VRS recording and overlay
    them on the RGB camera stream.

    Parameters
    ----------
    vrs_path      : path to the .vrs recording file.
    output_path   : if given, write the annotated RGB video to this path.
    display       : show a live preview window while processing (press Q to quit).
    display_scale : scale factor applied to the preview window.

    Returns
    -------
    results : list of dicts, one per RGB frame, each with:
        "timestamp_ns"  : int   — capture timestamp
        "left"          : np.ndarray shape (21, 3) or None — 3-D device-frame coords
        "right"         : np.ndarray shape (21, 3) or None
    """
    vrs_path = Path(vrs_path)
    provider = create_vrs_data_provider(str(vrs_path))
    device_calib = provider.get_device_calibration()

    hand_stream_id = provider.get_stream_id_from_label("handtracking")
    if hand_stream_id is None:
        print(
            "No 'handtracking' stream found in this VRS file.\n"
            "This is a Gen2-only MPS feature. Ensure MPS hand tracking was "
            "enabled when recording."
        )
        return []

    rgb_stream_id = provider.get_stream_id_from_label("camera-rgb")
    if rgb_stream_id is None:
        print("No 'camera-rgb' stream found.")
        return []

    camera_calib = device_calib.get_camera_calib("camera-rgb")

    deliver_opts = provider.get_default_deliver_queued_options()
    deliver_opts.deactivate_stream_all()
    deliver_opts.activate_stream(rgb_stream_id)

    writer = _LazyVideoWriter(Path(output_path), _DEFAULT_FPS) if output_path else None

    results: list[dict] = []
    hand_slots_detected = 0

    try:
        for sensor_data in provider.deliver_queued_sensor_data(deliver_opts):
            if sensor_data.sensor_data_type() != SensorDataType.IMAGE:
                continue

            img_data, img_record = sensor_data.image_data_and_record()
            ts_ns = img_record.capture_timestamp_ns
            frame = img_data.to_numpy_array()

            bgr = (
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                if frame.ndim == 3
                else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            )

            hand_pose = provider.get_interpolated_hand_pose_data(
                stream_id=hand_stream_id, timestamp_ns=ts_ns
            )

            left_lm = right_lm = None
            if hand_pose is not None:
                if hand_pose.left_hand is not None:
                    left_lm = np.array(hand_pose.left_hand.landmark_positions_device)
                    _draw_hand(bgr, _project_landmarks(hand_pose.left_hand.landmark_positions_device, camera_calib), _LEFT_COLOR)
                    hand_slots_detected += 1
                if hand_pose.right_hand is not None:
                    right_lm = np.array(hand_pose.right_hand.landmark_positions_device)
                    _draw_hand(bgr, _project_landmarks(hand_pose.right_hand.landmark_positions_device, camera_calib), _RIGHT_COLOR)
                    hand_slots_detected += 1

            results.append({"timestamp_ns": ts_ns, "left": left_lm, "right": right_lm})

            if writer:
                writer.write(bgr)

            if display:
                preview = bgr if display_scale == 1.0 else cv2.resize(bgr, None, fx=display_scale, fy=display_scale)
                cv2.imshow("Hand Keypoints — press Q to quit", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    n = len(results)
    print(f"  Processed {n} frames, detected hands in {hand_slots_detected} hand-slots")
    if output_path:
        print(f"  Saved → {output_path}")

    return results


def plot_hand_skeleton(
    landmarks: np.ndarray,
    ax=None,
    color: str = "steelblue",
    title: str = "",
):
    """
    Draw a 2-D projection of one hand skeleton from 21 3-D device-frame landmarks.

    Parameters
    ----------
    landmarks : shape (21, 3) — 3-D device-frame positions from the MPS data.
                Columns are (x, y, z); the x-y plane is used for the 2-D view.
    ax        : matplotlib Axes; creates a new figure if None.
    color     : colour for dots and lines.
    title     : axes title (e.g. "Left" / "Right").

    Returns
    -------
    ax : the matplotlib Axes used.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 5))

    for a, b in HAND_CONNECTIONS:
        ax.plot(
            [landmarks[a, 0], landmarks[b, 0]],
            [landmarks[a, 1], landmarks[b, 1]],
            color=color, lw=1.5, zorder=1,
        )
    ax.scatter(landmarks[:, 0], landmarks[:, 1], s=20, c=color, zorder=2)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def plot_frame(
    vrs_path: "Path | str",
    results: list[dict],
    frame_idx: int,
):
    """
    Plot one RGB frame alongside its detected hand skeletons.

    Parameters
    ----------
    vrs_path  : source VRS recording (used to read the raw frame).
    results   : list returned by visualise_keypoints().
    frame_idx : index into *results* to display.

    Returns
    -------
    fig : matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    entry = results[frame_idx]
    ts_ns = entry["timestamp_ns"]

    provider = create_vrs_data_provider(str(vrs_path))
    rgb_stream_id = provider.get_stream_id_from_label("camera-rgb")

    image_data = provider.get_image_data_by_time_ns(
        stream_id=rgb_stream_id,
        time_ns=ts_ns,
        time_domain=TimeDomain.DEVICE_TIME,
    )
    rgb = image_data[0].to_numpy_array()

    hands = [("Left", entry["left"], "steelblue"), ("Right", entry["right"], "tomato")]
    n_hands = sum(1 for _, lm, _ in hands if lm is not None)
    ncols = 1 + max(n_hands, 1)

    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    axes[0].imshow(rgb)
    axes[0].set_title(f"Frame {frame_idx} — t={ts_ns}")
    axes[0].axis("off")

    ax_idx = 1
    for side, lm, color in hands:
        if lm is None:
            continue
        plot_hand_skeleton(lm, ax=axes[ax_idx], color=color, title=side)
        ax_idx += 1

    if n_hands == 0:
        axes[1].text(0.5, 0.5, "No hand detected", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].axis("off")

    fig.tight_layout()
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay Aria MPS hand keypoints on the RGB stream from a VRS file."
    )
    parser.add_argument(
        "--input", dest="vrs_path", required=True,
        help="Path to the .vrs recording file",
    )
    parser.add_argument(
        "--output", dest="output_path", default=None,
        help="Path for the annotated output video (optional)",
    )
    parser.add_argument(
        "--display", action="store_true",
        help="Show a live preview window while processing",
    )
    parser.add_argument(
        "--display-scale", type=float, default=0.4,
        help="Scale factor for the preview window (default: 0.4)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    visualise_keypoints(
        vrs_path=args.vrs_path,
        output_path=args.output_path,
        display=args.display,
        display_scale=args.display_scale,
    )
