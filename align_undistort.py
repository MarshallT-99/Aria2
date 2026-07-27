"""Align multi-device Aria recordings and write undistorted camera-rgb video.

Single-file combination of two pipeline steps:

  1. Alignment  - compute the overlapping SUBGHZ sync window across all .vrs
                  recordings in a directory (same logic as alignment.py) and
                  convert it to each device's DEVICE_TIME range.
  2. Undistort  - read the camera-rgb frames that fall inside each device's
                  aligned window, remove the fisheye distortion using the
                  device calibration, and write an undistorted .mp4 per device.

Undistortion needs the camera calibration, which lives inside the VRS, so this
reads directly from the .vrs files (not from previously extracted .mp4s).

Example:
    python align_undistort.py --input recordings/ --output undistorted/
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from projectaria_tools.core.calibration import (
    distort_by_calibration,
    get_linear_camera_calibration,
)
from projectaria_tools.core.data_provider import create_vrs_data_provider
from projectaria_tools.core.sensor_data import SensorDataType, TimeDomain, TimeSyncMode

RGB_LABEL = "camera-rgb"
_FPS_DETECT_FRAMES = 10  # frames to buffer before computing FPS
_DEFAULT_FPS = 30.0


class _VideoWriter:
    """cv2.VideoWriter with lazy init so FPS can be computed from timestamps."""

    def __init__(self, path: Path, default_fps: float = _DEFAULT_FPS) -> None:
        self._path = path
        self._default_fps = default_fps
        self._writer: cv2.VideoWriter | None = None
        self._buf_frames: list[np.ndarray] = []
        self._buf_ts: list[int] = []

    def add(self, frame: np.ndarray, ts_ns: int) -> None:
        if self._writer is None:
            self._buf_frames.append(frame)
            self._buf_ts.append(ts_ns)
            if len(self._buf_ts) >= _FPS_DETECT_FRAMES:
                self._init()
        else:
            self._write(frame)

    def _init(self) -> None:
        dt_ns = self._buf_ts[-1] - self._buf_ts[0]
        fps = (
            (len(self._buf_ts) - 1) / (dt_ns / 1e9)
            if dt_ns > 0
            else self._default_fps
        )
        first = self._buf_frames[0]
        is_color = first.ndim == 3
        h, w = first.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self._path), fourcc, fps, (w, h), isColor=is_color)
        for f in self._buf_frames:
            self._write(f)
        self._buf_frames.clear()
        self._buf_ts.clear()

    def _write(self, frame: np.ndarray) -> None:
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is None and self._buf_frames:
            self._init()
        if self._writer:
            self._writer.release()
            self._writer = None


# --------------------------------------------------------------------------- #
# Alignment (ported from alignment.py)
# --------------------------------------------------------------------------- #
def load_providers(directory: str) -> dict:
    """Load VRS data providers for every .vrs file found in directory."""
    vrs_files = sorted(Path(directory).glob("*.vrs"))
    if not vrs_files:
        print(f"No .vrs files found in {directory}")
        return {}

    providers = {}
    for vrs_file in vrs_files:
        try:
            providers[vrs_file.name] = create_vrs_data_provider(str(vrs_file))
            print(f"Loaded: {vrs_file.name}")
        except Exception as e:
            print(f"Failed to load {vrs_file.name}: {e}")
    return providers


def get_subghz_range(provider, name: str) -> tuple[int, int] | None:
    """Return (first_ns, last_ns) in SUBGHZ domain, or None if unavailable."""
    try:
        first_ns = provider.get_first_time_ns_all_streams(TimeDomain.SUBGHZ)
        last_ns = provider.get_last_time_ns_all_streams(TimeDomain.SUBGHZ)
        return first_ns, last_ns
    except Exception as e:
        print(f"  {name}: SUBGHZ timestamps unavailable ({e})")
        return None


def compute_alignment(providers: dict) -> dict:
    """Compute the per-device DEVICE_TIME window from the SUBGHZ overlap.

    Returns a dict: name -> {device_time_start_ns, device_time_end_ns, ...}.
    Returns an empty dict if fewer than 2 recordings have SUBGHZ sync data or
    if there is no overlapping window.
    """
    print("\nSUBGHZ time ranges:")
    ranges: dict[str, tuple[int, int]] = {}
    for name, provider in providers.items():
        result = get_subghz_range(provider, name)
        if result is not None:
            first_ns, last_ns = result
            ranges[name] = (first_ns, last_ns)
            print(f"  {name}: {first_ns} → {last_ns} ns  ({(last_ns - first_ns) / 1e9:.3f} s)")

    if len(ranges) < 2:
        print("Not enough recordings with SUBGHZ sync data to compute alignment.")
        return {}

    overlap_start = max(r[0] for r in ranges.values())
    overlap_end = min(r[1] for r in ranges.values())

    if overlap_start >= overlap_end:
        print("\nNo overlapping SUBGHZ window found. Were all devices recording simultaneously?")
        return {}

    duration_s = (overlap_end - overlap_start) / 1e9
    print("\nSynchronized overlap window (SUBGHZ):")
    print(f"  Start : {overlap_start} ns")
    print(f"  End   : {overlap_end} ns")
    print(f"  Duration: {duration_s:.3f} s")

    print("\nPer-device aligned time ranges (DEVICE_TIME):")
    results: dict[str, dict] = {}
    for name, provider in providers.items():
        if name not in ranges:
            continue
        try:
            start_device = provider.convert_from_synctime_to_device_time_ns(overlap_start, TimeSyncMode.SUBGHZ)
            end_device = provider.convert_from_synctime_to_device_time_ns(overlap_end, TimeSyncMode.SUBGHZ)
            results[name] = {
                "subghz_start_ns": overlap_start,
                "subghz_end_ns": overlap_end,
                "device_time_start_ns": start_device,
                "device_time_end_ns": end_device,
                "duration_s": duration_s,
            }
            print(f"  {name}: {start_device} → {end_device} ns")
        except Exception as e:
            print(f"  {name}: conversion failed ({e})")

    return results


# --------------------------------------------------------------------------- #
# Undistortion
# --------------------------------------------------------------------------- #
def _make_dst_calibration(src_calib, focal: float | None, size: int | None):
    """Build the linear (pinhole) destination calibration for camera-rgb.

    Defaults to the source resolution and focal length so the undistorted image
    keeps the same size and roughly the same scale as the original.
    """
    img_size = src_calib.get_image_size()
    src_w, src_h = int(img_size[0]), int(img_size[1])
    out_w = size if size is not None else src_w
    out_h = size if size is not None else src_h
    out_focal = focal if focal is not None else float(src_calib.get_focal_lengths()[0])
    return get_linear_camera_calibration(out_w, out_h, out_focal, RGB_LABEL)


def undistort_rgb(
    provider,
    name: str,
    out_path: Path,
    window: dict | None,
    focal: float | None,
    size: int | None,
    rotate: bool,
) -> None:
    """Read camera-rgb frames (optionally within `window`), undistort, write .mp4."""
    rgb_stream_id = provider.get_stream_id_from_label(RGB_LABEL)
    if rgb_stream_id is None:
        print(f"  {name}: no '{RGB_LABEL}' stream, skipping.")
        return

    device_calib = provider.get_device_calibration()
    src_calib = device_calib.get_camera_calib(RGB_LABEL)
    dst_calib = _make_dst_calibration(src_calib, focal, size)

    deliver_opts = provider.get_default_deliver_queued_options()
    deliver_opts.deactivate_stream_all()
    deliver_opts.activate_stream(rgb_stream_id)

    if window is not None:
        deliver_opts.set_truncate_first_device_time_ns(window["device_time_start_ns"])
        deliver_opts.set_truncate_last_device_time_ns(window["device_time_end_ns"])

    writer = _VideoWriter(out_path)
    n_frames = 0
    try:
        for sensor_data in provider.deliver_queued_sensor_data(deliver_opts):
            if sensor_data.sensor_data_type() != SensorDataType.IMAGE:
                continue
            img_data, img_record = sensor_data.image_data_and_record()
            frame = img_data.to_numpy_array()

            undistorted = distort_by_calibration(frame, dst_calib, src_calib)
            if rotate:
                undistorted = np.rot90(undistorted, -1)

            writer.add(undistorted, img_record.capture_timestamp_ns)
            n_frames += 1
    finally:
        writer.close()

    print(f"  {name}: wrote {n_frames} undistorted frames → {out_path}")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def align_and_undistort(
    directory: str,
    out_dir: str,
    output_json: str | None = None,
    focal: float | None = None,
    size: int | None = None,
    rotate: bool = False,
) -> None:
    providers = load_providers(directory)
    if not providers:
        return

    alignment = compute_alignment(providers)
    if alignment:
        if output_json:
            Path(output_json).write_text(json.dumps(alignment, indent=2))
            print(f"\nAlignment saved to {output_json}")
    else:
        print(
            "\nProceeding without a shared window — undistorting each recording's "
            "full camera-rgb stream."
        )

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    print("\nUndistorting camera-rgb:")
    for name, provider in providers.items():
        window = alignment.get(name)  # None if no alignment / not in overlap
        out_file = out_path_dir / f"{Path(name).stem}_rgb_undistorted.mp4"
        undistort_rgb(provider, name, out_file, window, focal, size, rotate)

    print(f"\nDone → {out_path_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Align all VRS recordings in a directory via SUBGHZ timestamps and "
            "write an undistorted camera-rgb .mp4 per device over the aligned window."
        )
    )
    parser.add_argument(
        "--input", dest="directory", type=str, required=True,
        help="Directory containing .vrs recording files",
    )
    parser.add_argument(
        "--output", dest="output_dir", type=str, required=True,
        help="Directory to write undistorted .mp4 files into",
    )
    parser.add_argument(
        "--output-json", dest="output_json", type=str, default=None,
        help="Optional path to save the alignment result as JSON",
    )
    parser.add_argument(
        "--focal", dest="focal", type=float, default=None,
        help="Focal length (px) for the undistorted pinhole output "
             "(default: source camera focal length)",
    )
    parser.add_argument(
        "--size", dest="size", type=int, default=None,
        help="Square output resolution in px for the undistorted image "
             "(default: source resolution)",
    )
    parser.add_argument(
        "--rotate", dest="rotate", action="store_true",
        help="Rotate output -90° for upright viewing (Aria RGB is stored rotated)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    align_and_undistort(
        args.directory,
        args.output_dir,
        output_json=args.output_json,
        focal=args.focal,
        size=args.size,
        rotate=args.rotate,
    )
