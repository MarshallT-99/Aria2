import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from projectaria_tools.core.data_provider import create_vrs_data_provider
from projectaria_tools.core.sensor_data import TimeDomain, SensorDataType


KNOWN_LABELS = [
    "camera-rgb",
    "slam-front-left",
    "slam-front-right",
    "slam-side-left",
    "slam-side-right",
    "camera-et-left",
    "camera-et-right",
    "imu-left",
    "imu-right",
    "gps0",
    "baro0",
    "mag0",
    "mic",
]

# Used when FPS cannot yet be computed from buffered timestamps
STREAM_DEFAULT_FPS: dict[str, float] = {
    "camera-rgb": 30.0,
    "slam-front-left": 30.0,
    "slam-front-right": 30.0,
    "slam-side-left": 30.0,
    "slam-side-right": 30.0,
    "camera-et-left": 90.0,
    "camera-et-right": 90.0,
}

_FPS_DETECT_FRAMES = 10  # frames to buffer before computing FPS


class _VideoWriter:
    """cv2.VideoWriter with lazy initialisation so FPS can be computed from timestamps."""

    def __init__(self, path: Path, label: str) -> None:
        self._path = path
        self._label = label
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
            else STREAM_DEFAULT_FPS.get(self._label, 30.0)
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


def _build_label_map(provider, labels: list[str]) -> dict:
    result = {}
    for label in labels:
        try:
            sid = provider.get_stream_id_from_label(label)
            if sid is not None:
                result[label] = sid
        except Exception:
            pass
    return result


def extract_vrs(
    vrs_path: Path,
    out_dir: Path,
    start_s: float | None,
    end_s: float | None,
    stream_filter: list[str] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    provider = create_vrs_data_provider(str(vrs_path))

    active_labels = stream_filter if stream_filter else KNOWN_LABELS
    label_map = _build_label_map(provider, active_labels)
    if not label_map:
        print(f"  No matching streams found in {vrs_path.name}")
        return
    print(f"  Streams: {list(label_map.keys())}")

    deliver_options = provider.get_default_deliver_queued_options()
    deliver_options.deactivate_stream_all()
    active_label_map = {}
    for label, sid in label_map.items():
        try:
            if deliver_options.activate_stream(sid):
                active_label_map[label] = sid
        except RuntimeError:
            pass

    if not active_label_map:
        print(f"  No streams could be activated in {vrs_path.name}")
        return
    print(f"  Active streams: {list(active_label_map.keys())}")
    id_to_label = {str(v): k for k, v in active_label_map.items()}

    if start_s is not None or end_s is not None:
        t_first = provider.get_first_time_ns_all_streams(TimeDomain.DEVICE_TIME)
        t_last = provider.get_last_time_ns_all_streams(TimeDomain.DEVICE_TIME)
        t_start = t_first + int(start_s * 1e9) if start_s is not None else t_first
        t_end = t_first + int(end_s * 1e9) if end_s is not None else t_last
        deliver_options.set_truncate_first_device_time_ns(t_start)
        deliver_options.set_truncate_last_device_time_ns(t_end)

    video_writers: dict[str, _VideoWriter] = {}
    csv_files: dict[str, tuple] = {}   # label → (file_handle, csv.writer)
    audio_buf: dict[str, dict] = {}    # label → {samples, timestamps_ns}

    try:
        for sensor_data in provider.deliver_queued_sensor_data(deliver_options):
            label = id_to_label.get(str(sensor_data.stream_id()))
            if label is None:
                continue
            dtype = sensor_data.sensor_data_type()

            if dtype == SensorDataType.IMAGE:
                img_data, img_record = sensor_data.image_data_and_record()
                frame = img_data.to_numpy_array()
                if label not in video_writers:
                    video_writers[label] = _VideoWriter(out_dir / f"{label}.mp4", label)
                video_writers[label].add(frame, img_record.capture_timestamp_ns)

            elif dtype == SensorDataType.IMU:
                imu = sensor_data.imu_data()
                if label not in csv_files:
                    f = open(out_dir / f"{label}.csv", "w", newline="")
                    w = csv.writer(f)
                    w.writerow(["timestamp_ns", "accel_x_mss", "accel_y_mss", "accel_z_mss",
                                 "gyro_x_rads", "gyro_y_rads", "gyro_z_rads"])
                    csv_files[label] = (f, w)
                _, w = csv_files[label]
                a, g = imu.accel_msec2, imu.gyro_radsec
                w.writerow([imu.capture_timestamp_ns, a[0], a[1], a[2], g[0], g[1], g[2]])

            elif dtype == SensorDataType.GPS:
                gps = sensor_data.gps_data()
                if label not in csv_files:
                    f = open(out_dir / f"{label}.csv", "w", newline="")
                    w = csv.writer(f)
                    w.writerow(["timestamp_ns", "latitude", "longitude", "altitude_m",
                                 "accuracy_m", "speed_mps"])
                    csv_files[label] = (f, w)
                _, w = csv_files[label]
                w.writerow([gps.capture_timestamp_ns, gps.latitude, gps.longitude,
                             gps.altitude, gps.accuracy, gps.speed])

            elif dtype == SensorDataType.BAROMETER:
                baro = sensor_data.barometer_data()
                if label not in csv_files:
                    f = open(out_dir / f"{label}.csv", "w", newline="")
                    w = csv.writer(f)
                    w.writerow(["timestamp_ns", "pressure_pa", "temperature_c"])
                    csv_files[label] = (f, w)
                _, w = csv_files[label]
                w.writerow([baro.capture_timestamp_ns, baro.pressure, baro.temperature])

            elif dtype == SensorDataType.MAGNETOMETER:
                mag = sensor_data.magnetometer_data()
                if label not in csv_files:
                    f = open(out_dir / f"{label}.csv", "w", newline="")
                    w = csv.writer(f)
                    w.writerow(["timestamp_ns", "mag_x_T", "mag_y_T", "mag_z_T"])
                    csv_files[label] = (f, w)
                _, w = csv_files[label]
                m = mag.mag_tesla
                w.writerow([mag.capture_timestamp_ns, m[0], m[1], m[2]])

            elif dtype == SensorDataType.AUDIO:
                audio, record = sensor_data.audio_data_and_record()
                if label not in audio_buf:
                    audio_buf[label] = {"samples": [], "timestamps_ns": []}
                audio_buf[label]["samples"].extend(audio.data)
                audio_buf[label]["timestamps_ns"].extend(record.capture_timestamps_ns)

    finally:
        for vw in video_writers.values():
            vw.close()
        for fh, _ in csv_files.values():
            fh.close()

    # Write accumulated audio as numpy arrays
    for label, buf in audio_buf.items():
        np.save(out_dir / f"{label}_samples.npy", np.array(buf["samples"], dtype=np.int32))
        np.save(out_dir / f"{label}_timestamps.npy", np.array(buf["timestamps_ns"], dtype=np.int64))
        print(f"  Saved audio: {label} ({len(buf['samples'])} samples)")

    print(f"  Done → {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract sensor streams from Aria VRS recordings."
    )
    parser.add_argument(
        "--input", dest="input_path", type=str, required=True,
        help="Path to a .vrs file or a directory containing .vrs files",
    )
    parser.add_argument(
        "--output", dest="output_dir", type=str, required=True,
        help="Directory to write extracted files into",
    )
    parser.add_argument(
        "--start", dest="start_s", type=float, default=None,
        help="Start time in seconds from the beginning of the recording",
    )
    parser.add_argument(
        "--end", dest="end_s", type=float, default=None,
        help="End time in seconds from the beginning of the recording",
    )
    parser.add_argument(
        "--streams", dest="streams", type=str, default=None,
        help=(
            "Comma-separated list of stream labels to extract "
            "(default: all available). "
            "e.g. --streams camera-rgb,imu-left,gps0"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    stream_filter = [s.strip() for s in args.streams.split(",")] if args.streams else None

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)

    if input_path.is_dir():
        vrs_files = sorted(input_path.glob("*.vrs"))
        if not vrs_files:
            print(f"No .vrs files found in {input_path}")
        for vrs_file in vrs_files:
            print(f"\nExtracting {vrs_file.name}")
            extract_vrs(vrs_file, output_dir / vrs_file.stem, args.start_s, args.end_s, stream_filter)
    elif input_path.suffix == ".vrs":
        print(f"Extracting {input_path.name}")
        extract_vrs(input_path, output_dir, args.start_s, args.end_s, stream_filter)
    else:
        print(f"Input must be a .vrs file or a directory: {input_path}")
