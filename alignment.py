import argparse
import json
from pathlib import Path

from projectaria_tools.core.data_provider import create_vrs_data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeSyncMode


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


def align_recordings(directory: str, output_json: str | None = None) -> None:
    providers = load_providers(directory)
    if len(providers) < 2:
        print(f"Need at least 2 recordings to align; found {len(providers)}.")
        return

    # Get SUBGHZ time range per recording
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
        return

    # Compute overlapping window across all recordings
    overlap_start = max(r[0] for r in ranges.values())
    overlap_end = min(r[1] for r in ranges.values())

    if overlap_start >= overlap_end:
        print("\nNo overlapping SUBGHZ window found. Were all devices recording simultaneously?")
        return

    duration_s = (overlap_end - overlap_start) / 1e9
    print(f"\nSynchronized overlap window (SUBGHZ):")
    print(f"  Start : {overlap_start} ns")
    print(f"  End   : {overlap_end} ns")
    print(f"  Duration: {duration_s:.3f} s")

    # Convert overlap bounds to each device's DEVICE_TIME
    print("\nPer-device aligned time ranges (DEVICE_TIME):")
    results = {}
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

    if output_json:
        out_path = Path(output_json)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nAlignment saved to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-align all VRS recordings in a directory using SUBGHZ timestamps."
    )
    parser.add_argument(
        "--input",
        dest="directory",
        type=str,
        required=True,
        help="Directory containing .vrs recording files",
    )
    parser.add_argument(
        "--output",
        dest="output_json",
        type=str,
        default=None,
        required=False,
        help="Optional path to save alignment results as a JSON file",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    align_recordings(args.directory, args.output_json)
