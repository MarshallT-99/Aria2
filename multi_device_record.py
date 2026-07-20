import argparse
import threading
import time
import aria.sdk_gen2 as sdk_gen2


def record_on_device(
    device_client: sdk_gen2.DeviceClient,
    device,
    serial: str,
    duration: int,
    output_path: str,
    recording_name: str,
    profile: str,
    index: int,
    stop_event: threading.Event,
) -> None:
    try:
        recording_config = sdk_gen2.RecordingConfig()
        recording_config.recording_name = recording_name
        recording_config.profile_name = profile
        device.set_recording_config(recording_config)

        uuid = device.start_recording()
        if duration:
            print(f"[Device {index} | {serial}] Recording for {duration}s  (uuid: {uuid})")
            stop_event.wait(timeout=duration)
        else:
            print(f"[Device {index} | {serial}] Recording until cancelled  (uuid: {uuid})")
            stop_event.wait()

        device.stop_recording()
        print(f"[Device {index} | {serial}] Recording stopped")

        device.list_recordings()

        print(f"[Device {index} | {serial}] Downloading to {output_path!r}")
        device.download_recording(uuid=uuid, output_path=output_path)
        print(f"[Device {index} | {serial}] Download complete")
    except Exception as e:
        print(f"[Device {index} | {serial}] Error: {e}")
    finally:
        try:
            device_client.disconnect(device)
        except Exception:
            pass


def multi_device_record(duration: int, output_path: str, recording_name: str, profile: str) -> None:
    # Use a temporary client just for discovery
    discovery_client = sdk_gen2.DeviceClient()
    print("Discovering USB-connected devices...")
    device_serials = discovery_client.usb_network_devices()

    if not device_serials:
        print("No devices found. Ensure Aria glasses are connected via USB.")
        return

    print(f"Found {len(device_serials)} device(s): {device_serials}")

    # Each device gets its own DeviceClient so configs don't interfere
    connected = []
    for serial in device_serials:
        config = sdk_gen2.DeviceClientConfig()
        config.device_serial = serial
        dc = sdk_gen2.DeviceClient()
        dc.set_client_config(config)
        try:
            device = dc.connect()
            print(f"Connected to {serial}")
            connected.append((serial, dc, device))
        except Exception as e:
            print(f"Failed to connect to {serial}: {e}")

    if not connected:
        print("Could not connect to any devices.")
        return

    stop_event = threading.Event()

    threads = [
        threading.Thread(
            target=record_on_device,
            args=(dc, device, serial, duration, output_path, recording_name, profile, i, stop_event),
            daemon=True,
        )
        for i, (serial, dc, device) in enumerate(connected)
    ]

    for t in threads:
        t.start()

    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        print("\nCancelled — stopping all devices...")
        stop_event.set()
        for t in threads:
            t.join()

    print("All devices finished recording.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record simultaneously on multiple Aria devices via USB.")
    parser.add_argument(
        "--output",
        dest="output_path",
        type=str,
        default="",
        required=False,
        help="Output directory to save recordings",
    )
    parser.add_argument(
        "--duration",
        dest="duration",
        type=int,
        default=0,
        required=False,
        help="Recording duration in seconds (default: 0 = record until Ctrl+C)",
    )
    parser.add_argument(
        "--profile",
        dest="profile",
        type=str,
        default="profile9",
        required=False,
        help="Recording profile name (default: 'profile9')",
    )
    parser.add_argument(
        "--name",
        dest="recording_name",
        type=str,
        default="recording",
        required=False,
        help="Name for the saved recording file (default: 'recording')",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    multi_device_record(args.duration, args.output_path, args.recording_name, args.profile)
