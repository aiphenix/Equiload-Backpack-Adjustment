import serial
import time
import math

FIELDS = [
    "left_fsr",
    "right_fsr",
    "roll_deg",
    "pitch_deg",
    "sample_count",
]


def read_batch(ser, timeout=25):
    """Read the next complete ESP32 data batch."""
    ser.reset_input_buffer()
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        line = ser.readline().decode(
            "utf-8", errors="ignore"
        ).strip()

        if not line.startswith("DATA,"):
            continue

        parts = line.split(",")[1:]

        if len(parts) != len(FIELDS):
            continue

        try:
            values = [float(v) for v in parts]
        except ValueError:
            continue

        if not all(math.isfinite(v) for v in values):
            continue

        data = dict(zip(FIELDS, values))
        data["sample_count"] = int(data["sample_count"])
        return data

    raise TimeoutError("No valid ESP32 batch received.")


if __name__ == "__main__":
    import serial.tools.list_ports

    print("Available serial ports:")
    for port in serial.tools.list_ports.comports():
        print(port.device)