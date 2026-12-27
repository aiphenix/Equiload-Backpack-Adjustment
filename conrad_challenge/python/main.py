import csv
import time
from datetime import datetime
from pathlib import Path

import serial

from vision import collect_posture
from esp32 import read_batch

CSV_PATH = Path(__file__).resolve().parent.parent / "old_trials.csv"
SERIAL_PORT = "/dev/cu.usbserial-0001"
BAUD_RATE = 115200


def get_length(side):
    while True:
        try:
            length = float(input(f"{side} strap length (cm): "))
            if 0 < length < float("inf"):
                return length
        except ValueError:
            pass

        print("Enter a positive length in centimeters.")


def collect_condition(ser, condition, loaded=False):
    print(f"\n========== {condition} ==========")

    if loaded:
        print("Keep the backpack weight and contents unchanged.")
        left = get_length("Left")
        right = get_length("Right")
    else:
        left = None
        right = None

    input("Press Enter to open the camera...")

    posture = collect_posture(
        camera_index=0,
        condition=condition
    )

    if posture is None:
        raise RuntimeError("Camera capture cancelled.")

    print("\nStand still in the same posture.")
    print("Collecting the next 10-second sensor batch...")
    sensors = read_batch(ser, timeout=30)

    if not loaded:
        sensors.pop("left_fsr", None)
        sensors.pop("right_fsr", None)

    return {
        **posture,
        **sensors,
        "left_strap_cm": left,
        "right_strap_cm": right,
    }


def save_trials(rest, comfortable, equal, trial_id):
    rows = []

    for condition, loaded in [
        ("comfortable", comfortable),
        ("equal_straps", equal),
    ]:
        row = {
            "trial_id": trial_id,
            "condition": condition,
        }

        row.update({
            f"rest_{key}": value
            for key, value in rest.items()
        })

        row.update({
            f"loaded_{key}": value
            for key, value in loaded.items()
        })

        rows.append(row)

    new_file = (
        not CSV_PATH.exists()
        or CSV_PATH.stat().st_size == 0
    )

    fields = list(rows[0].keys())

    if not new_file:
        with CSV_PATH.open("r", newline="") as f:
            existing = next(csv.reader(f))

        if set(existing) != set(fields):
            print("CSV headers do not match.")
            print("Back up or rename the old trials.csv first.")
            return

        fields = existing

    with CSV_PATH.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)

        if new_file:
            writer.writeheader()

        writer.writerows(rows)

    print(f"\nSaved two loaded conditions to {CSV_PATH}")


def main():
    trial_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        with serial.Serial(
            SERIAL_PORT, BAUD_RATE, timeout=1
        ) as ser:
            time.sleep(2)

            print("\n1. NO BACKPACK")
            print("Remove the backpack, but keep the IMU attached.")
            rest = collect_condition(ser, "REST")

            print("\n2. COMFORTABLE BACKPACK")
            print("Put on the backpack.")
            print("Adjust both straps until comfortable.")
            print("Do not deliberately equalize the straps.")
            input("Press Enter when the fit is ready...")

            comfortable = collect_condition(
                ser, "COMFORTABLE", loaded=True
            )

            print("\n3. EQUAL-STRAP BACKPACK")
            print("Set both straps to the same measured length.")
            print("Only proceed if the fit is comfortable.")
            input("Press Enter when the straps are equal...")

            equal = collect_condition(
                ser, "EQUAL STRAPS", loaded=True
            )

        save_trials(rest, comfortable, equal, trial_id)

    except (
        serial.SerialException,
        TimeoutError,
        RuntimeError,
        KeyboardInterrupt,
    ) as e:
        print(f"\nTrial stopped: {e}")


if __name__ == "__main__":
    main()