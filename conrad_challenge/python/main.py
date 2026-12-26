import csv
import time
from pathlib import Path
from datetime import datetime

import serial

from vision import collect_posture
from esp32 import read_batch


# ---------------- CONFIGURATION ----------------

SERIAL_PORT = "/dev/cu.usbserial-0001"
BAUD_RATE = 115200
CAMERA_INDEX = 0

# Save in the conrad_challenge project root
CSV_PATH = Path(__file__).resolve().parent.parent / "trials.csv"

POSTURE_FIELDS = [
    "sideways_deg",
    "shoulder_deg",
    "hip_deg",
    "forward_deg",
]

SENSOR_FIELDS = [
    "left_fsr",
    "right_fsr",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "sample_count",
]

CSV_FIELDS = [
    "trial_id",
    "timestamp",
    "condition",
    "left_strap_cm",
    "right_strap_cm",
    "comfortable_average_cm",
] + POSTURE_FIELDS + SENSOR_FIELDS


# ---------------- CSV FUNCTIONS ----------------

def check_csv():
    """Prevent writing into a CSV with incompatible headers."""
    if CSV_PATH.exists() and CSV_PATH.stat().st_size > 0:
        with CSV_PATH.open("r", newline="") as f:
            existing_headers = next(csv.reader(f), [])

        if existing_headers != CSV_FIELDS:
            raise ValueError(
                f"\nCSV headers do not match: {CSV_PATH}\n"
                "Rename the existing trials.csv to "
                "trials_previous.csv before running again."
            )


def get_next_trial_id():
    """Find the next available trial number."""
    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        return 1

    with CSV_PATH.open("r", newline="") as f:
        reader = csv.DictReader(f)
        ids = [
            int(row["trial_id"])
            for row in reader
            if row.get("trial_id")
        ]

    return max(ids, default=0) + 1


def save_row(row):
    """Append one completed condition to trials.csv."""
    check_csv()

    needs_header = (
        not CSV_PATH.exists()
        or CSV_PATH.stat().st_size == 0
    )

    with CSV_PATH.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)

        if needs_header:
            writer.writeheader()

        writer.writerow(row)

    print(f"Saved: {row['condition']}")


# ---------------- INPUT FUNCTIONS ----------------

def get_length(side):
    """Read a positive strap length in centimeters."""
    while True:
        try:
            length = float(
                input(f"Enter {side} strap length (cm): ")
            )

            if length > 0:
                return length

        except ValueError:
            pass

        print("Please enter a positive number.")


def wait_for_ready():
    input("\nPress Enter when ready to capture posture...")


# ---------------- MEASUREMENT ----------------

def collect_condition(
    ser,
    trial_id,
    condition,
    left_length=None,
    right_length=None,
    average_length=None,
    is_rest=False,
):
    print("\n" + "=" * 55)
    print(f"CONDITION: {condition.upper()}")

    if is_rest:
        print("Remove the backpack.")
        print("Stand naturally in your usual unloaded posture.")
    else:
        print(f"Left strap:  {left_length:.2f} cm")
        print(f"Right strap: {right_length:.2f} cm")
        print("Adjust the straps to these lengths.")
        print("Stand naturally without deliberately correcting posture.")

    wait_for_ready()

    print("\nStarting camera posture capture...")

    posture = collect_posture(camera_index=CAMERA_INDEX)

    if not posture:
        raise RuntimeError("Posture capture was cancelled or failed.")

    print("\nCollecting sensor batch...")
    start = time.monotonic()

    sensors = read_batch(ser, timeout=30)

    elapsed = time.monotonic() - start

    if not sensors:
        raise RuntimeError("No sensor batch received.")

    print(f"Serial wait: {elapsed:.2f} seconds")
    print(f"IMU samples: {sensors.get('sample_count', 'unknown')}")

    row = {
        "trial_id": trial_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "condition": condition,
        "left_strap_cm": (
            "" if left_length is None else round(left_length, 2)
        ),
        "right_strap_cm": (
            "" if right_length is None else round(right_length, 2)
        ),
        "comfortable_average_cm": (
            "" if average_length is None
            else round(average_length, 2)
        ),
    }

    for field in POSTURE_FIELDS:
        row[field] = posture.get(field, "")

    for field in SENSOR_FIELDS:
        row[field] = sensors.get(field, "")

    # Pressure is not meaningful without the backpack.
    if is_rest:
        row["left_fsr"] = ""
        row["right_fsr"] = ""

    save_row(row)


# ---------------- MAIN EXPERIMENT ----------------

def main():
    check_csv()
    trial_id = get_next_trial_id()

    print("\nCONRAD CHALLENGE POSTURE EXPERIMENT")
    print(f"Trial ID: {trial_id}")
    print(f"Output: {CSV_PATH}")

    with serial.Serial(
        SERIAL_PORT,
        BAUD_RATE,
        timeout=1,
    ) as ser:

        time.sleep(2)

        # 1. No-backpack baseline
        collect_condition(
            ser=ser,
            trial_id=trial_id,
            condition="no_backpack",
            is_rest=True,
        )

        # 2. Naturally comfortable backpack fit
        print("\nPut on the backpack.")
        print("Adjust both straps until the backpack feels comfortable.")
        print("Do not intentionally make the straps equal.")

        input("Press Enter once you have adjusted the backpack...")

        left_comfort = get_length("left")
        right_comfort = get_length("right")

        average = (left_comfort + right_comfort) / 2

        print(f"\nComfortable average: {average:.2f} cm")

        collect_condition(
            ser=ser,
            trial_id=trial_id,
            condition="comfortable",
            left_length=left_comfort,
            right_length=right_comfort,
            average_length=average,
        )

        # 3. Equal-length straps
        collect_condition(
            ser=ser,
            trial_id=trial_id,
            condition="equal_straps",
            left_length=average,
            right_length=average,
            average_length=average,
        )

        # 4-6. Right strap longer
        for offset in [2, 4, 6]:
            collect_condition(
                ser=ser,
                trial_id=trial_id,
                condition=f"right_longer_{offset}cm",
                left_length=average,
                right_length=average + offset,
                average_length=average,
            )

        # 7-9. Left strap longer
        for offset in [2, 4, 6]:
            collect_condition(
                ser=ser,
                trial_id=trial_id,
                condition=f"left_longer_{offset}cm",
                left_length=average + offset,
                right_length=average,
                average_length=average,
            )

    print("\n" + "=" * 55)
    print(f"Trial {trial_id} complete.")
    print("All nine conditions have been saved.")
    print(f"CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()