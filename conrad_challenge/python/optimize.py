import argparse
import csv
import json
import math
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fitting import ANGLES, INITIAL, calibration_for, fit_trial, force_terms

CSV = Path(__file__).resolve().parent.parent / "trials.csv"


def optimize(trial, port, camera):
    data = pd.read_csv(
        CSV,
        dtype={"trial_id": str},
        float_precision="round_trip"
    )

    rows = data.loc[data["trial_id"] == trial].copy()

    if len(rows) < len(INITIAL):
        raise ValueError("Choose a trial ID with all nine initial measurements.")

    center = float(rows.iloc[1]["comfortable_average_cm"])
    calibration = calibration_for(CSV, trial)

    report = CSV.parent / "results" / f"trial_{trial}.json"
    report.parent.mkdir(exist_ok=True)

    size = CSV.stat().st_size

    with ExitStack() as stack:
        ser = None

        while True:
            result = fit_trial(rows, calibration=calibration)

            tmp = report.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(trial_id=trial, **result),
                    indent=2,
                    allow_nan=False
                )
            )
            tmp.replace(report)

            print(result["warning"])
            print("Completed iterations:", result["iterations"])
            print("Best observed:", result["best_observed"])
            print("Predicted optimum:", result["predicted_optimum"])

            pair = result["next_candidate"]

            if pair is None:
                print("Stopped:", result["stop_reason"])
                print("Final measured choice:", result["final_configuration"])
                print("Results:", report)
                return result

            label = f"optimization_{result['iterations'] + 1}"
            left = pair["left_strap_cm"]
            right = pair["right_strap_cm"]

            print(label, "Expected improvement:", pair["expected_improvement"])
            print(f"Set and verify left {left:.1f} cm and right {right:.1f} cm.")

            if input("Enter to capture, q to pause: ").strip().lower() == "q":
                return

            if ser is None:
                import serial
                from vision import collect_posture
                from esp32 import read_batch

                ser = stack.enter_context(
                    serial.Serial(port, 115200, timeout=1)
                )

                time.sleep(2)

            posture = collect_posture(
                camera_index=camera,
                condition=label
            )

            if not posture or not all(
                math.isfinite(float(posture.get(k, "nan"))) for k in ANGLES
            ):
                print("Invalid posture capture. Retry.")
                continue

            sensors = read_batch(ser, timeout=30)

            fsr = np.array([
                [sensors["left_fsr"], sensors["right_fsr"]]
            ], dtype=float)

            if not np.isfinite(fsr).all() or (fsr < 0).any() or fsr.sum() <= 0:
                print("Invalid FSR readings. Retry.")
                continue

            if calibration is not None:
                force_terms(fsr, calibration)

            if (fsr == 0).any() and input(
                "One sensor reads zero. Keep it? [y/N] "
            ).strip().lower() != "y":
                continue

            record = dict(posture, **sensors)

            record.update(
                trial_id=trial,
                timestamp=datetime.now().isoformat(timespec="seconds"),
                condition=label,
                left_strap_cm=left,
                right_strap_cm=right,
                comfortable_average_cm=center
            )

            row = {
                k: record.get(k, "")
                for k in data.columns
            }

            if CSV.stat().st_size != size:
                raise RuntimeError("CSV changed. Restart with the same trial ID.")

            with CSV.open("rb") as file:
                file.seek(-1, 2)
                newline = file.read(1) not in (b"\n", b"\r")

            with CSV.open("a", newline="", encoding="utf-8") as file:
                if newline:
                    file.write("\n")

                csv.DictWriter(
                    file,
                    fieldnames=list(data.columns)
                ).writerow(row)

            size = CSV.stat().st_size

            rows = pd.concat(
                [rows, pd.DataFrame([row])],
                ignore_index=True
            )

            print("Saved", label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trial_id", type=int)
    parser.add_argument("--port", default="/dev/cu.usbserial-0001")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    try:
        optimize(str(args.trial_id), args.port, args.camera)
    except (KeyboardInterrupt, EOFError):
        print("\nPaused. Run the same command to resume.")
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        raise SystemExit(str(error))