import cv2
import numpy as np
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).parent / "pose_landmarker_lite.task"

# MediaPipe landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24


class PoseTracker:
    def __init__(self, camera_index=0):
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.landmarker = (
            vision.PoseLandmarker.create_from_options(options)
        )

        self.camera = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        self.timestamp_ms = 0

        if not self.camera.isOpened():
            self.landmarker.close()
            raise RuntimeError("Could not open webcam.")

    def get_frame(self):
        import time

        for _ in range(30):
            success, frame = self.camera.read()

            if success and frame is not None:
                return frame

            time.sleep(0.1)

        raise RuntimeError("Could not read webcam frame after retries.")

    def detect(self, frame):
        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        self.timestamp_ms += 33
        result = self.landmarker.detect_for_video(
            image, self.timestamp_ms
        )

        if not result.pose_landmarks:
            return None

        landmarks = result.pose_landmarks[0]
        points = {}

        indices = {
            "left_shoulder": LEFT_SHOULDER,
            "right_shoulder": RIGHT_SHOULDER,
            "left_hip": LEFT_HIP,
            "right_hip": RIGHT_HIP
        }

        for name, index in indices.items():
            landmark = landmarks[index]

            if landmark.visibility is not None:
                if landmark.visibility < 0.5:
                    return None

            points[name] = np.array([
                landmark.x * width,
                landmark.y * height
            ])

        return points

    def close(self):
        self.camera.release()
        self.landmarker.close()


def midpoint(a, b):
    return (a + b) / 2


def lean(top, bottom):
    """
    Signed angle of the torso relative to vertical.
    Positive means the shoulders are to the right
    of the hips in the image.
    """
    dx = top[0] - bottom[0]
    dy = bottom[1] - top[1]

    return float(np.degrees(np.arctan2(dx, dy)))


def tilt(a, b):
    """
    Signed angle of a line relative to horizontal.
    """
    dx = b[0] - a[0]
    dy = b[1] - a[1]

    # Consistent image-left to image-right ordering
    if dx < 0:
        dx, dy = -dx, -dy

    return float(np.degrees(np.arctan2(dy, dx)))


def calculate_angles(points, view="front"):
    a = points["left_shoulder"]
    b = points["right_shoulder"]
    c = points["left_hip"]
    d = points["right_hip"]

    S = midpoint(a, b)
    H = midpoint(c, d)

    if view == "front":
        return {
            "sideways_deg": lean(S, H),
            "shoulder_deg": tilt(a, b),
            "hip_deg": tilt(c, d)
        }

    elif view == "side":
        return {
            "forward_deg": lean(S, H)
        }

    else:
        raise ValueError("View must be 'front' or 'side'.")


def draw_measurements(frame, points, angles):
    output = frame.copy()

    a = points["left_shoulder"]
    b = points["right_shoulder"]
    c = points["left_hip"]
    d = points["right_hip"]

    S = midpoint(a, b)
    H = midpoint(c, d)

    def pixel(point):
        return tuple(np.round(point).astype(int))

    # Shoulder and hip lines
    cv2.line(output, pixel(a), pixel(b), (0, 165, 255), 3)
    cv2.line(output, pixel(c), pixel(d), (0, 165, 255), 3)

    # Torso axis
    cv2.line(output, pixel(H), pixel(S), (255, 255, 0), 3)

    # Vertical reference
    vertical_top = np.array([H[0], S[1]])
    cv2.line(
        output, pixel(H), pixel(vertical_top),
        (255, 255, 255), 2
    )

    for point in [a, b, c, d, S, H]:
        cv2.circle(output, pixel(point), 5, (255, 255, 0), -1)

    for i, (name, value) in enumerate(angles.items()):
        cv2.putText(
            output,
            f"{name}: {value:.2f}",
            (20, 35 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    return output


def capture_view(tracker, view="front", label=""):
    """SPACE to capture a valid pose, Q to cancel."""
    while True:
        frame = tracker.get_frame()
        points = tracker.detect(frame)

        if points is not None:
            angles = calculate_angles(points, view)
            display = draw_measurements(frame, points, angles)
            status = "SPACE: capture | Q: cancel"
        else:
            display = frame.copy()
            status = "Waiting for visible shoulders and hips"

        cv2.putText(
            display,
            f"{label} - {view.upper()}",
            (15, display.shape[0] - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            status,
            (15, display.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.imshow("Posture Capture", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            raise KeyboardInterrupt("Capture cancelled.")

        if key == 32 and points is not None:
            return angles, display


def collect_posture(camera_index=0, condition="REST"):
    tracker = PoseTracker(camera_index)

    try:
        print(f"\n{condition}: FRONT VIEW")
        print("Face the camera and press Space.")

        front_angles, _ = capture_view(
            tracker, "front", condition
        )

        print(f"\n{condition}: SIDE VIEW")
        print("Turn 90 degrees and press Space.")

        side_angles, _ = capture_view(
            tracker, "side", condition
        )

        return {
            **front_angles,
            **side_angles
        }

    finally:
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    data = collect_posture()
    print(data)