

import sys
import os

# ── MUST set display env vars BEFORE importing cv2 ───────────────────────────
os.environ["DISPLAY"]         = ":0"
os.environ["QT_QPA_PLATFORM"] = "xcb"

import struct
import subprocess
import threading
import time
import numpy as np
import cv2
import mediapipe as mp

# ── Settings ──────────────────────────────────────────────────────────────────
WIDTH          = 640
HEIGHT         = 480
GRID_SIZE      = 16
COORD_MAX      = 100
MIN_CONFIDENCE = 0.5
WIN_NAME       = "Face Detection - Pi 4"

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
CAMERA_SERVER = os.path.join(SCRIPT_DIR, "camera_server.py")
SYSTEM_PYTHON = "/usr/bin/python3"

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils


def pixel_to_grid(cx_n: float, cy_n: float):
    half  = GRID_SIZE / 2
    scale = COORD_MAX / half
    gx = int(round( (cx_n * GRID_SIZE - half) * scale))
    gy = int(round(-(cy_n * GRID_SIZE - half) * scale))
    gx = max(-COORD_MAX, min(COORD_MAX, gx))
    gy = max(-COORD_MAX, min(COORD_MAX, gy))
    return gx, gy


def select_nearest_face(detections):
    """
    Given a list of MediaPipe detections, return the one that is
    NEAREST to the camera. A closer face occupies a larger fraction
    of the frame, so we pick the detection with the largest
    bounding-box AREA (width * height in normalised 0-1 units).
    """
    if not detections:
        return None

    nearest = None
    largest_area = -1.0

    for det in detections:
        bbox = det.location_data.relative_bounding_box
        area = bbox.width * bbox.height
        if area > largest_area:
            largest_area = area
            nearest = det

    return nearest


def draw_grid(frame) -> None:
    h, w = frame.shape[:2]
    for i in range(1, GRID_SIZE):
        cv2.line(frame, (int(w*i/GRID_SIZE), 0),
                        (int(w*i/GRID_SIZE), h), (55, 55, 55), 1)
        cv2.line(frame, (0, int(h*i/GRID_SIZE)),
                        (w, int(h*i/GRID_SIZE)), (55, 55, 55), 1)
    cx, cy = w // 2, h // 2
    cv2.line(frame,   (cx-18, cy), (cx+18, cy), (0, 220, 220), 2)
    cv2.line(frame,   (cx, cy-18), (cx, cy+18), (0, 220, 220), 2)
    cv2.circle(frame, (cx, cy), 4, (0, 220, 220), -1)


def draw_coordinate_axes(frame, gx, gy, face_detected) -> None:
    h, w   = frame.shape[:2]
    margin = 10
    size   = 80
    ox = w - margin - size
    oy = h - margin - size

    cv2.rectangle(frame, (ox-5, oy-5), (ox+size+5, oy+size+5), (30, 30, 30), -1)
    cv2.rectangle(frame, (ox-5, oy-5), (ox+size+5, oy+size+5), (80, 80, 80),  1)

    cx_ax = ox + size // 2
    cy_ax = oy + size // 2
    cv2.line(frame, (ox, cy_ax),  (ox+size, cy_ax), (100, 100, 100), 1)
    cv2.line(frame, (cx_ax, oy),  (cx_ax, oy+size), (100, 100, 100), 1)
    cv2.putText(frame, "+X", (ox+size-14, cy_ax-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (120,120,120), 1)
    cv2.putText(frame, "+Y", (cx_ax+3, oy+10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (120,120,120), 1)

    if face_detected:
        dot_x = int(cx_ax + (gx / COORD_MAX) * (size // 2))
        dot_y = int(cy_ax - (gy / COORD_MAX) * (size // 2))
        dot_x = max(ox, min(ox+size, dot_x))
        dot_y = max(oy, min(oy+size, dot_y))
        cv2.circle(frame, (dot_x, dot_y), 6, (0, 255, 0), -1)
    else:
        cv2.circle(frame, (cx_ax, cy_ax), 6, (0, 0, 200), -1)


def read_frame(pipe) -> np.ndarray | None:
    try:
        header = pipe.read(4)
        if len(header) < 4:
            return None
        size = struct.unpack("I", header)[0]
        data = b""
        while len(data) < size:
            chunk = pipe.read(size - len(data))
            if not chunk:
                return None
            data += chunk
        return np.array(
            np.frombuffer(data, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3))
        )
    except Exception:
        return None


def run():
    if not os.path.exists(CAMERA_SERVER):
        print(f"ERROR: camera_server.py not found at:\n  {CAMERA_SERVER}")
        sys.exit(1)

    # ── Create window FIRST before any camera/mediapipe init ─────────────────
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, WIDTH, HEIGHT)

    placeholder = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.putText(placeholder, "Starting camera...", (140, 230),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(placeholder, "Please wait", (200, 270),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.imshow(WIN_NAME, placeholder)
    cv2.waitKey(1)

    # ── Start camera server ───────────────────────────────────────────────────
    print(f"Starting camera server ({SYSTEM_PYTHON}) ...")
    proc = subprocess.Popen(
        [SYSTEM_PYTHON, CAMERA_SERVER],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    deadline = time.time() + 15
    ready = False
    while time.time() < deadline:
        line = proc.stderr.readline().decode(errors="replace").strip()
        if line == "CAMERA_READY":
            ready = True
            break
        if line:
            print(f"  [camera] {line}")
        cv2.waitKey(1)

    if not ready:
        print("\nERROR: Camera server did not start in time.")
        proc.terminate()
        cv2.destroyAllWindows()
        sys.exit(1)

    def drain_stderr():
        for _ in proc.stderr:
            pass
    threading.Thread(target=drain_stderr, daemon=True).start()

    print("Camera ready.\n")
    print("Face Detection running  –  nearest face tracked  –  press Q to quit\n")
    print(f"{'Face':<6} {'Count':>6} {'X':>6} {'Y':>6}")
    print("─" * 30)

    pipe = proc.stdout

    with mp_face.FaceDetection(
        model_selection=0,
        min_detection_confidence=MIN_CONFIDENCE
    ) as detector:

        try:
            while True:
                # ── Read frame ────────────────────────────────────────────────
                frame_rgb = read_frame(pipe)
                if frame_rgb is None:
                    print("\nCamera stream ended unexpectedly.")
                    break

                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                h, w = frame_bgr.shape[:2]

                # ── MediaPipe inference (detects ALL faces) ─────────────────────
                results = detector.process(frame_rgb)

                gx, gy        = 0, 0
                face_detected = False
                cx_n = cy_n   = 0.5
                num_faces     = 0

                if results.detections:
                    num_faces = len(results.detections)

                    # ── Draw ALL detected faces (light/grey boxes) ────────────
                    for d in results.detections:
                        bbox = d.location_data.relative_bounding_box
                        x1 = int(bbox.xmin * w)
                        y1 = int(bbox.ymin * h)
                        x2 = int((bbox.xmin + bbox.width)  * w)
                        y2 = int((bbox.ymin + bbox.height) * h)
                        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (120, 120, 120), 1)

                    # ── Pick the NEAREST face (largest bounding box) ───────────
                    nearest = select_nearest_face(results.detections)
                    bbox    = nearest.location_data.relative_bounding_box

                    cx_n = bbox.xmin + bbox.width  / 2
                    cy_n = bbox.ymin + bbox.height / 2
                    gx, gy        = pixel_to_grid(cx_n, cy_n)
                    face_detected = True

                    # Highlight nearest face in GREEN (the tracked one)
                    x1 = int(bbox.xmin * w)
                    y1 = int(bbox.ymin * h)
                    x2 = int((bbox.xmin + bbox.width)  * w)
                    y2 = int((bbox.ymin + bbox.height) * h)
                    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(frame_bgr, "TRACKED", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)

                    # Centre dot + crosshair on tracked face only
                    px, py = int(cx_n * w), int(cy_n * h)
                    cv2.circle(frame_bgr, (px, py), 7, (0, 255, 0), -1)
                    cv2.line(frame_bgr, (px, 0),  (px, h),  (0, 255, 0), 1)
                    cv2.line(frame_bgr, (0,  py), (w,  py), (0, 255, 0), 1)

                # ── Overlay ───────────────────────────────────────────────────
                draw_grid(frame_bgr)
                draw_coordinate_axes(frame_bgr, gx, gy, face_detected)

                label = f"Face ({gx:+d}, {gy:+d})" if face_detected else "No face  (0, 0)"
                color = (0, 255, 0) if face_detected else (0, 0, 220)
                cv2.putText(frame_bgr, label, (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

                if num_faces > 1:
                    cv2.putText(frame_bgr, f"{num_faces} faces detected - tracking nearest",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 200, 255), 1, cv2.LINE_AA)

                cv2.putText(frame_bgr,
                            "16x16 grid  |  centre=(0,0)  |  range=[-100,+100]",
                            (10, h-10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.38, (160, 160, 160), 1, cv2.LINE_AA)

                # ── Display ───────────────────────────────────────────────────
                cv2.imshow(WIN_NAME, frame_bgr)

                # ── Console ───────────────────────────────────────────────────
                tag = "YES" if face_detected else "NO "
                print(f"  {tag}    {num_faces:>5}  {gx:>+5}  {gy:>+5}", end="\r", flush=True)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            pass

    proc.terminate()
    cv2.destroyAllWindows()
    print("\nDone.")


if __name__ == "__main__":
    run()
