"""
SCREEN WRITER — CLEAN HANDWRITING EDITION
Smooth, controlled writing like a real pen.
Run: python screen_writer_clean.py
"""

import cv2
import numpy as np
import mediapipe as mp
import time
import math
import threading
from collections import deque


# ══════════════════════════════════════════════════════
# 1. KALMAN FILTER — The secret to smooth writing
#    Predicts where your finger SHOULD be, removes tremor
# ══════════════════════════════════════════════════════
class KalmanSmoother:
    """
    Kalman filter for 2D point tracking.
    This is what makes handwriting smooth and controlled.

    Unlike simple averaging (which adds delay), Kalman filter
    PREDICTS the next position, so it's both smooth AND responsive.
    """
    def __init__(self):
        # 4 state variables: x, y, velocity_x, velocity_y
        self.kalman = cv2.KalmanFilter(4, 2)

        # Measurement matrix (we measure x, y)
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], np.float32)

        # Transition matrix (position + velocity model)
        self.kalman.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], np.float32)

        # ── These values control smoothness vs responsiveness ──
        # Lower process noise = smoother but slower response
        self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

        # Lower measurement noise = trusts raw input more (less smooth)
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 5

        self.initialized = False

    def update(self, x, y):
        measurement = np.array([[np.float32(x)], [np.float32(y)]])

        if not self.initialized:
            self.kalman.statePre = np.array(
                [[x], [y], [0], [0]], dtype=np.float32
            )
            self.kalman.statePost = np.array(
                [[x], [y], [0], [0]], dtype=np.float32
            )
            self.initialized = True
            return int(x), int(y)

        self.kalman.predict()
        corrected = self.kalman.correct(measurement)
        return int(corrected[0][0]), int(corrected[1][0])

    def predict_next(self):
        """Get predicted next position (useful for ultra-smooth drawing)."""
        if not self.initialized:
            return None
        predicted = self.kalman.predict()
        return int(predicted[0][0]), int(predicted[1][0])

    def reset(self):
        self.__init__()


# ══════════════════════════════════════════════════════
# 2. BEZIER CURVE DRAWING — Smooth curves, not jagged lines
# ══════════════════════════════════════════════════════
class SmoothInk:
    """
    Instead of connecting dots with straight lines,
    this draws smooth Bezier curves through your points.
    Result: handwriting looks natural and clean.
    """
    def __init__(self):
        self.points = deque(maxlen=4)  # Last 4 points for curve fitting
        self.prev_time = None
        self.min_thickness = 1
        self.max_thickness = 4

    def add_point(self, x, y):
        self.points.append((x, y))

    def get_speed_thickness(self, x, y):
        """Pen pressure simulation: slow = thick, fast = thin."""
        now = time.time()
        thickness = 2.5

        if self.prev_time and len(self.points) >= 2:
            p = self.points[-2]
            dist = math.hypot(x - p[0], y - p[1])
            dt = max(now - self.prev_time, 0.001)
            speed = dist / dt

            # Map speed to thickness
            thickness = np.interp(
                speed,
                [0, 100, 400, 1000],
                [self.max_thickness, self.max_thickness - 0.5,
                 self.min_thickness + 0.5, self.min_thickness]
            )

        self.prev_time = now
        return max(self.min_thickness, min(self.max_thickness, thickness))

    def draw_smooth_segment(self, canvas, mask, color, thickness):
        """
        Draw a smooth curve through the last few points
        using Catmull-Rom → Bezier interpolation.
        """
        if len(self.points) < 2:
            return

        pts = list(self.points)
        p0 = pts[-2]
        p1 = pts[-1]

        if len(pts) >= 4:
            # Catmull-Rom spline interpolation for extra smoothness
            curve_pts = self._catmull_rom(pts[-4], pts[-3], pts[-2], pts[-1], 8)
            for i in range(1, len(curve_pts)):
                t = max(1, int(round(thickness)))
                cv2.line(canvas, curve_pts[i - 1], curve_pts[i], color, t, cv2.LINE_AA)
                cv2.line(mask, curve_pts[i - 1], curve_pts[i], 255, t, cv2.LINE_AA)
        elif len(pts) >= 3:
            # Quadratic bezier
            curve_pts = self._quadratic_bezier(pts[-3], pts[-2], pts[-1], 6)
            for i in range(1, len(curve_pts)):
                t = max(1, int(round(thickness)))
                cv2.line(canvas, curve_pts[i - 1], curve_pts[i], color, t, cv2.LINE_AA)
                cv2.line(mask, curve_pts[i - 1], curve_pts[i], 255, t, cv2.LINE_AA)
        else:
            # Just two points — straight line
            t = max(1, int(round(thickness)))
            cv2.line(canvas, p0, p1, color, t, cv2.LINE_AA)
            cv2.line(mask, p0, p1, 255, t, cv2.LINE_AA)

    def _catmull_rom(self, p0, p1, p2, p3, steps):
        """Catmull-Rom spline: passes through all control points smoothly."""
        points = []
        for i in range(steps + 1):
            t = i / steps
            t2 = t * t
            t3 = t2 * t

            x = 0.5 * (
                (2 * p1[0]) +
                (-p0[0] + p2[0]) * t +
                (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1]) +
                (-p0[1] + p2[1]) * t +
                (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            points.append((int(x), int(y)))
        return points

    def _quadratic_bezier(self, p0, p1, p2, steps):
        """Quadratic Bezier curve through 3 points."""
        points = []
        for i in range(steps + 1):
            t = i / steps
            x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
            y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
            points.append((int(x), int(y)))
        return points

    def reset(self):
        self.points.clear()
        self.prev_time = None


# ══════════════════════════════════════════════════════
# 3. DEAD ZONE — Ignores tiny unintentional movements
# ══════════════════════════════════════════════════════
class DeadZone:
    """
    Only moves the pen if finger moves more than a threshold.
    Prevents jitter when trying to hold finger still (e.g., drawing a dot).
    """
    def __init__(self, radius=4):
        self.radius = radius
        self.last_x = None
        self.last_y = None

    def filter(self, x, y):
        if self.last_x is None:
            self.last_x, self.last_y = x, y
            return x, y, True  # moved = True

        dist = math.hypot(x - self.last_x, y - self.last_y)
        if dist < self.radius:
            return self.last_x, self.last_y, False  # NOT moved (in dead zone)

        self.last_x, self.last_y = x, y
        return x, y, True  # moved

    def reset(self):
        self.last_x = self.last_y = None


# ══════════════════════════════════════════════════════
# 4. THREADED CAMERA
# ══════════════════════════════════════════════════════
class CameraThread:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.ret = False
        self.running = False
        self.lock = threading.Lock()
        self._setup()

    def _setup(self):
        for idx in [0, 1, 2]:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                for _ in range(5):
                    r, f = cap.read()
                    if r and f is not None and f.size > 0:
                        self.cap = cap
                        self.frame = f
                        self.ret = True
                        print(f"[OK] Camera {idx}")
                        return
                    time.sleep(0.05)
                cap.release()
        print("[ERROR] No camera!")
        exit()

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            r, f = self.cap.read()
            if r and f is not None:
                with self.lock:
                    self.ret, self.frame = True, f

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


# ══════════════════════════════════════════════════════
# 5. THREADED HAND PROCESSOR
# ══════════════════════════════════════════════════════
class HandProcessor:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=0,
        )
        self.result = None
        self.lock = threading.Lock()
        self.input_frame = None
        self.event = threading.Event()
        self.running = False

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, frame):
        with self.lock:
            h, w = frame.shape[:2]
            self.input_frame = cv2.resize(frame, (w // 2, h // 2))
        self.event.set()

    def _loop(self):
        while self.running:
            self.event.wait(0.1)
            self.event.clear()
            with self.lock:
                f = self.input_frame
            if f is None:
                continue
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            r = self.hands.process(rgb)
            with self.lock:
                self.result = r

    def get(self):
        with self.lock:
            return self.result

    def draw_hand(self, frame, lm):
        self.mp_draw.draw_landmarks(
            frame, lm, self.mp_hands.HAND_CONNECTIONS,
            self.mp_draw.DrawingSpec(color=(0, 200, 0), thickness=1, circle_radius=1),
            self.mp_draw.DrawingSpec(color=(200, 200, 200), thickness=1),
        )

    def stop(self):
        self.running = False
        self.event.set()
        time.sleep(0.1)
        self.hands.close()


# ══════════════════════════════════════════════════════
# 6. CANVAS with stroke history
# ══════════════════════════════════════════════════════
class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
        self.mask = np.zeros((h, w), dtype=np.uint8)
        self.strokes = []
        self.undo_stack = []
        # Each stroke = list of (canvas_snapshot_diff)
        # For undo we just rebuild
        self.stroke_data = []  # raw point data for rebuild
        self.current_data = []

    def draw_line(self, x1, y1, x2, y2, color, thickness):
        t = max(1, int(round(thickness)))
        cv2.line(self.canvas, (x1, y1), (x2, y2), color, t, cv2.LINE_AA)
        cv2.line(self.mask, (x1, y1), (x2, y2), 255, t, cv2.LINE_AA)
        self.current_data.append((x1, y1, x2, y2, color, t))

    def end_stroke(self):
        if self.current_data:
            self.stroke_data.append(list(self.current_data))
            self.current_data = []
            self.undo_stack.clear()

    def erase_at(self, x, y, r=25):
        cv2.circle(self.canvas, (x, y), r, (0, 0, 0), -1)
        cv2.circle(self.mask, (x, y), r, 0, -1)

    def undo(self):
        if self.stroke_data:
            self.undo_stack.append(self.stroke_data.pop())
            self._rebuild()

    def redo(self):
        if self.undo_stack:
            self.stroke_data.append(self.undo_stack.pop())
            self._rebuild()

    def clear(self):
        self.stroke_data.clear()
        self.current_data.clear()
        self.undo_stack.clear()
        self.canvas[:] = 0
        self.mask[:] = 0

    def _rebuild(self):
        self.canvas[:] = 0
        self.mask[:] = 0
        for stroke in self.stroke_data:
            for (x1, y1, x2, y2, color, t) in stroke:
                cv2.line(self.canvas, (x1, y1), (x2, y2), color, t, cv2.LINE_AA)
                cv2.line(self.mask, (x1, y1), (x2, y2), 255, t, cv2.LINE_AA)

    def overlay(self, frame):
        mask_bool = self.mask > 0
        mask_3ch = np.stack([mask_bool] * 3, axis=-1)
        np.copyto(frame, self.canvas, where=mask_3ch)
        return frame

    def save(self, frame):
        out = frame.copy()
        self.overlay(out)
        f = f"screen_{int(time.time())}.png"
        cv2.imwrite(f, out)
        print(f"[Saved] {f}")


# ══════════════════════════════════════════════════════
# 7. FINGER DETECTION & GESTURES
# ══════════════════════════════════════════════════════
def fingers_up(lm, label):
    l = lm.landmark
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    f = []
    if label == "Right":
        f.append(l[tips[0]].x < l[pips[0]].x)
    else:
        f.append(l[tips[0]].x > l[pips[0]].x)
    for i in range(1, 5):
        f.append(l[tips[i]].y < l[pips[i]].y - 0.02)
    return f


def get_gesture(f):
    if f[1] and not f[2] and not f[3] and not f[4]:
        return "WRITE"
    elif f[1] and f[2] and not f[3] and not f[4]:
        return "MOVE"
    elif f[1] and f[2] and f[3] and not f[4]:
        return "ERASE"
    elif all(f):
        return "OPEN"
    return "OTHER"


class Debouncer:
    def __init__(self, delay=0.06):
        self.cur = "OTHER"
        self.pend = None
        self.since = 0
        self.delay = delay

    def update(self, g):
        now = time.time()
        if g == self.cur:
            self.pend = None
            return self.cur
        if g != self.pend:
            self.pend = g
            self.since = now
            return self.cur
        if now - self.since >= self.delay:
            self.cur = g
            self.pend = None
        return self.cur


# ══════════════════════════════════════════════════════
# 8. TOOLBAR
# ══════════════════════════════════════════════════════
class Toolbar:
    def __init__(self, w):
        self.w = w
        self.h = 45
        self.colors = [
            ("W", (255, 255, 255)),
            ("Y", (0, 255, 255)),
            ("R", (0, 0, 255)),
            ("G", (0, 255, 0)),
            ("B", (255, 100, 0)),
        ]
        self.thick = [("S", 2), ("M", 3), ("L", 5), ("XL", 8)]
        self.ci = 0
        self.ti = 1

    def color(self):
        return self.colors[self.ci][1]

    def thickness(self):
        return self.thick[self.ti][1]

    def check(self, x, y):
        if y > self.h:
            return
        cw = (self.w // 2) // len(self.colors)
        if x < self.w // 2:
            self.ci = min(x // cw, len(self.colors) - 1)
        else:
            tw = (self.w // 2) // len(self.thick)
            self.ti = min((x - self.w // 2) // tw, len(self.thick) - 1)

    def draw(self, frame):
        roi = frame[0:self.h, 0:self.w]
        frame[0:self.h, 0:self.w] = (roi * 0.3).astype(np.uint8)

        cw = (self.w // 2) // len(self.colors)
        for i, (name, c) in enumerate(self.colors):
            cx = i * cw + cw // 2
            cv2.circle(frame, (cx, self.h // 2), 13, c, -1, cv2.LINE_AA)
            if i == self.ci:
                cv2.circle(frame, (cx, self.h // 2), 17, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, name, (cx - 5, self.h - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1)

        tw = (self.w // 2) // len(self.thick)
        for i, (name, t) in enumerate(self.thick):
            cx = self.w // 2 + i * tw + tw // 2
            cv2.circle(frame, (cx, self.h // 2), t + 1, (255, 255, 255), -1, cv2.LINE_AA)
            if i == self.ti:
                cv2.circle(frame, (cx, self.h // 2), t + 5, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, name, (cx - 5, self.h - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1)


# ══════════════════════════════════════════════════════
# 9. MAIN
# ══════════════════════════════════════════════════════
def main():
    print("[Starting camera...]")
    cam = CameraThread()
    cam.start()

    _, first = cam.read()
    first = cv2.flip(first, 1)
    H, W = first.shape[:2]
    print(f"[OK] {W}x{H}")

    print("[Starting hand detection...]")
    hand = HandProcessor()
    hand.start()

    # ── The key components for clean writing ──
    kalman = KalmanSmoother()    # Removes tremor, predicts position
    ink = SmoothInk()            # Bezier curve drawing
    deadzone = DeadZone(radius=3)  # Ignores micro-movements
    canvas = Canvas(W, H)
    toolbar = Toolbar(W)
    debouncer = Debouncer(0.06)

    writing = False
    prev = None
    show_hand = True
    open_start = None
    fps_q = deque(maxlen=60)

    print()
    print("╔═════════════════════════════════════════════╗")
    print("║    ✍️  SCREEN WRITER — CLEAN HANDWRITING     ║")
    print("╠═════════════════════════════════════════════╣")
    print("║  ☝️  Index       → WRITE (smooth ink)        ║")
    print("║  ✌️  Two fingers → MOVE / Select toolbar     ║")
    print("║  🤟 Three       → ERASE                     ║")
    print("║  🖐️  Open 1sec  → CLEAR                     ║")
    print("║  [z]Undo [y]Redo [c]Clear [s]Save [q]Quit  ║")
    print("╚═════════════════════════════════════════════╝\n")

    while True:
        t0 = time.time()

        ret, frame = cam.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        hand.submit(frame)
        results = hand.get()

        gesture = "NONE"

        if results and results.multi_hand_landmarks and results.multi_handedness:
            for lm, cls in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = cls.classification[0].label
                if show_hand:
                    hand.draw_hand(frame, lm)

                fg = fingers_up(lm, label)
                gesture = debouncer.update(get_gesture(fg))

                tip = lm.landmark[8]
                rx, ry = int(tip.x * W), int(tip.y * H)

                # ── STEP 1: Kalman filter (removes tremor) ──
                kx, ky = kalman.update(rx, ry)

                # ── STEP 2: Dead zone (ignores micro movements) ──
                dx, dy, moved = deadzone.filter(kx, ky)

                # ── WRITE ──
                if gesture == "WRITE":
                    open_start = None
                    color = toolbar.color()
                    base_thick = toolbar.thickness()

                    # ── STEP 3: Speed-based thickness ──
                    thickness = ink.get_speed_thickness(dx, dy)
                    # Blend with toolbar thickness
                    thickness = base_thick * 0.5 + thickness * 0.5

                    if not writing:
                        writing = True
                        prev = (dx, dy)
                        ink.reset()
                        ink.add_point(dx, dy)

                    if moved and prev is not None:
                        dist = math.hypot(dx - prev[0], dy - prev[1])
                        if dist < 60:
                            # ── STEP 4: Add to Bezier curve engine ──
                            ink.add_point(dx, dy)

                            # ── STEP 5: Draw smooth curve segment ──
                            ink.draw_smooth_segment(
                                canvas.canvas, canvas.mask, color, thickness
                            )
                            canvas.current_data.append(
                                (prev[0], prev[1], dx, dy, color, max(1, int(round(thickness))))
                            )
                        else:
                            # Finger jumped too far — break stroke
                            canvas.end_stroke()
                            ink.reset()
                            ink.add_point(dx, dy)

                    prev = (dx, dy)

                    # Pen cursor (tiny dot)
                    cv2.circle(frame, (dx, dy), max(2, int(thickness)),
                               color, -1, cv2.LINE_AA)

                # ── MOVE ──
                elif gesture == "MOVE":
                    open_start = None
                    if writing:
                        canvas.end_stroke()
                        writing = False
                    toolbar.check(dx, dy)
                    prev = None
                    kalman.reset()
                    deadzone.reset()
                    ink.reset()
                    # Crosshair
                    cv2.drawMarker(frame, (dx, dy), (200, 200, 200),
                                   cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

                # ── ERASE ──
                elif gesture == "ERASE":
                    open_start = None
                    if writing:
                        canvas.end_stroke()
                        writing = False
                    canvas.erase_at(dx, dy, 25)
                    prev = None
                    kalman.reset()
                    deadzone.reset()
                    ink.reset()
                    cv2.circle(frame, (dx, dy), 25, (0, 0, 255), 2, cv2.LINE_AA)

                # ── OPEN = CLEAR ──
                elif gesture == "OPEN":
                    if writing:
                        canvas.end_stroke()
                        writing = False
                    prev = None
                    kalman.reset()
                    deadzone.reset()
                    ink.reset()
                    if open_start is None:
                        open_start = time.time()
                    elif time.time() - open_start >= 1.0:
                        canvas.clear()
                        open_start = None

                # ── OTHER ──
                else:
                    open_start = None
                    if writing:
                        canvas.end_stroke()
                        writing = False
                    prev = None
                    kalman.reset()
                    deadzone.reset()
                    ink.reset()
        else:
            open_start = None
            if writing:
                canvas.end_stroke()
                writing = False
            prev = None
            kalman.reset()
            deadzone.reset()
            ink.reset()

        # ── Display ──
        display = canvas.overlay(frame)
        toolbar.draw(display)

        # FPS
        fps_q.append(1.0 / max(time.time() - t0, 0.001))
        fps = sum(fps_q) / len(fps_q)

        g_col = {"WRITE": (0, 255, 0), "MOVE": (0, 255, 255),
                 "ERASE": (0, 0, 255)}.get(gesture, (150, 150, 150))
        cv2.putText(display, f"{gesture} | FPS:{fps:.0f}",
                    (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    g_col, 1, cv2.LINE_AA)

        cv2.imshow("Screen Writer", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas.clear()
        elif key == ord("z"):
            canvas.undo()
        elif key == ord("y"):
            canvas.redo()
        elif key == ord("s"):
            canvas.save(frame)
        elif key == ord("h"):
            show_hand = not show_hand

    cam.stop()
    hand.stop()
    cv2.destroyAllWindows()
    print("\n✍️ Done!")


if __name__ == "__main__":
    main()