"""
SCREEN WRITER — FINAL RELIABLE VERSION
=======================================
Simple gestures, maximum writing quality.

  Index finger up    = WRITE
  Index + Middle up  = MOVE (no ink)
  Three fingers up   = ERASE
  Fist               = PAUSE

Run: python screen_writer_final.py
"""

import cv2
import numpy as np
import mediapipe as mp
import time
import math
import threading
from collections import deque


# ══════════════════════════════════════════════
# 1. DOUBLE MOVING AVERAGE SMOOTHER
#    This is the single biggest improvement.
#    Two passes of averaging = ultra smooth output.
# ══════════════════════════════════════════════
class WritingSmoother:
    """
    Pass 1: Moving average over last N raw points
    Pass 2: Moving average over last N averaged points
    Result: Extremely smooth coordinates with minimal lag
    """
    def __init__(self, window=7):
        self.window = window
        self.raw_history = deque(maxlen=window)
        self.avg_history = deque(maxlen=window)

    def update(self, x, y):
        # Pass 1: Average raw points
        self.raw_history.append((x, y))
        avg1_x = sum(p[0] for p in self.raw_history) / len(self.raw_history)
        avg1_y = sum(p[1] for p in self.raw_history) / len(self.raw_history)

        # Pass 2: Average the averages
        self.avg_history.append((avg1_x, avg1_y))
        avg2_x = sum(p[0] for p in self.avg_history) / len(self.avg_history)
        avg2_y = sum(p[1] for p in self.avg_history) / len(self.avg_history)

        return int(avg2_x), int(avg2_y)

    def reset(self):
        self.raw_history.clear()
        self.avg_history.clear()


# ══════════════════════════════════════════════
# 2. STABLE FINGER POSITION
#    Instead of just fingertip (very noisy),
#    we average TIP + DIP joint = much more stable
# ══════════════════════════════════════════════
def get_stable_finger_pos(landmarks, w, h):
    """
    Get a stable writing position by averaging:
    - Index finger TIP (landmark 8)
    - Index finger DIP (landmark 7)
    This gives a point that's much less jittery than tip alone.
    """
    lm = landmarks.landmark
    tip = lm[8]
    dip = lm[7]

    # Weighted: 70% tip, 30% DIP joint
    x = tip.x * 0.7 + dip.x * 0.3
    y = tip.y * 0.7 + dip.y * 0.3

    return int(x * w), int(y * h)


# ══════════════════════════════════════════════
# 3. SMOOTH CURVE DRAWER
#    Connects points with interpolated curves
#    instead of straight lines
# ══════════════════════════════════════════════
class SmoothDrawer:
    """
    Draws smooth curves between points.
    Also handles speed-based thickness.
    """
    def __init__(self):
        self.points = deque(maxlen=5)
        self.prev_time = None

    def get_thickness(self, x, y, base):
        """Speed-based: slow = thicker, fast = thinner."""
        now = time.time()
        t = base
        if self.prev_time and len(self.points) >= 1:
            px, py = self.points[-1]
            dist = math.hypot(x - px, y - py)
            dt = max(now - self.prev_time, 0.001)
            speed = dist / dt
            factor = np.interp(speed, [0, 150, 500, 1200], [1.4, 1.0, 0.7, 0.5])
            t = max(1, base * factor)
        self.prev_time = now
        return t

    def draw(self, canvas, mask, x, y, color, thickness):
        """Draw smooth segment to canvas."""
        self.points.append((x, y))
        t = max(1, int(round(thickness)))

        if len(self.points) >= 4:
            # Catmull-Rom spline for maximum smoothness
            pts = list(self.points)
            curve = self._catmull_rom(pts[-4], pts[-3], pts[-2], pts[-1], 8)
            for i in range(1, len(curve)):
                cv2.line(canvas, curve[i-1], curve[i], color, t, cv2.LINE_AA)
                cv2.line(mask, curve[i-1], curve[i], 255, t, cv2.LINE_AA)
        elif len(self.points) >= 2:
            p1, p2 = self.points[-2], self.points[-1]
            cv2.line(canvas, p1, p2, color, t, cv2.LINE_AA)
            cv2.line(mask, p1, p2, 255, t, cv2.LINE_AA)

    def _catmull_rom(self, p0, p1, p2, p3, steps):
        result = []
        for i in range(steps + 1):
            t = i / steps
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2*p1[0]) + (-p0[0]+p2[0])*t +
                        (2*p0[0]-5*p1[0]+4*p2[0]-p3[0])*t2 +
                        (-p0[0]+3*p1[0]-3*p2[0]+p3[0])*t3)
            y = 0.5 * ((2*p1[1]) + (-p0[1]+p2[1])*t +
                        (2*p0[1]-5*p1[1]+4*p2[1]-p3[1])*t2 +
                        (-p0[1]+3*p1[1]-3*p2[1]+p3[1])*t3)
            result.append((int(x), int(y)))
        return result

    def reset(self):
        self.points.clear()
        self.prev_time = None


# ══════════════════════════════════════════════
# 4. CANVAS WITH UNDO
# ══════════════════════════════════════════════
class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.layer = np.zeros((h, w, 3), dtype=np.uint8)
        self.mask = np.zeros((h, w), dtype=np.uint8)
        self.snapshots = []     # canvas snapshots for undo
        self.undo_stack = []

    def save_snapshot(self):
        """Save current state for undo."""
        self.snapshots.append((self.layer.copy(), self.mask.copy()))
        self.undo_stack.clear()
        # Keep max 30 undo steps
        if len(self.snapshots) > 30:
            self.snapshots.pop(0)

    def undo(self):
        if self.snapshots:
            self.undo_stack.append((self.layer.copy(), self.mask.copy()))
            self.layer, self.mask = self.snapshots.pop()
            print(f"[Undo] {len(self.snapshots)} steps left")

    def redo(self):
        if self.undo_stack:
            self.snapshots.append((self.layer.copy(), self.mask.copy()))
            self.layer, self.mask = self.undo_stack.pop()
            print("[Redo]")

    def erase(self, x, y, r=25):
        cv2.circle(self.layer, (x, y), r, (0, 0, 0), -1)
        cv2.circle(self.mask, (x, y), r, 0, -1)

    def clear(self):
        self.snapshots.append((self.layer.copy(), self.mask.copy()))
        self.layer[:] = 0
        self.mask[:] = 0
        print("[Cleared]")

    def overlay(self, frame):
        """Fast overlay drawing onto webcam frame."""
        where = self.mask > 0
        frame[where] = self.layer[where]
        return frame

    def save_image(self, frame):
        out = frame.copy()
        self.overlay(out)
        f = f"writing_{int(time.time())}.png"
        cv2.imwrite(f, out)
        print(f"[Saved] {f}")


# ══════════════════════════════════════════════
# 5. THREADED CAMERA
# ══════════════════════════════════════════════
class Camera:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False

        for idx in [0, 1, 2]:
            c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not c.isOpened():
                c = cv2.VideoCapture(idx)
            if c.isOpened():
                c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                for _ in range(10):
                    r, f = c.read()
                    if r and f is not None and f.size > 0:
                        self.cap = c
                        self.frame = f
                        print(f"[Camera {idx}] {f.shape[1]}x{f.shape[0]}")
                        return
                    time.sleep(0.05)
                c.release()
        print("[ERROR] No camera found!")
        exit()

    def start(self):
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            r, f = self.cap.read()
            if r and f is not None:
                with self.lock:
                    self.frame = f

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


# ══════════════════════════════════════════════
# 6. FINGER DETECTION
# ══════════════════════════════════════════════
def fingers_up(landmarks, label):
    lm = landmarks.landmark
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    f = []
    if label == "Right":
        f.append(lm[4].x < lm[3].x)
    else:
        f.append(lm[4].x > lm[3].x)
    for i in range(1, 5):
        f.append(lm[tips[i]].y < lm[pips[i]].y - 0.02)
    return f


def get_gesture(f):
    idx, mid, ring, pinky = f[1], f[2], f[3], f[4]
    if idx and not mid and not ring and not pinky:
        return "WRITE"
    if idx and mid and not ring and not pinky:
        return "MOVE"
    if idx and mid and ring and not pinky:
        return "ERASE"
    if all(f):
        return "OPEN"
    return "OTHER"


class Debouncer:
    def __init__(self, delay=0.07):
        self.cur = "OTHER"
        self.pend = None
        self.since = 0
        self.d = delay

    def update(self, g):
        n = time.time()
        if g == self.cur:
            self.pend = None; return self.cur
        if g != self.pend:
            self.pend = g; self.since = n; return self.cur
        if n - self.since >= self.d:
            self.cur = g; self.pend = None
        return self.cur


# ══════════════════════════════════════════════
# 7. TOOLBAR
# ══════════════════════════════════════════════
class Toolbar:
    def __init__(self, w):
        self.w = w
        self.h = 50
        self.colors = [
            ("White",  (255, 255, 255)),
            ("Yellow", (0, 255, 255)),
            ("Red",    (0, 0, 255)),
            ("Green",  (0, 255, 0)),
            ("Blue",   (255, 100, 0)),
            ("Orange", (0, 165, 255)),
        ]
        self.sizes = [("1px", 1), ("2px", 2), ("3px", 3), ("5px", 5), ("8px", 8)]
        self.ci = 0
        self.si = 2

    def color(self):  return self.colors[self.ci][1]
    def size(self):   return self.sizes[self.si][1]

    def check(self, x, y):
        if y > self.h: return
        half = self.w // 2
        if x < half:
            self.ci = min(x // (half // len(self.colors)), len(self.colors) - 1)
        else:
            self.si = min((x - half) // (half // len(self.sizes)), len(self.sizes) - 1)

    def draw(self, img):
        img[0:self.h, :] = (img[0:self.h, :].astype(np.float32) * 0.25).astype(np.uint8)

        half = self.w // 2
        cw = half // len(self.colors)
        for i, (name, c) in enumerate(self.colors):
            cx = i * cw + cw // 2
            cv2.circle(img, (cx, self.h//2), 13, c, -1, cv2.LINE_AA)
            if i == self.ci:
                cv2.circle(img, (cx, self.h//2), 17, (255,255,255), 2, cv2.LINE_AA)
            cv2.putText(img, name, (cx-18, self.h-3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (160,160,160), 1)

        sw = half // len(self.sizes)
        for i, (name, s) in enumerate(self.sizes):
            cx = half + i * sw + sw // 2
            cv2.circle(img, (cx, self.h//2), s+2, (255,255,255), -1, cv2.LINE_AA)
            if i == self.si:
                cv2.circle(img, (cx, self.h//2), s+7, (0,255,255), 2, cv2.LINE_AA)
            cv2.putText(img, name, (cx-10, self.h-3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (160,160,160), 1)


# ══════════════════════════════════════════════
# 8. MAIN
# ══════════════════════════════════════════════
def main():
    cam = Camera()
    cam.start()

    f0 = cv2.flip(cam.read(), 1)
    H, W = f0.shape[:2]

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        model_complexity=1,
    )

    smoother = WritingSmoother(window=7)
    drawer = SmoothDrawer()
    canvas = Canvas(W, H)
    toolbar = Toolbar(W)
    debouncer = Debouncer(0.07)

    writing = False
    prev = None
    show_hand = True
    show_grid = False
    open_start = None
    MIN_MOVE = 3          # ← Minimum pixels to move before drawing
    fps_q = deque(maxlen=60)

    # ── Smoothing adjustment (user can change with +/-) ──
    smooth_level = 7  # Window size for smoother

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║     ✍️  SCREEN WRITER — FINAL RELIABLE VERSION    ║")
    print("╠══════════════════════════════════════════════════╣")
    print("║                                                  ║")
    print("║  ☝️  Index finger only   → WRITE                  ║")
    print("║  ✌️  Index + Middle      → MOVE / Select toolbar  ║")
    print("║  🤟 Three fingers       → ERASE                  ║")
    print("║  🖐️  Open hand (1 sec)  → CLEAR                  ║")
    print("║                                                  ║")
    print("║  [z] Undo   [y] Redo   [c] Clear                ║")
    print("║  [s] Save   [h] Hand   [g] Grid lines           ║")
    print("║  [+] More smooth  [-] Less smooth                ║")
    print("║  [q] Quit                                        ║")
    print("║                                                  ║")
    print("║  TIP: Write SLOWLY for best results!             ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    while True:
        t0 = time.time()

        frame = cam.read()
        if frame is None: continue
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        gesture = "NONE"
        pen_pos = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for lm, cls in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = cls.classification[0].label

                if show_hand:
                    mp_draw.draw_landmarks(
                        frame, lm, mp_hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec(color=(0,200,0), thickness=1, circle_radius=1),
                        mp_draw.DrawingSpec(color=(180,180,180), thickness=1),
                    )

                fg = fingers_up(lm, label)
                gesture = debouncer.update(get_gesture(fg))

                # ── STABLE finger position (tip + DIP averaged) ──
                raw_x, raw_y = get_stable_finger_pos(lm, W, H)

                # ── DOUBLE SMOOTHING ──
                sx, sy = smoother.update(raw_x, raw_y)
                pen_pos = (sx, sy)

                # ════════════════════════════════
                #  WRITE MODE
                # ════════════════════════════════
                if gesture == "WRITE":
                    open_start = None
                    color = toolbar.color()
                    base_t = toolbar.size()

                    if not writing:
                        writing = True
                        prev = (sx, sy)
                        drawer.reset()
                        canvas.save_snapshot()  # Save state for undo

                    if prev is not None:
                        dist = math.hypot(sx - prev[0], sy - prev[1])

                        # ── MINIMUM DISTANCE GATE ──
                        # Only draw if finger moved enough
                        # This prevents jittery dots when holding still
                        if dist >= MIN_MOVE and dist < 60:
                            thickness = drawer.get_thickness(sx, sy, base_t)
                            drawer.draw(canvas.layer, canvas.mask,
                                        sx, sy, color, thickness)
                            prev = (sx, sy)
                        elif dist >= 60:
                            # Finger jumped — break the stroke
                            drawer.reset()
                            prev = (sx, sy)
                        # If dist < MIN_MOVE: do nothing (finger is still)

                    # Cursor: small dot showing pen position
                    cv2.circle(frame, (sx, sy), base_t + 2,
                               color, -1, cv2.LINE_AA)

                # ════════════════════════════════
                #  MOVE MODE (select toolbar)
                # ════════════════════════════════
                elif gesture == "MOVE":
                    open_start = None
                    if writing:
                        writing = False
                    prev = None
                    drawer.reset()
                    smoother.reset()

                    toolbar.check(sx, sy)

                    # Crosshair cursor
                    cv2.drawMarker(frame, (sx, sy), (200,200,200),
                                   cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

                # ════════════════════════════════
                #  ERASE MODE
                # ════════════════════════════════
                elif gesture == "ERASE":
                    open_start = None
                    if writing:
                        writing = False
                    prev = None
                    drawer.reset()
                    smoother.reset()

                    canvas.erase(sx, sy, 25)
                    cv2.circle(frame, (sx, sy), 25, (0,0,255), 2, cv2.LINE_AA)

                # ════════════════════════════════
                #  OPEN HAND = CLEAR (hold 1 sec)
                # ════════════════════════════════
                elif gesture == "OPEN":
                    if writing: writing = False
                    prev = None
                    drawer.reset()
                    smoother.reset()

                    if open_start is None:
                        open_start = time.time()
                    else:
                        held = time.time() - open_start
                        if held >= 1.0:
                            canvas.clear()
                            open_start = None
                        else:
                            pct = int(held / 1.0 * 100)
                            cv2.putText(frame, f"CLEARING... {pct}%",
                                        (W//2 - 100, H//2),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                        (0,0,255), 2, cv2.LINE_AA)

                # ════════════════════════════════
                #  OTHER / FIST = PAUSE
                # ════════════════════════════════
                else:
                    open_start = None
                    if writing: writing = False
                    prev = None
                    drawer.reset()
                    smoother.reset()

        else:
            # No hand
            open_start = None
            if writing: writing = False
            prev = None
            drawer.reset()
            smoother.reset()

        # ── Grid lines ──
        if show_grid:
            for y in range(80, H - 40, 40):
                cv2.line(frame, (0, y), (W, y), (50,50,50), 1, cv2.LINE_AA)
            cv2.line(frame, (W//2, 50), (W//2, H-40), (40,40,60), 1, cv2.LINE_AA)

        # ── Overlay drawing ──
        display = canvas.overlay(frame)

        # ── Toolbar ──
        toolbar.draw(display)

        # ── Status ──
        fps_q.append(1.0 / max(time.time() - t0, 0.001))
        fps = sum(fps_q) / len(fps_q)

        status = {
            "WRITE": ("WRITING", (0,255,0)),
            "MOVE":  ("MOVE",    (0,255,255)),
            "ERASE": ("ERASING", (0,0,255)),
            "OPEN":  ("CLEARING",(0,100,255)),
            "NONE":  ("NO HAND", (100,100,255)),
        }.get(gesture, ("PAUSED", (150,150,150)))

        info = f"{status[0]} | Smooth:{smooth_level} | FPS:{fps:.0f}"
        cv2.putText(display, info, (10, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, status[1], 1, cv2.LINE_AA)

        cv2.imshow("Screen Writer", display)

        # ── Keys ──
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
            canvas.save_image(frame)
        elif key == ord("h"):
            show_hand = not show_hand
        elif key == ord("g"):
            show_grid = not show_grid
        elif key in (ord("+"), ord("=")):
            smooth_level = min(15, smooth_level + 1)
            smoother = WritingSmoother(window=smooth_level)
            print(f"[Smoothing: {smooth_level}] (more smooth)")
        elif key == ord("-"):
            smooth_level = max(2, smooth_level - 1)
            smoother = WritingSmoother(window=smooth_level)
            print(f"[Smoothing: {smooth_level}] (more responsive)")

    cam.stop()
    hands.close()
    cv2.destroyAllWindows()
    print("\nDone!")


if __name__ == "__main__":
    main()