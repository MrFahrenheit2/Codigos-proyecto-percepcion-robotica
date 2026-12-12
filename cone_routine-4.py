#!/usr/bin/env python3
"""Cone routine for the myCobot 280: the same 9 camera views as the simulation.

The simulation uses a centre view (v0_C) and a ring of 8 views around it (radius 0.15 m), looking at the same
spot: left, up-left, up, up-right, right, down-right, down, down-left. The camera positions form a circle and the
viewing directions form a cone. This script runs that routine on the real arm.

  Centre view v0_C  ->  ring v1_L -> v2_UL -> v3_U -> v4_UR -> v5_R -> v6_DR -> v7_D -> v8_DL  ->  back

Two modes:
  --mode stop    go to each of the 9 views, wait, go on (like the simulation, one view at a time)
  --mode smooth  one continuous pass: C -> L, then a smooth circle through the 8 ring views (--laps times),
                 then L -> C. Constant speed (--deg-per-s) with a gentle start and stop.

You need the 9 joint poses in a YAML file (degrees, J1..J6). Record them ONCE with:
  python3 move_arm_views.py --joints joints_taught.yaml --teach --port /dev/ttyACM0

Examples:
  python3 cone_routine.py --joints joints_taught.yaml --dry-run                   (no arm, only checks the path)
  python3 cone_routine.py --joints joints_taught.yaml --mode stop --speed 15      (real arm, slow)
  python3 cone_routine.py --joints joints_taught.yaml --mode smooth --deg-per-s 4 --laps 1
  python3 cone_routine.py --joints joints_corrected.yaml --mode stop --camera 0 --frames 3 --out captures/run1
  python3 cone_routine.py --joints joints_corrected1.yaml --points 16 --mode stop --camera 2 --out captures/run16

Always: hand near the power switch, space around the arm clear, start slow. Ctrl+C stops the arm.
It was tested without hardware (--dry-run) only.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import yaml

LIMITS = np.array([165, 165, 165, 165, 165, 179], float)       # degrees, J1..J6
CENTER = "v0_C"
RING = ["v1_L", "v2_UL", "v3_U", "v4_UR", "v5_R", "v6_DR", "v7_D", "v8_DL"]


# ----------------------------------------------------------------------------- poses
def load_poses(path, limits):
    with open(path) as f:
        data = yaml.safe_load(f)
    joints = data.get("joints_deg", data)
    need = [CENTER] + RING
    missing = [n for n in need if n not in joints or not joints[n]]
    if missing:
        sys.exit("These views are missing in %s: %s" % (path, missing))
    poses = {n: np.array(joints[n], float) for n in need}
    for n, q in poses.items():
        if q.shape != (6,):
            sys.exit("%s: expected 6 angles, got %s" % (n, q.tolist()))
        if np.any(np.abs(q) > limits):
            sys.exit("%s: a joint is beyond its limit %s: %s (use --limits if the arm really reaches it)" % (n, limits.tolist(), q.tolist()))
    return poses


def resample_ring(poses, n):
    """Replace the 8 taught ring views by n equally spaced ones around the same ring (smooth closed curve through the 8).
    The centre view v0_C is kept. New views are called p00 ... p(n-1); p00 is v1_L. Returns (poses, names)."""
    ring = np.array([poses[r] for r in RING])                       # 8 x 6, in order around the ring
    m = len(ring)
    closed = np.vstack([ring, ring[0]])
    t_old = np.arange(m + 1, dtype=float)
    t_new = np.arange(n) * (m / float(n))
    try:
        from scipy.interpolate import CubicSpline
        new = CubicSpline(t_old, closed, bc_type="periodic")(t_new)
    except Exception:                                                # no scipy: straight segments between the taught views
        new = np.column_stack([np.interp(t_new, t_old, closed[:, j]) for j in range(6)])
    names = ["p%02d" % k for k in range(n)]
    out = {CENTER: poses[CENTER]}
    out.update({nm: new[k] for k, nm in enumerate(names)})
    return out, names


# ----------------------------------------------------------------------------- arm
class FakeArm:
    """Dry run: no hardware; moves are instant."""
    def __init__(self):
        self.q = [0.0] * 6

    def get_angles(self):
        return list(self.q)

    def send_angles(self, q, speed):
        self.q = list(q)

    def is_moving(self):
        return 0

    def stop(self):
        pass

    def power_on(self):
        pass


def connect(a):
    if a.dry_run:
        return FakeArm()
    try:
        from pymycobot import MyCobot280 as MyCobot        # newer library
    except ImportError:
        from pymycobot.mycobot import MyCobot              # 3.3.4
    mc = MyCobot(a.port, a.baud)
    mc.power_on()
    time.sleep(2)
    return mc


def wait_still(mc, timeout=25.0):
    time.sleep(0.5)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if mc.is_moving() in (0, False):
            return True
        time.sleep(0.1)
    print("  warning: the arm is still moving after %.0f s" % timeout)
    return False


# ----------------------------------------------------------------------------- camera (optional)
class Camera:
    """USB camera through OpenCV. Saves lossless PNG files."""
    def __init__(self, index, out, width=None, height=None, warmup=8, rotate=0):
        import cv2
        self.cv2, self.out = cv2, out
        self.rot = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate]
        os.makedirs(out, exist_ok=True)
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            sys.exit("Camera %s could not be opened. Run camera_check.py to find the right index." % index)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup):                                   # let exposure / white balance settle
            self.cap.read()

    def grab(self, tag, discard=3):
        for _ in range(discard):                                  # drop old frames still in the camera buffer
            self.cap.read()
        ok, frame = self.cap.read()
        if not ok:
            print("  warning: could not read a frame for %s" % tag)
            return ""
        if self.rot is not None:                                  # e.g. 180 when the camera is mounted upside down
            frame = self.cv2.rotate(frame, self.rot)
        path = os.path.join(self.out, tag + ".png")
        self.cv2.imwrite(path, frame)
        return path


class FakeCamera:
    def __init__(self, out):
        self.out = out
        os.makedirs(out, exist_ok=True)

    def grab(self, tag, discard=3):
        return os.path.join(self.out, tag + ".png")               # dry run: no file is written


# ----------------------------------------------------------------------------- stop mode
def run_stop(mc, poses, a, cam=None):
    order = [CENTER] + RING + [CENTER]
    rows = []
    t0 = time.time()
    for lap in range(a.laps):
        for i, n in enumerate(order):
            print("[lap %d] -> %s" % (lap + 1, n))
            mc.send_angles(poses[n].tolist(), a.speed)
            wait_still(mc)
            time.sleep(a.dwell)
            if cam and i < len(order) - 1:                           # the last entry is only the return to the centre
                meas = mc.get_angles() or [float("nan")] * 6
                for k in range(a.frames):
                    img = cam.grab("lap%d_%s_%d" % (lap + 1, n, k), discard=a.discard)
                    rows.append([lap + 1, n, k, "%.2f" % (time.time() - t0)] + ["%.2f" % x for x in meas] + [img])
                print("   %d picture(s) saved" % a.frames)
    if cam:
        path = os.path.join(a.out, "manifest.csv")
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["lap", "view", "frame", "t_s"] + ["meas_j%d" % j for j in range(1, 7)] + ["image"])
            wr.writerows(rows)
        print("Pictures and manifest.csv are in %s (%d images)" % (a.out, len(rows)))


# ----------------------------------------------------------------------------- smooth mode
def ring_curve(poses, laps, step_deg=0.5):
    """Dense list of joint vectors: C -> L, ring (closed, smooth) x laps, L -> C."""
    ring = np.array([poses[n] for n in RING] + [poses[RING[0]]])           # closed: last = first
    chord = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(ring, axis=0)), axis=1))]
    try:
        from scipy.interpolate import CubicSpline
        spline = CubicSpline(chord, ring, bc_type="periodic")
        n = max(int(chord[-1] / step_deg), 16)
        one = spline(np.linspace(0.0, chord[-1], n + 1))
    except Exception:                                                      # no scipy: straight segments
        one = ring
    seg_in = _line(poses[CENTER], poses[RING[0]], step_deg)
    seg_out = _line(poses[RING[0]], poses[CENTER], step_deg)
    pts = [seg_in]
    for _ in range(laps):
        pts.append(one[1:])
    pts.append(seg_out[1:])
    return np.vstack(pts)


def _line(p, q, step_deg):
    n = max(int(np.max(np.abs(q - p)) / step_deg), 1)
    return np.array([p + (q - p) * k / n for k in range(n + 1)])


class Trapezoid:
    """Distance after t seconds: accelerate (acc deg/s^2), cruise at w deg/s, brake."""
    def __init__(self, total, w, acc):
        t_acc = w / acc
        if total < w * t_acc:                                              # too short to reach w
            t_acc = (total / acc) ** 0.5
            w = acc * t_acc
        self.total, self.w, self.acc, self.t_acc = total, w, acc, t_acc
        self.d_acc = 0.5 * acc * t_acc ** 2
        self.t_cruise = (total - 2 * self.d_acc) / w
        self.T = 2 * t_acc + self.t_cruise

    def dist(self, t):
        if t <= self.t_acc:
            return 0.5 * self.acc * t ** 2
        if t <= self.t_acc + self.t_cruise:
            return self.d_acc + self.w * (t - self.t_acc)
        if t <= self.T:
            return self.total - 0.5 * self.acc * (self.T - t) ** 2
        return self.total


def position_at(pts, cum, d):
    d = min(max(d, 0.0), cum[-1])
    i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(pts) - 2)
    seg = cum[i + 1] - cum[i]
    s = 0.0 if seg < 1e-9 else (d - cum[i]) / seg
    return pts[i] + s * (pts[i + 1] - pts[i])


def run_smooth(mc, poses, a, cam=None):
    pts = ring_curve(poses, a.laps)
    if np.any(np.abs(pts) > np.array(a.limits, float) + 1e-6):
        sys.exit("The smooth path goes beyond a joint limit. Re-teach the ring views or use --mode stop.")
    steps = np.max(np.abs(np.diff(pts, axis=0)), axis=1)
    cum = np.r_[0.0, np.cumsum(steps)]
    tp = Trapezoid(cum[-1], a.deg_per_s, a.accel)
    print("Path: %.0f deg of joint motion, about %.0f s at %.1f deg/s." % (cum[-1], tp.T, tp.w))
    mc.send_angles(pts[0].tolist(), a.speed)                               # go to the start pose first
    wait_still(mc)
    time.sleep(a.dwell)
    dt = 1.0 / a.rate
    with open(a.log, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["step", "t_cmd_s", "t_read_s"] + ["cmd_j%d" % j for j in range(1, 7)]
                    + ["meas_j%d" % j for j in range(1, 7)] + ["image"])
        t0, k = time.time(), 0
        while True:
            t = time.time() - t0
            if t > tp.T:
                break
            q = position_at(pts, cum, tp.dist(t))
            mc.send_angles(q.tolist(), a.track_speed)
            meas = mc.get_angles() or [float("nan")] * 6
            img = cam.grab("sweep_%04d" % k, discard=0) if cam and k % a.capture_every == 0 else ""
            wr.writerow([k, "%.3f" % t, "%.3f" % (time.time() - t0)]
                        + ["%.2f" % x for x in q] + ["%.2f" % x for x in meas] + [img])
            k += 1
            time.sleep(max(0.0, t0 + k * dt - time.time()))
    mc.send_angles(pts[-1].tolist(), a.speed)
    wait_still(mc)
    print("Done: %d steps logged in %s" % (k, a.log))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joints", required=True, help="YAML with joints_deg for v0_C ... v8_DL")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--mode", choices=["stop", "smooth"], default="stop")
    ap.add_argument("--speed", type=int, default=15, help="controller speed (1-50) for point-to-point moves")
    ap.add_argument("--dwell", type=float, default=2.0, help="seconds to wait at each view (stop) / at the start (smooth)")
    ap.add_argument("--laps", type=int, default=1, help="stop: times through the 9 views; smooth: times around the ring")
    ap.add_argument("--deg-per-s", type=float, default=4.0, help="smooth: cruise speed of the fastest joint, deg/s")
    ap.add_argument("--accel", type=float, default=8.0, help="smooth: acceleration, deg/s^2")
    ap.add_argument("--rate", type=float, default=10.0, help="smooth: commands per second")
    ap.add_argument("--track-speed", type=int, default=30, help="smooth: controller speed (1-50) while tracking")
    ap.add_argument("--log", default="cone_log.csv", help="smooth: log of commanded and measured angles")
    ap.add_argument("--limits", type=float, nargs=6, metavar="L", default=list(LIMITS),
                    help="joint limits in deg (default 165 165 165 165 165 179); raise one only if the arm really reaches it")
    ap.add_argument("--points", type=int, default=8,
                    help="number of equally spaced views around the ring (default 8 = the taught ones; e.g. 16)")
    ap.add_argument("--camera", type=int, default=None, help="USB camera index (see camera_check.py). Without it no pictures are taken")
    ap.add_argument("--frames", type=int, default=3, help="stop mode: pictures per view")
    ap.add_argument("--discard", type=int, default=3, help="frames thrown away before each picture (camera buffer)")
    ap.add_argument("--capture-every", type=int, default=5, help="smooth mode: a picture every N commands")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="rotate every saved picture by this many degrees clockwise (180 if the camera is upside down)")
    ap.add_argument("--width", type=int, default=None, help="camera width in pixels (optional)")
    ap.add_argument("--height", type=int, default=None, help="camera height in pixels (optional)")
    ap.add_argument("--out", default="captures", help="folder for the pictures and the manifest")
    ap.add_argument("--dry-run", action="store_true", help="no arm: runs the same code with a fake arm")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    a = ap.parse_args()
    if not (1 <= a.speed <= 50 and 1 <= a.track_speed <= 50):
        sys.exit("Speeds must be between 1 and 50 (start low).")

    poses = load_poses(a.joints, np.array(a.limits, float))
    if a.points != len(RING):
        if a.points < 3:
            sys.exit("--points must be at least 3.")
        limits_arr = np.array(a.limits, float)
        poses, names = resample_ring(poses, a.points)
        if any(np.any(np.abs(q) > limits_arr) for q in poses.values()):
            sys.exit("The resampled ring goes beyond a joint limit. Use fewer points or re-correct the ring.")
        RING[:] = names                                            # the rest of the script now uses the new views
        print("Ring resampled to %d equally spaced views (%s ... %s)." % (a.points, names[0], names[-1]))
    cam = None
    if a.camera is not None:
        cam = FakeCamera(a.out) if a.dry_run else Camera(a.camera, a.out, a.width, a.height, rotate=a.rotate)
    mc = connect(a)
    cur = mc.get_angles()
    print("Current angles:", cur)
    if cur and len(cur) == 6:
        jump = np.max(np.abs(np.array(cur, float) - poses[CENTER]))
        if jump > 60:
            print("WARNING: the first move changes a joint by %.0f deg. Check that the path is clear." % jump)
    print("Mode: %s | %s" % (a.mode, "DRY RUN" if a.dry_run else "REAL ARM"))
    if not a.yes and not a.dry_run:
        input("Hand near the power switch and the space clear? Press Enter to start (Ctrl+C stops)...")
    try:
        (run_stop if a.mode == "stop" else run_smooth)(mc, poses, a, cam)
    except KeyboardInterrupt:
        print("\nInterrupted: stopping the arm (servos stay powered).")
        try:
            mc.stop()
        except Exception as e:
            print("  could not send stop:", e)


if __name__ == "__main__":
    main()
