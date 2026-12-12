#!/usr/bin/env python3
"""Run the YOLO model on every picture taken by cone_routine.py and compare the views.

Pictures are named like lap1_v3_U_0.png (lap, view, frame) by cone_routine.py (stop mode).

  python3 yolo_on_captures.py --images captures/run16 --model best_sim.pt --out results/run16
  python3 yolo_on_captures.py --images captures/run1 --rotate 180 --model best_sim.pt --out results/run1   (old, upside-down pictures)

--rotate turns each picture clockwise BEFORE the detector sees it (180 = upside down). If cone_routine.py already rotated the pictures
(--rotate 180 at capture time) do NOT rotate again here.

Writes in --out:
  detections.csv    one row per detected box: picture, lap, view, frame, class, confidence, box
  per_image.csv     one row per picture: how many parts, how many different parts, the score (sum of the best confidence of each part)
  view_summary.csv  one row per view, averaged over the pictures of that view (and the same table printed on screen)
  annotated/        the pictures with the boxes drawn (--no-annotated skips them)
  rotated/          rotated copies of the pictures (only with --rotate-only, e.g. for labelling)

It needs ultralytics (pip install ultralytics) and OpenCV, and the model file, e.g. best_sim.pt.
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict

import cv2

ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
NAME_RE = re.compile(r"lap(\d+)_(.+)_(\d+)$")


def parse_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = NAME_RE.match(stem)
    if m:
        return int(m.group(1)), m.group(2), int(m.group(3))
    return 0, stem, 0                                        # e.g. sweep_0012: the view is the picture name


def view_order(v):
    m = re.match(r"v(\d+)_", v) or re.match(r"p(\d+)$", v)
    return (0 if v.startswith("v") else 1, int(m.group(1)) if m else 999, v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with the pictures")
    ap.add_argument("--model", default="best_sim.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence of a detection")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270], help="clockwise degrees before the detector")
    ap.add_argument("--rotate-only", action="store_true", help="only write rotated copies to --out/rotated and stop")
    ap.add_argument("--no-annotated", action="store_true")
    ap.add_argument("--baseline", default="v0_C", help="view that the others are compared with")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.images, "*.png")) + glob.glob(os.path.join(a.images, "*.jpg")))
    if not files:
        sys.exit("No .png or .jpg pictures in %s" % a.images)
    os.makedirs(a.out, exist_ok=True)

    if a.rotate_only:
        d = os.path.join(a.out, "rotated")
        os.makedirs(d, exist_ok=True)
        for f in files:
            img = cv2.imread(f)
            if ROT[a.rotate] is not None:
                img = cv2.rotate(img, ROT[a.rotate])
            cv2.imwrite(os.path.join(d, os.path.basename(f)), img)
        print("%d rotated copies written to %s" % (len(files), d))
        return

    from ultralytics import YOLO
    model = YOLO(a.model)
    names = model.names
    if not a.no_annotated:
        os.makedirs(os.path.join(a.out, "annotated"), exist_ok=True)

    det_rows, img_rows = [], []
    for k, f in enumerate(files):
        img = cv2.imread(f)
        if img is None:
            print("could not read", f)
            continue
        if ROT[a.rotate] is not None:
            img = cv2.rotate(img, ROT[a.rotate])
        res = model(img, conf=a.conf, verbose=False)[0]
        lap, view, frame = parse_name(f)
        best = {}
        boxes = res.boxes
        cls_list = [int(c) for c in boxes.cls.tolist()]
        conf_list = [float(c) for c in boxes.conf.tolist()]
        xyxy = boxes.xyxy.tolist()
        for c, cf, bb in zip(cls_list, conf_list, xyxy):
            cname = names[c]
            det_rows.append([os.path.basename(f), lap, view, frame, cname, "%.3f" % cf] + ["%.1f" % x for x in bb])
            best[cname] = max(best.get(cname, 0.0), cf)
        img_rows.append([os.path.basename(f), lap, view, frame, len(cls_list), len(best), "%.3f" % sum(best.values())])
        if not a.no_annotated:
            cv2.imwrite(os.path.join(a.out, "annotated", os.path.basename(f)), res.plot())
        if (k + 1) % 20 == 0:
            print("  %d / %d pictures" % (k + 1, len(files)))

    with open(os.path.join(a.out, "detections.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "lap", "view", "frame", "class", "conf", "x1", "y1", "x2", "y2"])
        w.writerows(det_rows)
    with open(os.path.join(a.out, "per_image.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "lap", "view", "frame", "n_boxes", "n_parts", "score"])
        w.writerows(img_rows)

    # per view
    acc = defaultdict(list)
    for r in img_rows:
        acc[r[2]].append(r)
    summary = []
    for v in sorted(acc, key=view_order):
        rows = acc[v]
        n = len(rows)
        summary.append([v, n,
                        sum(1 for r in rows if r[4] > 0) / n,                # share of pictures with at least one detection
                        sum(r[5] for r in rows) / n,                         # mean number of different parts found
                        sum(float(r[6]) for r in rows) / n])                 # mean score
    base = next((s for s in summary if s[0] == a.baseline), None)
    with open(os.path.join(a.out, "view_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["view", "n_pictures", "detection_rate", "mean_parts", "mean_score", "score_vs_" + a.baseline])
        for s in summary:
            w.writerow([s[0], s[1], "%.3f" % s[2], "%.2f" % s[3], "%.3f" % s[4], "%.3f" % (s[4] - base[4]) if base else ""])

    print("\n%-8s %6s %10s %12s %11s %12s" % ("view", "pics", "detected", "mean parts", "mean score", "vs " + a.baseline))
    for s in summary:
        print("%-8s %6d %9.0f%% %12.2f %11.3f %12s" % (s[0], s[1], 100 * s[2], s[3], s[4],
                                                       "%+.3f" % (s[4] - base[4]) if base else "-"))
    top = max(summary, key=lambda s: s[4])
    print("\nBest view by mean score: %s (%.3f)" % (top[0], top[4]))
    print("Files written to %s" % a.out)
    print("Note: the score is the sum, over the parts found, of the best confidence of each part. It is not a measure of correctness: "
          "without labels it only says how strongly the model sees body parts in that view.")


if __name__ == "__main__":
    main()
