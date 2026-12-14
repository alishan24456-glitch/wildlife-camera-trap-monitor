#!/usr/bin/env python3
"""
Wildlife camera-trap monitor -- motion-triggered animal
activity, species board and visit log from one fixed camera.

What it does:
    * Motion trigger -- frame-to-frame pixel difference on a
      downscaled greyscale copy (changed-pixel percentage,
      lightly smoothed). A real camera trap wakes on its PIR
      sensor; here the same idea is measured from pixels:
      the trap is TRIGGERED while motion is at/above the
      threshold AND at least one animal is currently
      detected, so wind-blown grass alone does not count as
      an animal trigger. Trigger episodes are counted with
      a 1 s release debounce.
    * Animals -- YOLOv8n COCO animal classes only (bird,
      cat, dog, horse, sheep, cow, elephant, bear, zebra,
      giraffe) through OpenCV DNN (no torch/ultralytics at
      run time) every 3rd frame (10 fps), centroid tracking
      with persistent IDs. There is NO deer/antelope/lion/
      fox class in COCO: such animals are either missed or
      reported under the nearest COCO label YOLO chooses,
      and the board shows exactly what YOLO called them.
    * Species board -- detections, confirmed visits and
      animal-seconds per COCO species, animals in frame,
      peak animals.
    * Visit log -- a track seen in at least 3 detection
      rounds is a confirmed VISIT (VISIT START logged at
      first sighting); when it has been absent for over
      2 s the visit closes (VISIT END with dwell time).
      Total visit time and longest visit are reported.
      Timestamped event log + summary are written next to
      the output video as <output>_events.log /
      <output>_summary.txt.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (a clearing with three coloured
                animal figures -- zebra, giraffe, elephant
                -- is rendered frame by frame and fed
                through the SAME motion measurement, tracker
                and visit logic; the sim detector finds the
                figures from rendered pixels with colour
                masks, never from ground truth, because YOLO
                does not detect drawn animals. The routine
                includes an empty clearing, animals entering,
                dwelling, leaving, and a second visit, so
                trigger/visit start/end can be checked.)

Honest limits:
    * COCO animal classes only (listed above). Small,
      distant, camouflaged or partly occluded animals can
      be missed; overlapping herd animals merge into fewer
      boxes than there are animals, so counts are a floor,
      not a census.
    * Visits are track segments, not distinct individuals:
      an animal missed for over 2 s, or leaving and
      re-entering, starts a new visit. No individual
      re-identification is attempted.
    * Motion % is changed pixels: a panning/shaking camera,
      rain, or moving vegetation inflates it. The camera
      should be fixed, as a real camera trap is.
    * Species labels are YOLOv8n's, unverified: a springbok
      may come back as sheep/horse or not at all.

Usage (Windows CMD):
    pip install -r requirements.txt
    python wildlife_camera_trap_monitor.py --source pick
    python wildlife_camera_trap_monitor.py
    python wildlife_camera_trap_monitor.py --source 0
    python wildlife_camera_trap_monitor.py --source trap.mp4 --loop --out demo.mp4
    python wildlife_camera_trap_monitor.py --simulate --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.
    - yolov8n.onnx is included; if it is missing the script
      tries a one-time Ultralytics export.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

WORK_W = 1280
WORK_H = 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
PANEL_W = WORK_W - VIDEO_W          # 320
CANVAS_H = VIDEO_H + STRIP_H        # 720

YOLO_URL = ("https://github.com/ultralytics/assets/releases/"
            "download/v8.3.0/yolov8n.pt")
# COCO animal classes.
ANIMAL_CLASSES = {14: "bird", 15: "cat", 16: "dog", 17: "horse",
                  18: "sheep", 19: "cow", 20: "elephant",
                  21: "bear", 22: "zebra", 23: "giraffe"}
SPECIES = list(ANIMAL_CLASSES.values())
CONF = 0.35
NMS_THRESH = 0.45
DETECT_EVERY = 3                    # YOLO every 3rd frame (10 fps)
ROUND_DT = DETECT_EVERY / FPS
DEDUP_DIST_PX = 50
MIN_ANIMAL_PX = 20

# Motion trigger / visit rules.
MOTION_THRESH_PCT = 0.35            # changed pixels % = motion
MOTION_PIXEL_DELTA = 25             # grey-level change per pixel
TRIGGER_RELEASE_S = 1.0             # quiet this long ends episode
VISIT_CONFIRM_ROUNDS = 3            # sightings to confirm a visit
VISIT_ABSENT_S = 2.0                # absent longer = visit ended

SPECIES_COLOURS = {                 # BGR
    "bird": (230, 200, 80), "cat": (200, 60, 170),
    "dog": (30, 130, 240), "horse": (80, 140, 255),
    "sheep": (220, 220, 220), "cow": (120, 230, 160),
    "elephant": (200, 170, 90), "bear": (60, 90, 200),
    "zebra": (60, 220, 220), "giraffe": (60, 200, 60),
}

# Simulation figures (BGR): saturated, well-separated hues so
# the colour-mask sim detector finds each from pixels alone.
SIM_ANIMALS = [(30, 130, 240),      # orange zebra
               (60, 200, 60),       # green giraffe
               (220, 120, 30)]      # blue elephant
SIM_LABELS = ["zebra", "giraffe", "elephant"]
SIM_DARK = (30, 30, 30)


def pick_file():
    """Open a file-picker dialog so the user can choose a video."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            path = filedialog.askopenfilename(
                title="Choose a video file",
                filetypes=[("Video files",
                            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                           ("All files", "*.*")],
            )
        finally:
            root.destroy()
    except Exception:
        return None
    return path or None


def open_source(source):
    """Return a cv2.VideoCapture for a path, webcam index or picker."""
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen. Pass --source <video file> or a "
                  "webcam index (e.g. --source 0).")
            sys.exit(1)
        source = path
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source!r}")
        sys.exit(1)
    return cap


# ---------------------------------------------------------------------------
# Detection sources -- real mode (YOLOv8 via OpenCV DNN) and
# simulation (colour masks). Both return
#   animals: [x, y, w, h, conf, species]
# in working-frame coordinates.
# ---------------------------------------------------------------------------
def ensure_weights(path):
    """Return a usable yolov8n.onnx path, exporting it if needed."""
    if os.path.exists(path):
        return path
    print(f"Weights not found at {path}; trying Ultralytics export ...")
    try:
        from ultralytics import YOLO
        pt = os.path.join(os.path.dirname(path) or ".", "yolov8n.pt")
        if not os.path.exists(pt):
            print("Downloading yolov8n.pt ...")
            urllib.request.urlretrieve(YOLO_URL, pt)
        print("Exporting yolov8n.pt -> yolov8n.onnx (one-time) ...")
        YOLO(pt).export(format="onnx", imgsz=640)
        exported = os.path.join(os.path.dirname(path) or ".",
                                "yolov8n.onnx")
        if os.path.exists(exported) and exported != path:
            os.replace(exported, path)
        return path
    except Exception as exc:  # noqa: BLE001 - report and stop cleanly
        print(f"Could not obtain weights: {exc}")
        print("Download yolov8n.onnx and place it next to this script, or")
        print("install ultralytics (`pip install ultralytics`) and re-run.")
        sys.exit(1)


class YoloAnimalDetector:
    """YOLOv8n COCO-animal detection through OpenCV DNN."""

    def __init__(self, weights_path, conf=CONF):
        self.net = cv2.dnn.readNetFromONNX(ensure_weights(weights_path))
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        # YOLOv8 ONNX output is [1, 84, N]: 4 box coords + 80
        # class scores, NO objectness channel.
        out = self.net.forward()[0].T  # [8400, 84]
        scores = out[:, 4:].max(axis=1)
        classes = out[:, 4:].argmax(axis=1)
        h, w = frame.shape[:2]
        animals = []
        for (cx, cy, bw, bh), s, c in zip(out[:, :4], scores, classes):
            c = int(c)
            if c not in ANIMAL_CLASSES or s < self.conf:
                continue
            box = [float((cx - bw / 2) * w / 640),
                   float((cy - bh / 2) * h / 640),
                   float(bw * w / 640), float(bh * h / 640),
                   float(s), ANIMAL_CLASSES[c]]
            if box[2] < MIN_ANIMAL_PX or box[3] < MIN_ANIMAL_PX:
                continue
            if box[3] > 0.95 * h:
                continue
            animals.append(box)
        if animals:
            idx = cv2.dnn.NMSBoxes([b[:4] for b in animals],
                                   [b[4] for b in animals],
                                   self.conf, NMS_THRESH)
            animals = [animals[int(i)] for i in idx.flatten()] \
                if len(idx) else []
        # Centre-distance dedup: two boxes (possibly two
        # species labels) on one animal keep the higher conf.
        animals.sort(key=lambda b: -b[4])
        deduped = []
        for b in animals:
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            if any(math.hypot(cx - (d[0] + d[2] / 2),
                              cy - (d[1] + d[3] / 2)) < DEDUP_DIST_PX
                   for d in deduped):
                continue
            deduped.append(b)
        return deduped


def sim_detect(frame):
    """Colour-mask animal source for the rendered clearing.
    Reads rendered pixels only -- no ground truth."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    animals = []
    for bgr, label in zip(SIM_ANIMALS, SIM_LABELS):
        px = np.uint8([[bgr]])
        hue = int(cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0, 0])
        mask = cv2.inRange(hsv, np.array([max(0, hue - 9), 80, 40]),
                           np.array([min(179, hue + 9), 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        # One figure per colour: the largest contour is the
        # animal (a detached tail tip must not count twice).
        contours = [c for c in contours if cv2.contourArea(c) >= 600]
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            animals.append([float(x), float(y), float(w), float(h),
                            1.0, label])
    return animals


# ---------------------------------------------------------------------------
# Motion measurement + tracker / visit / trigger logic
# ---------------------------------------------------------------------------
class MotionMeter:
    """Changed-pixel percentage between consecutive frames."""

    def __init__(self):
        self.prev = None
        self.pct = 0.0              # smoothed
        self.raw_pct = 0.0
        self.peak_pct = 0.0
        self.history = deque(maxlen=int(35 * FPS))  # (t, pct)

    def reset(self):
        self.prev = None

    def update(self, frame, t):
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                           (320, 180))
        small = cv2.GaussianBlur(small, (5, 5), 0)
        if self.prev is not None:
            diff = cv2.absdiff(small, self.prev)
            changed = np.count_nonzero(diff > MOTION_PIXEL_DELTA)
            self.raw_pct = 100.0 * changed / diff.size
            self.pct = 0.5 * self.pct + 0.5 * self.raw_pct
            self.peak_pct = max(self.peak_pct, self.pct)
        self.prev = small
        self.history.append((t, self.pct))
        return self.pct


class TrapTracker:
    def __init__(self, motion_thresh=MOTION_THRESH_PCT):
        self.motion_thresh = motion_thresh
        self.tracks = {}            # id -> dict (live)
        self.all_tracks = []
        self.now = 0.0
        self.next_id = 1
        self.events = []            # (t, text)
        self.detection_rounds = 0
        self.animal_detections = 0
        self.detections_by_species = {s: 0 for s in SPECIES}
        self.visits_by_species = {s: 0 for s in SPECIES}
        self.seconds_by_species = {s: 0.0 for s in SPECIES}
        self.peak_animals = 0
        self.visits = 0             # confirmed visits started
        self.visits_closed = 0
        self.total_visit_s = 0.0
        self.longest_visit_s = 0.0
        self.trigger_episodes = 0
        self.triggered_s = 0.0
        self.triggered = False
        self._quiet_since = None
        self._last_trigger_check = 0.0

    def _log(self, t, text):
        self.events.append((t, text))

    def _close_visit(self, tr, t, reason):
        if not tr["confirmed"] or tr["closed"]:
            tr["closed"] = True
            return
        tr["closed"] = True
        dwell = tr["last_seen"] - tr["born"]
        self.visits_closed += 1
        self.total_visit_s += dwell
        self.longest_visit_s = max(self.longest_visit_s, dwell)
        self._log(t, f"VISIT END A{tr['id']} {tr['label']} "
                     f"dwell {dwell:.1f} s ({reason})")

    def on_loop(self, t):
        """Video wrapped: identities cannot carry across the
        restart, so live visits close and tracks reset.
        Cumulative counters keep going."""
        for tr in list(self.tracks.values()):
            self._close_visit(tr, t, "loop wrap")
        self.tracks.clear()
        self._log(t, "LOOP -- video wrapped, tracks reset")

    def finish(self, t):
        for tr in list(self.tracks.values()):
            self._close_visit(tr, t, "end of run")
        self.tracks.clear()

    def update_trigger(self, motion_pct, t):
        """Called every frame with the smoothed motion %."""
        dt = max(t - self._last_trigger_check, 0.0)
        self._last_trigger_check = t
        active = (motion_pct >= self.motion_thresh
                  and self.fresh_count() > 0)
        if active:
            self._quiet_since = None
            if not self.triggered:
                self.triggered = True
                self.trigger_episodes += 1
                self._log(t, f"TRIGGERED motion {motion_pct:.2f}% "
                             f"animals {self.fresh_count()}")
        elif self.triggered:
            if self._quiet_since is None:
                self._quiet_since = t
            elif t - self._quiet_since >= TRIGGER_RELEASE_S:
                self.triggered = False
                self._quiet_since = None
                self._log(t, "trigger released (quiet)")
        if self.triggered:
            self.triggered_s += dt

    def update(self, animals, t):
        """One detection round."""
        self.detection_rounds += 1
        self.animal_detections += len(animals)
        for b in animals:
            self.detections_by_species[b[5]] += 1
        self.now = t

        pairs = []
        for tr in self.tracks.values():
            for i, b in enumerate(animals):
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                gate = max(90.0, 1.2 * max(tr["box"][2], tr["box"][3],
                                           b[2], b[3]))
                if d < gate:
                    # Prefer same-species matches when animals
                    # cross: a different label pays a penalty.
                    penalty = 0.0 if b[5] == tr["label"] else 70.0
                    pairs.append((d + penalty, tr["id"], i))
        pairs.sort(key=lambda p: p[0])
        used_tracks, used = set(), set()
        for _d, tid, i in pairs:
            if tid in used_tracks or i in used:
                continue
            used_tracks.add(tid)
            used.add(i)
            tr = self.tracks[tid]
            b = animals[i]
            old = tr["box"]
            new_box = [0.5 * old[j] + 0.5 * b[j] for j in range(4)]
            tr["box"] = new_box
            tr["cx"] = new_box[0] + new_box[2] / 2
            tr["cy"] = new_box[1] + new_box[3] / 2
            tr["label_counts"][b[5]] = \
                tr["label_counts"].get(b[5], 0) + 1
            # Display/visit species = majority label over the
            # track's life, so one flipped frame (giraffe ->
            # zebra as animals cross) cannot rename a visit.
            tr["label"] = max(tr["label_counts"],
                              key=tr["label_counts"].get)
            tr["conf"] = b[4]
            tr["last_seen"] = t
            tr["sightings"] += 1
            tr["trail"].append((tr["cx"], tr["cy"], t))
            self._maybe_confirm(tr, t)
        for i, b in enumerate(animals):
            if i in used:
                continue
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            tr = {"id": self.next_id, "box": b[:4], "cx": cx,
                  "cy": cy, "label": b[5], "conf": b[4],
                  "born": t, "last_seen": t, "sightings": 1,
                  "label_counts": {b[5]: 1},
                  "confirmed": False, "closed": False,
                  "trail": deque([(cx, cy, t)], maxlen=24)}
            self.tracks[self.next_id] = tr
            self.all_tracks.append(tr)
            self.next_id += 1
        # Close visits absent too long; drop the track.
        for tid in [k for k, tr in self.tracks.items()
                    if t - tr["last_seen"] > VISIT_ABSENT_S]:
            self._close_visit(self.tracks[tid], t, "absent >2 s")
            self.tracks.pop(tid)
        self.peak_animals = max(self.peak_animals, self.fresh_count())
        for tr in self.tracks.values():
            if t - tr["last_seen"] <= 0.31:
                self.seconds_by_species[tr["label"]] += ROUND_DT

    def _maybe_confirm(self, tr, t):
        if (not tr["confirmed"]
                and tr["sightings"] >= VISIT_CONFIRM_ROUNDS):
            tr["confirmed"] = True
            self.visits += 1
            self.visits_by_species[tr["label"]] += 1
            self._log(tr["born"],
                      f"VISIT START A{tr['id']} {tr['label']}")

    def fresh_count(self):
        return sum(1 for tr in self.tracks.values()
                   if self.now - tr["last_seen"] <= 0.31)

    def summary(self, duration_s, frames, loop_passes, motion):
        ranked = sorted(
            [tr for tr in self.all_tracks if tr["confirmed"]],
            key=lambda tr: -(tr["last_seen"] - tr["born"]))
        return {
            "frames": frames,
            "duration_s": round(duration_s, 1),
            "detection_rounds": self.detection_rounds,
            "animal_detections": self.animal_detections,
            "detections_by_species": {
                s: n for s, n in self.detections_by_species.items()
                if n},
            "visits_by_species": {
                s: n for s, n in self.visits_by_species.items() if n},
            "seconds_by_species": {
                s: round(v, 1)
                for s, v in self.seconds_by_species.items() if v},
            "tracks": self.next_id - 1,
            "peak_animals": self.peak_animals,
            "visits": self.visits,
            "visits_closed": self.visits_closed,
            "total_visit_s": round(self.total_visit_s, 1),
            "longest_visit_s": round(self.longest_visit_s, 1),
            "trigger_episodes": self.trigger_episodes,
            "triggered_s": round(self.triggered_s, 1),
            "motion_peak_pct": round(motion.peak_pct, 2),
            "loop_passes": loop_passes,
            "events": sorted(self.events),
            "top_visits": [
                {"id": tr["id"], "label": tr["label"],
                 "dwell_s": round(tr["last_seen"] - tr["born"], 1)}
                for tr in ranked[:8]],
        }


# ---------------------------------------------------------------------------
# Simulation -- rendered clearing, same pixel pipeline. A 40 s
# routine: empty clearing (0-4), zebra + giraffe enter and
# dwell at the waterhole (4-18), leave (18-23), empty
# (23-27), elephant enters, dwells, starts leaving (27-40).
# Positions are RENDERING only; detector + motion read pixels.
# ---------------------------------------------------------------------------
def _lerp(p, q, f):
    return (p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f)


def _seg(t, t0, t1, p, q):
    f = min(max((t - t0) / max(t1 - t0, 1e-6), 0.0), 1.0)
    return _lerp(p, q, f)


class TrapSim:
    CYCLE_S = 40.0

    def __init__(self, w=WORK_W, h=WORK_H, fps=FPS):
        self.w, self.h, self.fps = w, h, fps
        self.t = 0.0

    def _positions(self, t):
        """Centres of zebra, giraffe, elephant; None = off-frame."""
        t = t % self.CYCLE_S
        if t < 4:
            zebra = giraffe = None
        elif t < 9:
            zebra = _seg(t, 4, 8, (-90, 500), (430, 500))
            giraffe = _seg(t, 5, 9, (1370, 470), (820, 470))
        elif t < 18:
            zebra = (430 + 30 * math.sin((t - 9) * 1.1), 500)
            giraffe = (820 + 24 * math.sin((t - 10) * 1.0), 470)
        elif t < 23:
            zebra = _seg(t, 18, 23, (430, 500), (-90, 520))
            giraffe = _seg(t, 18.5, 23.5, (820, 470), (1370, 460))
        else:
            zebra = giraffe = None
        if t < 27:
            elephant = None
        elif t < 32:
            elephant = _seg(t, 27, 31, (-120, 540), (600, 540))
        elif t < 37:
            elephant = (600 + 34 * math.sin((t - 32) * 1.0), 540)
        else:
            elephant = _seg(t, 37, 40, (600, 540), (980, 545))
        return [zebra, giraffe, elephant]

    def _draw_animal(self, img, cx, cy, colour, label, moving):
        cx, cy = int(cx), int(cy)
        scale = {"zebra": 1.0, "giraffe": 1.15,
                 "elephant": 1.45}[label]
        bw, bh = int(150 * scale), int(72 * scale)
        swing = int(13 * scale * math.sin(self.t * 8.0)) if moving else 0
        # Tail + legs (same colour: one blob for the mask).
        cv2.line(img, (cx - bw // 2, cy - bh // 3),
                 (cx - bw // 2 - int(30 * scale), cy + bh // 3),
                 colour, max(5, int(8 * scale)))
        for lx, ph in ((cx - bw // 3, swing), (cx - bw // 5, -swing),
                       (cx + bw // 5, -swing), (cx + bw // 3, swing)):
            cv2.line(img, (lx, cy + bh // 3),
                     (lx + ph, cy + bh // 3 + int(58 * scale)),
                     colour, max(6, int(13 * scale)))
        cv2.ellipse(img, (cx, cy), (bw // 2, bh // 2), 0, 0, 360,
                    colour, -1)
        if label == "giraffe":      # long neck up to the head
            hx, hy = cx + bw // 2 + int(46 * scale), cy - int(120 * scale)
            cv2.line(img, (cx + bw // 3, cy - bh // 3), (hx, hy),
                     colour, max(8, int(26 * scale)))
            cv2.circle(img, (hx, hy), int(24 * scale), colour, -1)
            cv2.ellipse(img, (hx + int(24 * scale), hy + 6),
                        (int(16 * scale), int(10 * scale)), 0, 0, 360,
                        colour, -1)
        elif label == "elephant":   # big head + trunk down
            hx, hy = cx + bw // 2 + int(18 * scale), cy - bh // 4
            cv2.circle(img, (hx, hy), int(42 * scale), colour, -1)
            cv2.line(img, (hx + int(34 * scale), hy),
                     (hx + int(44 * scale), hy + int(78 * scale)),
                     colour, max(8, int(18 * scale)))
            cv2.circle(img, (hx + 8, hy - 8), 4, SIM_DARK, -1)
        else:                       # zebra head
            hx, hy = cx + bw // 2 + int(22 * scale), cy - bh // 2
            cv2.line(img, (cx + bw // 3, cy - bh // 3), (hx, hy),
                     colour, max(8, int(30 * scale)))
            cv2.circle(img, (hx, hy), int(26 * scale), colour, -1)
            cv2.ellipse(img, (hx + int(26 * scale), hy + 8),
                        (int(17 * scale), int(11 * scale)), 0, 0, 360,
                        colour, -1)
            cv2.circle(img, (hx + 6, hy - 6), 4, SIM_DARK, -1)

    def frame(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Clearing colours are LOW saturation: sim masks need
        # S >= 80, so only the animals pass.
        img[:] = (198, 202, 196)                    # pale dry ground
        cv2.rectangle(img, (0, 0), (self.w, 230), (185, 180, 165), -1)
        for x in range(30, self.w, 130):            # tree trunks
            cv2.rectangle(img, (x, 90), (x + 16, 250), (110, 105, 95), -1)
            cv2.circle(img, (x + 8, 80), 55, (130, 145, 120), -1)
        cv2.ellipse(img, (640, 590), (430, 62), 0, 0, 360,
                    (185, 188, 180), -1)            # waterhole
        cv2.ellipse(img, (640, 590), (380, 46), 0, 0, 360,
                    (170, 178, 185), -1)
        pos = self._positions(self.t)
        pos_next = self._positions(self.t + 0.2)
        order = sorted((i for i in range(3) if pos[i]),
                       key=lambda i: pos[i][1])
        for i in order:
            nxt = pos_next[i] or pos[i]
            moving = math.hypot(nxt[0] - pos[i][0],
                                nxt[1] - pos[i][1]) > 3
            self._draw_animal(img, pos[i][0], pos[i][1],
                              SIM_ANIMALS[i], SIM_LABELS[i], moving)
        self.t += 1.0 / self.fps
        return img


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def overlay_result(frame, tracker, t):
    out = frame.copy()
    for tr in tracker.tracks.values():
        colour = SPECIES_COLOURS.get(tr["label"], (255, 255, 255))
        x, y, bw, bh = [int(v) for v in tr["box"]]
        pts = [(int(px), int(py)) for px, py, pt in tr["trail"]
               if t - pt <= 2.0]
        for a, b in zip(pts, pts[1:]):
            cv2.line(out, a, b, colour, 2)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), colour, 3)
        dwell = tr["last_seen"] - tr["born"]
        tag = f"A{tr['id']} {tr['label']} {tr['conf']:.2f} {dwell:.0f}s"
        lx = max(5, min(x, out.shape[1] - 360))
        ly = max(26, y - 10)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.62, 2)
        cv2.rectangle(out, (lx - 4, ly - th - 6), (lx + tw + 4, ly + 6),
                      (15, 15, 15), -1)
        cv2.putText(out, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, colour, 2)
    if tracker.triggered:
        cv2.rectangle(out, (0, 0), (out.shape[1], 44), (30, 120, 30), -1)
        cv2.putText(out, "TRIGGERED -- motion + animal in frame",
                    (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (255, 255, 255), 2)
    return out


def draw_strip(tracker, motion, t, w=VIDEO_W, h=STRIP_H):
    """Motion-% trace with trigger threshold + last event."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (24, 24, 24)
    cv2.putText(img, "MOTION % (changed pixels) -- trigger needs "
                     "motion + animal",
                (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                (220, 220, 220), 2)
    bx, by, bw, bh = 24, 52, w - 48, 72
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (60, 60, 60), 1)
    scale = max(2.0, motion.peak_pct * 1.15)
    thresh_y = by + bh - int(tracker.motion_thresh / scale * bh)
    cv2.line(img, (bx, thresh_y), (bx + bw, thresh_y), (60, 60, 220), 1)
    cv2.putText(img, f"thresh {tracker.motion_thresh:.2f}%",
                (bx + bw - 150, thresh_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 235), 1)
    hist = list(motion.history)
    if len(hist) > 1:
        t_end = hist[-1][0]
        pts = []
        for ht, pct in hist:
            x = bx + int(bw * (1 - (t_end - ht) / 35.0))
            y = by + bh - int(min(pct, scale) / scale * bh)
            pts.append((max(bx, x), y))
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (80, 220, 120), 2)
    cv2.putText(img, f"motion now {motion.pct:.2f}%   "
                     f"peak {motion.peak_pct:.2f}%   "
                     f"trigger episodes {tracker.trigger_episodes}   "
                     f"triggered {tracker.triggered_s:.1f} s",
                (24, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                (200, 200, 200), 1)
    if tracker.events:
        et, text = sorted(tracker.events)[-1]
        cv2.putText(img, f"last event  {et:.1f}s  {text}"[:80],
                    (24, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (175, 175, 175), 1)
    return img


def draw_panel(tracker, t, mode_label, w=PANEL_W, h=CANVAS_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (18, 18, 18)
    lines = [
        ("CAMERA TRAP", 0.72, (0, 220, 220), 2),
        (mode_label, 0.55, (200, 200, 200), 1),
        (f"t = {t:5.1f} s", 0.55, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        ("TRIGGERED" if tracker.triggered else "idle",
         0.66, (80, 230, 80) if tracker.triggered
         else (150, 150, 150), 2),
        (f"ANIMALS NOW: {tracker.fresh_count()}", 0.62,
         (235, 235, 235), 2),
        (f"peak: {tracker.peak_animals}   visits: "
         f"{tracker.visits}", 0.52, (200, 200, 200), 1),
        (f"visit time: {tracker.total_visit_s:.0f} s  "
         f"longest {tracker.longest_visit_s:.0f} s", 0.5,
         (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        ("SPECIES BOARD", 0.56, (235, 235, 235), 2),
        ("species  det  visits  sec", 0.46, (160, 160, 160), 1),
    ]
    seen = [s for s in SPECIES if tracker.detections_by_species[s]]
    for s in sorted(seen,
                    key=lambda s: -tracker.detections_by_species[s]):
        lines.append((f"{s:<9} {tracker.detections_by_species[s]:>4} "
                      f"{tracker.visits_by_species[s]:>6} "
                      f"{tracker.seconds_by_species[s]:>6.0f}",
                      0.52, SPECIES_COLOURS[s], 2))
    if not seen:
        lines.append(("(no animals yet)", 0.52, (160, 160, 160), 1))
    lines.append(("", 0.5, (0, 0, 0), 1))
    lines.append(("IN FRAME", 0.56, (235, 235, 235), 2))
    ranked = sorted(tracker.tracks.values(),
                    key=lambda tr: -(tr["last_seen"] - tr["born"]))[:5]
    for tr in ranked:
        lines.append((f"A{tr['id']} {tr['label']} dwell "
                      f"{tr['last_seen'] - tr['born']:.0f} s",
                      0.52, SPECIES_COLOURS.get(tr["label"],
                                                (220, 220, 220)), 1))
    y = 32
    for text, scale, colour, thick in lines:
        if text:
            cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, colour, thick)
        y += 26
    note = ["COCO animal classes only;", "labels are YOLO's own;",
            "counts are a floor, not", "a census."]
    y = h - 92
    for text in note:
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (150, 150, 150), 1)
        y += 24
    return img


def draw_canvas(frame, tracker, motion, t, mode_label):
    shown = overlay_result(frame, tracker, t)
    video = cv2.resize(shown, (VIDEO_W, VIDEO_H))
    canvas = np.zeros((CANVAS_H, WORK_W, 3), dtype=np.uint8)
    canvas[0:VIDEO_H, 0:VIDEO_W] = video
    canvas[VIDEO_H:CANVAS_H, 0:VIDEO_W] = draw_strip(
        tracker, motion, t)
    canvas[0:CANVAS_H, VIDEO_W:WORK_W] = draw_panel(
        tracker, t, mode_label)
    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Wildlife camera-trap monitor -- motion "
                    "trigger, species board, visit log.")
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick' "
                         "(default: pick = file-picker dialog)")
    ap.add_argument("--simulate", action="store_true",
                    help="run on the rendered clearing instead of "
                         "a video file")
    ap.add_argument("--duration", "--max-seconds", dest="duration",
                    type=float, default=30.0,
                    help="stop after this many seconds of video "
                         "(default 30)")
    ap.add_argument("--loop", action="store_true",
                    help="loop the input video until --duration; "
                         "tracks reset at each wrap")
    ap.add_argument("--no-display", action="store_true",
                    help="do not open a display window")
    ap.add_argument("--out", default="output.mp4",
                    help="output video path (default output.mp4)")
    ap.add_argument("--model", default=None,
                    help="yolov8n.onnx path (default: next to script)")
    ap.add_argument("--conf", type=float, default=CONF,
                    help="animal confidence threshold")
    ap.add_argument("--motion-thresh", type=float,
                    default=MOTION_THRESH_PCT,
                    help="changed-pixel %% that counts as motion "
                         "(default 0.35)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    weights = args.model or os.path.join(here, "yolov8n.onnx")
    stem = os.path.splitext(args.out)[0]
    events_path = stem + "_events.log"
    summary_path = stem + "_summary.txt"

    sim = TrapSim() if args.simulate else None
    cap = None
    total_frames = None
    if sim is None:
        cap = open_source(args.source)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(args.duration * FPS)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    if not writer.isOpened():
        print(f"Could not open video writer for {args.out!r}")
        sys.exit(1)

    detector = None if args.simulate else YoloAnimalDetector(
        weights, conf=args.conf)
    tracker = TrapTracker(motion_thresh=args.motion_thresh)
    motion = MotionMeter()
    if not args.no_display:
        cv2.namedWindow("Wildlife camera trap", cv2.WINDOW_NORMAL)

    frame_no = 0
    t = 0.0
    started = time.time()
    mode_label = "SIMULATION" if args.simulate else "REAL MODE"
    loop_passes = 0

    while frame_no < max_frames:
        if sim is not None:
            raw = sim.frame()
        else:
            ok, raw = cap.read()
            if not ok:
                if args.loop and total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loop_passes += 1
                    tracker.on_loop(t)
                    motion.reset()
                    continue
                break
        frame = cv2.resize(raw, (WORK_W, WORK_H))
        motion.update(frame, t)
        if frame_no % DETECT_EVERY == 0:
            animals = (sim_detect(frame) if sim is not None
                       else detector.detect(frame))
            tracker.update(animals, t)
        tracker.update_trigger(motion.pct, t)

        canvas = draw_canvas(frame, tracker, motion, t, mode_label)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Wildlife camera trap", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
        frame_no += 1
        t = frame_no / FPS

    tracker.finish(t)
    writer.release()
    if cap is not None:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    summ = tracker.summary(t, frame_no, loop_passes, motion)
    with open(events_path, "w", encoding="utf-8") as fh:
        for et, text in summ["events"]:
            fh.write(f"{et:7.1f}s  {text}\n")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Wildlife camera-trap monitor\n")
        fh.write(f"mode: {mode_label}\n")
        fh.write(f"duration: {summ['duration_s']} s "
                 f"({summ['frames']} frames)\n")
        fh.write(f"detection rounds: {summ['detection_rounds']}\n")
        fh.write(f"animal detections: {summ['animal_detections']}\n")
        fh.write("detections by species (YOLO COCO labels): "
                 f"{summ['detections_by_species']}\n")
        fh.write(f"visits by species: {summ['visits_by_species']}\n")
        fh.write("animal-seconds by species: "
                 f"{summ['seconds_by_species']}\n")
        fh.write(f"tracks: {summ['tracks']} (track segments, "
                 f"not distinct individuals)\n")
        fh.write(f"peak animals in frame: {summ['peak_animals']}\n")
        fh.write(f"confirmed visits: {summ['visits']} "
                 f"(closed {summ['visits_closed']})\n")
        fh.write(f"total visit time: {summ['total_visit_s']} s, "
                 f"longest visit: {summ['longest_visit_s']} s\n")
        fh.write(f"motion trigger episodes: "
                 f"{summ['trigger_episodes']}, triggered "
                 f"{summ['triggered_s']} s "
                 f"(threshold {args.motion_thresh:.2f}% changed "
                 f"pixels + animal present)\n")
        fh.write(f"peak motion: {summ['motion_peak_pct']}%\n")
        fh.write(f"loop passes: {summ['loop_passes']} "
                 f"(tracks reset at each wrap)\n")
        fh.write("longest visits:\n")
        for v in summ["top_visits"]:
            fh.write(f"  A{v['id']} {v['label']}: dwell "
                     f"{v['dwell_s']} s\n")
        fh.write("events:\n")
        for et, text in summ["events"]:
            fh.write(f"  {et:7.1f}s  {text}\n")

    wall = time.time() - started
    print(f"Done: {frame_no} frames in {t:.1f} s of video "
          f"({wall:.0f} s wall time)")
    print(f"  rounds: {summ['detection_rounds']} | detections: "
          f"{summ['animal_detections']} "
          f"{summ['detections_by_species']}")
    print(f"  peak animals: {summ['peak_animals']} | visits: "
          f"{summ['visits']} {summ['visits_by_species']} | "
          f"total visit {summ['total_visit_s']} s | longest "
          f"{summ['longest_visit_s']} s")
    print(f"  animal-seconds: {summ['seconds_by_species']}")
    print(f"  trigger episodes: {summ['trigger_episodes']} | "
          f"triggered {summ['triggered_s']} s | peak motion "
          f"{summ['motion_peak_pct']}% | loops: "
          f"{summ['loop_passes']}")
    for v in summ["top_visits"]:
        print(f"  A{v['id']} {v['label']}: dwell {v['dwell_s']} s")
    print(f"  video: {args.out}")
    print(f"  events: {events_path}")
    print(f"  summary: {summary_path}")


if __name__ == "__main__":
    main()
