# Wildlife Camera-Trap Monitor — motion trigger, species board, visit log

One fixed camera in, a camera-trap activity board out —
built for conservation/ecology monitoring (waterholes,
trails, clearings), not domestic pets:

- **Motion trigger** — frame-to-frame changed-pixel
  percentage on a downscaled, blurred greyscale copy
  (pixel delta > 25, lightly smoothed), the pixel
  equivalent of a camera trap's PIR wake-up. The trap is
  **TRIGGERED** while motion is at/above the threshold
  (default 0.35% of pixels, `--motion-thresh`) **and** at
  least one animal is currently detected, so wind-blown
  grass alone does not count as an animal trigger. Episodes
  release after 1 s quiet; a motion trace with the
  threshold line runs under the video.
- **Animals** — YOLOv8n **COCO animal classes only** (bird,
  cat, dog, horse, sheep, cow, elephant, bear, zebra,
  giraffe) through OpenCV DNN (no torch/ultralytics at run
  time) every 3rd frame (10 fps), centroid tracking with
  persistent IDs, same-species-preferring matching, and a
  majority-label rule so one flipped frame cannot rename a
  visit.
- **Species board** — detections, confirmed visits and
  animal-seconds per COCO species, animals in frame, peak
  animals.
- **Visit log** — a track seen in at least 3 detection
  rounds is a confirmed visit (**VISIT START** at first
  sighting); absent for over 2 s closes it (**VISIT END**
  with dwell). Total visit time and longest visit are
  reported, with a timestamped event log + summary written
  next to the output video as `<output>_events.log` /
  `<output>_summary.txt`.

## Honest framing

- **COCO animal classes only.** There is no deer, antelope,
  lion or fox class: such animals are missed or reported
  under the nearest COCO label YOLO chooses (in the demo,
  springbok at the waterhole produced the occasional
  `horse`/`bird`-scale labels, and most went unlabelled).
  The board shows exactly what YOLO called things — labels
  are unverified.
- **Small, distant, camouflaged or occluded animals can be
  missed**, and overlapping herd animals merge into fewer
  boxes than there are animals. Counts are a floor, not a
  census.
- **Visits are track segments, not distinct individuals.**
  An animal missed for over 2 s, or leaving and re-entering,
  starts a new visit; in a crossing herd a track can also
  hand over to a neighbour. No individual re-identification
  is attempted.
- **Motion % is changed pixels.** A panning/shaking camera,
  rain or moving vegetation inflates it; the camera should
  be fixed, as a real camera trap is.

## Demo (real footage)

`wildlife-camera-trap-monitor-demo.mp4` — real free-licence
stock footage, **"Giraffe and a herd of zebras scare up on
a [waterhole]"** (Mixkit video 11165, Mixkit Licence,
downloaded fresh for this project, never used by any
earlier one). Fixed camera on a dry-pan waterhole: a
giraffe bends to drink at left, a zebra herd drinks, then
startles and mills about; springbok and small birds are
also in frame. As downloaded 1280×720, 25 fps, 19.0 s;
working copy resampled to 30 fps and looped to 30 s (loop
at 19.0 s, logged; tracks reset at the wrap). H.264 copy
in `../project-demos/linkedin-h264/` (codec-verified h264,
yuv420p, faststart).

Measured on the demo (see
`wildlife-camera-trap-monitor-demo_summary.txt` for exact
counters): 900 frames, 300 detection rounds, **1,494 animal
detections — zebra 1,394, giraffe 90, bird 8, horse 2**
(the 2 `horse` and some `bird` labels are YOLO's nearest
COCO guesses around the springbok/small birds; no horse is
in the clip), **peak 8 animals in frame**, **20 confirmed
visits (zebra 18, giraffe 2 — one giraffe visit per loop
pass, dwell 6.1 s each as it walks out of frame)**,
animal-seconds zebra 157.4 / giraffe 13.4 / bird 2.2,
**total visit time 180.1 s, longest visit 18.8 s**,
**3 motion-trigger episodes, triggered 27.9 s of 30 s,
peak motion 5.93%** (the herd startling is the big motion
peak; brief quiet releases at 9.7 s and 28.7 s). Frames
inspected at 3 s, 12 s and 25 s: giraffe and zebra boxes
sit on the animals with correct labels and confidences
(0.72 giraffe, 0.8–0.93 zebras), species board and motion
trace read correctly, TRIGGERED banner shows while the
herd moves. Known imperfections, visible in those frames:
overlapping zebras sometimes share/swap boxes, one held
giraffe box lingers over zebras for a couple of seconds
after the giraffe leaves (25 s frame), and a bird box is
clipped at the top edge. The animals are present for the
whole clip, so an empty-scene → arrival → departure cycle
is verified in simulation only (below).

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a clearing with a waterhole and three
coloured animal figures (zebra, giraffe, elephant): empty
clearing, zebra + giraffe enter and dwell, leave, empty
again, then an elephant visits (40 s cycle). The same
motion measurement, tracker and visit logic judge it from
rendered pixels only; the sim detector finds figures with
colour masks (YOLO does not detect drawn animals) and never
reads ground truth. Verified 14 Dec 2026 (`--duration 40`):
1200 frames, 400 rounds, 498 detections (zebra 189, giraffe
179, elephant 130), peak 2 animals, **exactly 3 visits**
(zebra dwell 18.8 s, giraffe 17.8 s, elephant 12.9 s,
total visit time 49.5 s), **6 trigger episodes, triggered
12.2 s, peak motion 1.56%**, with VISIT ENDs logged when
the zebra/giraffe had been absent over 2 s and the trap
idle during the empty stretches. The full
empty → trigger → visit → departure → empty sequence is
therefore verified in simulation; on real footage the
animals never fully leave.

## Run it (Windows CMD)

```cmd
pip install -r requirements.txt
python wildlife_camera_trap_monitor.py
python wildlife_camera_trap_monitor.py --source pick
python wildlife_camera_trap_monitor.py --source 0
python wildlife_camera_trap_monitor.py --source trap.mp4 --loop --out demo.mp4
python wildlife_camera_trap_monitor.py --source trap.mp4 --motion-thresh 0.6 --out demo.mp4
python wildlife_camera_trap_monitor.py --simulate --duration 40 --out sim.mp4
```

Press **Q** to quit. Options: `--duration` (default 30 s),
`--loop`, `--no-display`, `--out` (default `output.mp4`),
`--conf` (default 0.35), `--motion-thresh` (default 0.35%),
`--model` (default `yolov8n.onnx` next to the script).

## Stack

Python, OpenCV (DNN inference of YOLOv8n ONNX + frame
differencing), NumPy.

Author: Abdul Hanan
