# Portrait Robot – Image → Robot Path Pipeline

Converts a portrait photograph into an ordered set of drawing strokes
for a robotic arm, outputting normalised `[0,1]` XY coordinates as JSON.

```
portrait.jpg
    │
    ▼  Phase 1
skeleton.png          ← single-pixel-wide edge skeleton
    │
    ▼  Phase 2
robot_path.json       ← ordered strokes: [ [[x,y], ...], ... ]
preview.svg           ← visual proof of the planned path
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Quick start

```bash
# Full pipeline (most common usage)
python run_pipeline.py portrait.jpg --output-dir ./output --debug
```

This produces in `./output/`:
| File | Description |
|------|-------------|
| `skeleton.png` | Black-on-white 1px skeleton (Phase 1 output) |
| `skeleton_debug_mosaic.png` | 4-panel debug view (`--debug` only) |
| `robot_path.json` | **Final robot path** |
| `preview.svg` | SVG rendering of the ordered strokes |

---

## Running phases separately

```bash
# Phase 1 only
python phase1_edge_skeleton.py portrait.jpg output/skeleton.png --debug

# Phase 2 only (give it any skeleton PNG)
python phase2_path_planner.py output/skeleton.png output/robot_path.json \
       --svg output/preview.svg
```

---

## JSON output schema

```json
{
  "width_px": 800,
  "height_px": 1000,
  "total_strokes": 142,
  "total_points": 8731,
  "pen_up_distance_norm": 3.2145,
  "pen_down_distance_norm": 18.9043,
  "coordinate_space": "normalised [0,1] – uniform scale on longest axis",
  "strokes": [
    [ [0.123, 0.456], [0.124, 0.458], ... ],
    ...
  ]
}
```

Each stroke is a list of `[x, y]` points in `[0, 1]` normalised space.
**Uniform scaling** is applied: the longest image dimension maps to `1.0`,
so aspect ratio is always preserved.

### Consuming the JSON in your robot controller

```python
import json

with open("output/robot_path.json") as f:
    data = json.load(f)

for stroke in data["strokes"]:
    robot.pen_up()
    robot.move_to(*stroke[0])    # travel to stroke start
    robot.pen_down()
    for point in stroke[1:]:
        robot.move_to(*point)    # draw

robot.pen_up()
robot.move_to(0, 0)              # return home
```

---

## Tuning parameters

### Phase 1 – MediaPipe & region detection

| Flag | Default | Effect |
|------|---------|--------|
| `--mp-confidence` | 0.5 | Lower if face isn't detected |
| `--beard-ms-sr`   | 40  | Higher = more beard texture suppressed |
| `--beard-min-cnt` | 60  | Higher = discard more small internal beard loops |
| `--hair-threshold`| 30  | Lower = more hair edges detected |
| `--hair-angles`   | 8   | More orientations = better coverage, slower |
| `--spur-iters`    | 12  | Higher = shorter loops/spurs removed |
| `--max-dim`       | 1024 | Resize cap (0 = no resize) |

### Phase 2 – Path planning

| Flag | Default | Effect |
|------|---------|--------|
| `--epsilon`    | 0.002 | Douglas-Peucker simplification (0 = off) |
| `--nn-cands`   | 5     | Nearest-neighbour candidates evaluated (higher = better path, slower) |
| `--min-stroke` | 3     | Discard strokes shorter than N points |

---

## Architecture

### Phase 1 pipeline (v4 – MediaPipe driven)

```
BGR image
  → MediaPipe Face Mesh       (468 landmarks)
  → Region masks              (face / hair / beard / skin)
  │
  ├── Landmark layer          draw eyes/nose/lips/brows/oval directly
  │                           as 1px polylines — no edge detection needed
  │
  ├── Beard layer             mean-shift flatten → Canny silhouette only
  │                           → discard short internal contours
  │
  ├── Hair layer              Gabor filter bank (8 orientations)
  │                           → directional edge detection
  │
  └── Skin layer              high-threshold Canny (structural lines only)
  │
  → Composite (OR all layers)
  → Skeletonize raster layers (Zhang-Suen)
  → Spur pruning              (removes loops / dead-ends)
  → Merge landmark strokes back in
  → save PNG
```

**Why per-region matters:**

| Region | Problem with uniform Canny | Solution |
|--------|---------------------------|----------|
| Eyes/nose/lips | Canny produces jagged approximations | Draw landmarks directly — perfect contours |
| Beard | Texture fills region as solid blob | Mean-shift merges hairs → only outer silhouette survives |
| Hair | Random orientation makes single filter fail | Gabor bank covers all angles |
| Background | Shirt/shoulder edges pollute output | Face mask excludes it entirely |

### Phase 2 pipeline

```
Skeleton PNG
  → cv2.findContours     (trace closed/open contours)
  → BFS pixel walker     (catch remaining pixels)
  → Douglas-Peucker      (simplify polylines)
  → Greedy NN TSP        (reorder & optionally flip strokes)
  → save SVG + JSON
```

#### Path optimisation (Greedy Nearest-Neighbour)

The planner starts the pen at `(0, 0)` and at each step picks the
stroke whose nearest endpoint minimises pen-up travel.  It also
considers reversing the stroke to use its far endpoint as the entry
point (bidirectional NN).  The `--nn-cands` parameter controls how
many candidate strokes are evaluated per step; increasing it approaches
2-opt quality.

---

## File structure

```
portrait_robot/
├── phase1_edge_skeleton.py   Phase 1 – OpenCV + skimage processing
├── phase2_path_planner.py    Phase 2 – SVG tracing + path optimisation
├── run_pipeline.py           Orchestrator (runs both phases)
├── requirements.txt
└── README.md
```
