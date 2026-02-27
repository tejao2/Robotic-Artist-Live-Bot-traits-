"""
Phase 2: Raster → SVG → Optimised Robot Path (JSON)
=====================================================
Takes the skeleton PNG from Phase 1 and:
  1. Traces it into SVG polylines (contour tracing)
  2. Runs a greedy Nearest-Neighbour TSP-style path planner to minimise
     total pen-up travel distance
  3. Outputs a JSON array of strokes, each stroke being a list of
     normalised [x, y] coordinates in [0, 1] space

JSON schema
-----------
{
  "width_px":  <int>,   // original image dimensions (for reference)
  "height_px": <int>,
  "total_strokes": <int>,
  "total_points":  <int>,
  "pen_up_distance_norm":   <float>,  // total pen-up travel (normalised)
  "pen_down_distance_norm": <float>,  // total drawing distance (normalised)
  "strokes": [
    [ [x0,y0], [x1,y1], ... ],   // stroke 0  (pen down the whole time)
    [ [x0,y0], [x1,y1], ... ],   // stroke 1
    ...
  ]
}
"""

import cv2
import numpy as np
import json
import argparse
import logging
from pathlib import Path
from typing import List, Tuple
import math

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# Type aliases
Point  = Tuple[float, float]          # normalised (x, y) in [0,1]
Stroke = List[Point]


# ─── Configuration ─────────────────────────────────────────────────────────────

class Phase2Config:
    # Minimum number of points a stroke must have to be kept
    MIN_STROKE_LENGTH = 3

    # Douglas-Peucker simplification epsilon (normalised units; 0 = off)
    # Reduces point count while preserving shape fidelity
    SIMPLIFY_EPSILON = 0.002

    # Path-planner: how many nearest-stroke candidates to evaluate
    # (higher = better quality but slower; 1 = pure greedy NN)
    NN_CANDIDATES = 5

    # If True, also try reversing the candidate stroke to see if its
    # far endpoint is actually closer (bidirectional NN)
    BIDIRECTIONAL = True


# ─── Step 1 – Load skeleton image ──────────────────────────────────────────────

def load_skeleton(path: str) -> Tuple[np.ndarray, int, int]:
    """
    Load the skeleton image from Phase 1.
    Returns (binary_image, width, height).
    Image is white-background / black-lines → we invert to work on
    a black-background / white-skeleton internally.
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot open: {path}")
    h, w = img.shape
    log.info(f"Skeleton image: {w}×{h} px")

    # Phase 1 saves white-bg / black-lines; invert for contour tracing
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    return binary, w, h


# ─── Step 2 – Contour / stroke extraction ──────────────────────────────────────

def extract_strokes_from_skeleton(
    binary: np.ndarray,
    width: int,
    height: int,
    cfg: Phase2Config,
) -> List[Stroke]:
    """
    Trace connected white pixels in the skeleton into ordered polylines.

    Strategy:
      - Find all contours with cv2.findContours (handles closed loops).
      - Additionally scan for any remaining isolated pixels not captured
        by contours and add them as single-point strokes.
    """
    strokes: List[Stroke] = []

    # ── 2a. Contour tracing ────────────────────────────────────────────
    contours, _ = cv2.findContours(
        binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    for cnt in contours:
        if len(cnt) < cfg.MIN_STROKE_LENGTH:
            continue
        # cnt shape: (N, 1, 2) → squeeze to (N, 2)
        pts = cnt.squeeze(axis=1)
        if pts.ndim == 1:          # single point edge case
            pts = pts[np.newaxis, :]
        stroke = _normalise_points(pts, width, height)
        stroke = _simplify_stroke(stroke, cfg.SIMPLIFY_EPSILON)
        if len(stroke) >= 2:
            strokes.append(stroke)

    log.info(f"Contour extraction: {len(strokes)} strokes")

    # ── 2b. Walk remaining skeleton pixels using 8-connectivity BFS ───
    # Make a working copy; erase pixels already claimed by contours
    remaining = binary.copy()
    for cnt in contours:
        pts = cnt.squeeze(axis=1)
        if pts.ndim == 1:
            pts = pts[np.newaxis, :]
        for x, y in pts:
            remaining[y, x] = 0

    bfs_strokes = _bfs_trace(remaining, width, height, cfg)
    strokes.extend(bfs_strokes)
    log.info(f"After BFS pass: {len(strokes)} total strokes")

    return strokes


def _bfs_trace(
    binary: np.ndarray,
    width: int,
    height: int,
    cfg: Phase2Config,
) -> List[Stroke]:
    """
    Walk remaining lit pixels with a depth-first chain tracer.
    Produces ordered strokes for pixels not caught by cv2.findContours.
    """
    visited = np.zeros_like(binary, dtype=bool)
    strokes: List[Stroke] = []

    ys, xs = np.where(binary > 0)
    if len(ys) == 0:
        return strokes

    # Build neighbour lookup: 8-connectivity offsets
    nbrs = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    for sy, sx in zip(ys, xs):
        if visited[sy, sx]:
            continue

        # DFS to build a chain
        chain = []
        stack = [(sy, sx)]
        while stack:
            y, x = stack.pop()
            if visited[y, x]:
                continue
            visited[y, x] = True
            chain.append((x, y))
            for dy, dx in nbrs:
                ny, nx = y + dy, x + dx
                if (0 <= ny < binary.shape[0] and
                        0 <= nx < binary.shape[1] and
                        binary[ny, nx] > 0 and
                        not visited[ny, nx]):
                    stack.append((ny, nx))

        if len(chain) < cfg.MIN_STROKE_LENGTH:
            continue

        stroke = _normalise_points(np.array(chain), width, height)
        stroke = _simplify_stroke(stroke, cfg.SIMPLIFY_EPSILON)
        if len(stroke) >= 2:
            strokes.append(stroke)

    return strokes


def _normalise_points(
    pts: np.ndarray, width: int, height: int
) -> Stroke:
    """Convert pixel coordinates to normalised [0,1] space."""
    scale = max(width, height)          # uniform scale preserves aspect ratio
    return [
        (float(x) / scale, float(y) / scale)
        for x, y in pts
    ]


def _simplify_stroke(stroke: Stroke, epsilon: float) -> Stroke:
    """
    Douglas-Peucker polyline simplification.
    Operates in normalised space.
    """
    if epsilon <= 0 or len(stroke) < 3:
        return stroke

    pts = np.array(stroke, dtype=np.float32).reshape(-1, 1, 2)
    simplified = cv2.approxPolyDP(pts, epsilon, closed=False)
    return [(float(p[0][0]), float(p[0][1])) for p in simplified]


# ─── Step 3 – Path optimisation (Greedy Nearest-Neighbour TSP) ────────────────

def optimise_path(strokes: List[Stroke], cfg: Phase2Config) -> List[Stroke]:
    """
    Reorder strokes and optionally reverse them to minimise total
    pen-up (travel) distance using a greedy nearest-neighbour heuristic.

    Each stroke has two endpoints; we consider both orientations.
    """
    if not strokes:
        return strokes

    log.info(f"Optimising path for {len(strokes)} strokes …")

    remaining   = list(range(len(strokes)))
    ordered     = []
    pen_pos     = (0.0, 0.0)        # pen starts at origin

    # Precompute endpoints
    endpoints = [(s[0], s[-1]) for s in strokes]

    while remaining:
        best_idx  = None
        best_dist = math.inf
        best_rev  = False

        # Evaluate up to NN_CANDIDATES nearest by start point
        dists = []
        for i in remaining:
            d_fwd = _dist(pen_pos, endpoints[i][0])
            d_rev = _dist(pen_pos, endpoints[i][1]) if cfg.BIDIRECTIONAL else math.inf
            d_min = min(d_fwd, d_rev)
            dists.append((d_min, i, d_rev < d_fwd))

        dists.sort(key=lambda t: t[0])
        candidates = dists[:cfg.NN_CANDIDATES]

        for d, i, rev in candidates:
            if d < best_dist:
                best_dist = d
                best_idx  = i
                best_rev  = rev

        stroke = strokes[best_idx]
        if best_rev:
            stroke = list(reversed(stroke))

        ordered.append(stroke)
        pen_pos = stroke[-1]
        remaining.remove(best_idx)

    log.info("Path optimisation complete")
    return ordered


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ─── Step 4 – Compute statistics ───────────────────────────────────────────────

def compute_stats(strokes: List[Stroke]) -> dict:
    pen_up   = 0.0
    pen_down = 0.0
    prev_end: Point = (0.0, 0.0)

    for stroke in strokes:
        pen_up   += _dist(prev_end, stroke[0])
        for a, b in zip(stroke, stroke[1:]):
            pen_down += _dist(a, b)
        prev_end = stroke[-1]

    return {
        "pen_up_distance_norm":   round(pen_up,   6),
        "pen_down_distance_norm": round(pen_down, 6),
    }


# ─── Step 5 – Save SVG (intermediate, optional) ────────────────────────────────

def save_svg(strokes: List[Stroke], width: int, height: int,
             svg_path: str) -> None:
    """Save an SVG preview of the ordered strokes (pen-up as red, pen-down as black)."""
    vw, vh = width, height
    lines  = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {vw} {vh}" width="{vw}" height="{vh}">\n',
        f'  <rect width="100%" height="100%" fill="white"/>\n',
    ]

    scale  = max(width, height)
    prev_end: Point = (0.0, 0.0)

    for stroke in strokes:
        # Pen-up travel (red dashed line for debug)
        x0, y0 = prev_end[0] * scale, prev_end[1] * scale
        x1, y1 = stroke[0][0] * scale, stroke[0][1] * scale
        lines.append(
            f'  <line x1="{x0:.2f}" y1="{y0:.2f}" '
            f'x2="{x1:.2f}" y2="{y2:.2f}" '
            f'stroke="red" stroke-width="0.5" '
            f'stroke-dasharray="2,2" opacity="0.4"/>\n'
            .replace("y2", "y2")  # avoid confusion
        )

        # Pen-down stroke (black polyline)
        pts_str = " ".join(
            f"{p[0]*scale:.2f},{p[1]*scale:.2f}" for p in stroke
        )
        lines.append(
            f'  <polyline points="{pts_str}" '
            f'fill="none" stroke="black" stroke-width="1" '
            f'stroke-linecap="round" stroke-linejoin="round"/>\n'
        )
        prev_end = stroke[-1]

    lines.append("</svg>\n")
    Path(svg_path).write_text("".join(lines), encoding="utf-8")
    log.info(f"SVG preview → {svg_path}")


def save_svg_clean(strokes: List[Stroke], width: int, height: int,
                   svg_path: str) -> None:
    """Clean SVG (pen-down strokes only, no travel lines)."""
    scale = max(width, height)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">\n',
        f'  <rect width="100%" height="100%" fill="white"/>\n',
    ]
    for stroke in strokes:
        pts_str = " ".join(
            f"{p[0]*scale:.2f},{p[1]*scale:.2f}" for p in stroke
        )
        lines.append(
            f'  <polyline points="{pts_str}" '
            f'fill="none" stroke="black" stroke-width="1.2" '
            f'stroke-linecap="round" stroke-linejoin="round"/>\n'
        )
    lines.append("</svg>\n")
    Path(svg_path).write_text("".join(lines), encoding="utf-8")
    log.info(f"Clean SVG → {svg_path}")


# ─── Step 6 – Save JSON ────────────────────────────────────────────────────────

def save_json(
    strokes: List[Stroke],
    width: int,
    height: int,
    json_path: str,
) -> None:
    stats = compute_stats(strokes)

    payload = {
        "width_px":  width,
        "height_px": height,
        "total_strokes": len(strokes),
        "total_points":  sum(len(s) for s in strokes),
        **stats,
        "coordinate_space": "normalised [0,1] – uniform scale on longest axis",
        "strokes": [
            [[round(x, 6), round(y, 6)] for x, y in stroke]
            for stroke in strokes
        ],
    }

    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    log.info(
        f"JSON path saved → {json_path}\n"
        f"  strokes         : {payload['total_strokes']}\n"
        f"  total points    : {payload['total_points']}\n"
        f"  pen-down travel : {stats['pen_down_distance_norm']:.4f} (norm)\n"
        f"  pen-up travel   : {stats['pen_up_distance_norm']:.4f} (norm)"
    )


# ─── Main pipeline ─────────────────────────────────────────────────────────────

def run_phase2(
    skeleton_path: str,
    json_path: str,
    svg_path: str | None = None,
    cfg: Phase2Config = None,
) -> dict:
    """
    Full Phase-2 pipeline.

    Parameters
    ----------
    skeleton_path : path to the skeleton PNG from Phase 1
    json_path     : output path for the robot path JSON
    svg_path      : (optional) output path for SVG preview
    cfg           : Phase2Config (uses defaults if None)

    Returns
    -------
    dict : the JSON payload
    """
    if cfg is None:
        cfg = Phase2Config()

    binary, w, h = load_skeleton(skeleton_path)
    strokes       = extract_strokes_from_skeleton(binary, w, h, cfg)
    strokes       = optimise_path(strokes, cfg)

    if svg_path:
        save_svg_clean(strokes, w, h, svg_path)

    save_json(strokes, w, h, json_path)
    return json.loads(Path(json_path).read_text())


# ─── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 2 – Raster skeleton → SVG → optimised robot path JSON"
    )
    parser.add_argument("input",  help="Skeleton PNG from Phase 1")
    parser.add_argument("output", help="Output JSON path")
    parser.add_argument("--svg",  default=None,
                        help="(Optional) also save an SVG preview here")
    parser.add_argument("--epsilon",    type=float,
                        default=Phase2Config.SIMPLIFY_EPSILON,
                        help="Douglas-Peucker simplification epsilon (0=off)")
    parser.add_argument("--nn-cands",   type=int,
                        default=Phase2Config.NN_CANDIDATES,
                        help="Nearest-neighbour candidates to evaluate")
    parser.add_argument("--min-stroke", type=int,
                        default=Phase2Config.MIN_STROKE_LENGTH,
                        help="Minimum points per stroke to keep")
    args = parser.parse_args()

    cfg                     = Phase2Config()
    cfg.SIMPLIFY_EPSILON    = args.epsilon
    cfg.NN_CANDIDATES       = args.nn_cands
    cfg.MIN_STROKE_LENGTH   = args.min_stroke

    run_phase2(args.input, args.output, svg_path=args.svg, cfg=cfg)
