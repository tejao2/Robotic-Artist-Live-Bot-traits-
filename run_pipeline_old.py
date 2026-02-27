"""
Portrait Robot – Full Pipeline Runner (v4)
==========================================
Runs Phase 1 (MediaPipe landmark-driven edge detection) and
Phase 2 (path planning → JSON) back-to-back.

Usage
-----
    python run_pipeline.py portrait.jpg --output-dir ./output --debug

Outputs written to --output-dir:
    skeleton.png                  ← Phase 1 result
    skeleton_debug_mosaic.png     ← 8-panel debug view (if --debug)
    robot_path.json               ← Final robot path (normalised XY strokes)
    preview.svg                   ← SVG visualisation of the path
"""

import argparse
import logging
from pathlib import Path

from phase1_edge_skeleton import Config as P1Config, run_phase1
from phase2_path_planner  import Phase2Config, run_phase2

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger(__name__)


def run_pipeline(
    input_image:    str,
    output_dir:     str,
    debug:          bool  = False,
    # ── Phase-1 overrides ──────────────────────────────────────────
    max_dim:        int   = P1Config.MAX_DIM,
    mp_model:       str   = P1Config.MP_MODEL_PATH,
    mp_confidence:  float = P1Config.MP_DETECTION_CONFIDENCE,
    beard_ms_sr:    int   = P1Config.BEARD_MEANSHIFT_SR,
    beard_min_cnt:  int   = P1Config.BEARD_MIN_CONTOUR,
    hair_threshold: int   = P1Config.HAIR_THRESHOLD,
    hair_angles:    int   = P1Config.HAIR_GABOR_ANGLES,
    spur_iters:     int   = P1Config.SPUR_ITERATIONS,
    # ── Phase-2 overrides ──────────────────────────────────────────
    epsilon:        float = Phase2Config.SIMPLIFY_EPSILON,
    nn_cands:       int   = Phase2Config.NN_CANDIDATES,
    min_stroke:     int   = Phase2Config.MIN_STROKE_LENGTH,
) -> dict:

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    skeleton_path = str(out / "skeleton.png")
    json_path     = str(out / "robot_path.json")
    svg_path      = str(out / "preview.svg")

    # ── Phase 1 ────────────────────────────────────────────────────
    log.info("━━━  PHASE 1 – MediaPipe landmark detection & skeletonization  ━━━")
    p1cfg                         = P1Config()
    p1cfg.MAX_DIM                 = max_dim
    p1cfg.MP_MODEL_PATH           = mp_model
    p1cfg.MP_DETECTION_CONFIDENCE = mp_confidence
    p1cfg.BEARD_MEANSHIFT_SR      = beard_ms_sr
    p1cfg.BEARD_MIN_CONTOUR       = beard_min_cnt
    p1cfg.HAIR_THRESHOLD          = hair_threshold
    p1cfg.HAIR_GABOR_ANGLES       = hair_angles
    p1cfg.SPUR_ITERATIONS         = spur_iters
    run_phase1(input_image, skeleton_path, debug=debug, cfg=p1cfg)

    # ── Phase 2 ────────────────────────────────────────────────────
    log.info("━━━  PHASE 2 – Path planning & JSON export  ━━━")
    p2cfg                   = Phase2Config()
    p2cfg.SIMPLIFY_EPSILON  = epsilon
    p2cfg.NN_CANDIDATES     = nn_cands
    p2cfg.MIN_STROKE_LENGTH = min_stroke
    result = run_phase2(skeleton_path, json_path, svg_path=svg_path, cfg=p2cfg)

    log.info(
        "━━━  DONE  ━━━\n"
        f"  skeleton  → {skeleton_path}\n"
        f"  path JSON → {json_path}\n"
        f"  SVG view  → {svg_path}\n"
        f"  strokes   : {result['total_strokes']}\n"
        f"  points    : {result['total_points']}\n"
        f"  pen-down  : {result['pen_down_distance_norm']:.4f} (norm)\n"
        f"  pen-up    : {result['pen_up_distance_norm']:.4f} (norm)"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Portrait Robot – image → skeleton → robot path JSON"
    )

    # ── I/O ────────────────────────────────────────────────────────
    parser.add_argument("input",
                        help="Portrait image (JPG, PNG, …)")
    parser.add_argument("--output-dir", default="./output",
                        help="Directory for all outputs (default: ./output)")
    parser.add_argument("--debug", action="store_true",
                        help="Save 8-panel Phase-1 debug mosaic")

    # ── Phase-1 params ─────────────────────────────────────────────
    g1 = parser.add_argument_group("Phase 1 – MediaPipe & region detection")
    g1.add_argument("--max-dim",        type=int,   default=P1Config.MAX_DIM,
                    help=f"Resize longest side to this px (default {P1Config.MAX_DIM}, 0=off)")
    g1.add_argument("--mp-model",       type=str,   default=P1Config.MP_MODEL_PATH,
                    help="Path to face_landmarker.task model (auto-downloaded if missing)")
    g1.add_argument("--mp-confidence",  type=float, default=P1Config.MP_DETECTION_CONFIDENCE,
                    help=f"MediaPipe detection confidence (default {P1Config.MP_DETECTION_CONFIDENCE})")
    g1.add_argument("--beard-ms-sr",    type=int,   default=P1Config.BEARD_MEANSHIFT_SR,
                    help=f"Beard mean-shift colour radius (default {P1Config.BEARD_MEANSHIFT_SR})")
    g1.add_argument("--beard-min-cnt",  type=int,   default=P1Config.BEARD_MIN_CONTOUR,
                    help=f"Beard min contour length (default {P1Config.BEARD_MIN_CONTOUR})")
    g1.add_argument("--hair-threshold", type=int,   default=P1Config.HAIR_THRESHOLD,
                    help=f"Gabor response threshold for hair (default {P1Config.HAIR_THRESHOLD})")
    g1.add_argument("--hair-angles",    type=int,   default=P1Config.HAIR_GABOR_ANGLES,
                    help=f"Gabor filter orientations (default {P1Config.HAIR_GABOR_ANGLES})")
    g1.add_argument("--spur-iters",     type=int,   default=P1Config.SPUR_ITERATIONS,
                    help=f"Spur pruning iterations (default {P1Config.SPUR_ITERATIONS})")

    # ── Phase-2 params ─────────────────────────────────────────────
    g2 = parser.add_argument_group("Phase 2 – Path planning")
    g2.add_argument("--epsilon",    type=float, default=Phase2Config.SIMPLIFY_EPSILON,
                    help=f"Douglas-Peucker simplification epsilon (default {Phase2Config.SIMPLIFY_EPSILON})")
    g2.add_argument("--nn-cands",   type=int,   default=Phase2Config.NN_CANDIDATES,
                    help=f"Nearest-neighbour candidates (default {Phase2Config.NN_CANDIDATES})")
    g2.add_argument("--min-stroke", type=int,   default=Phase2Config.MIN_STROKE_LENGTH,
                    help=f"Min points per stroke (default {Phase2Config.MIN_STROKE_LENGTH})")

    args = parser.parse_args()

    run_pipeline(
        input_image    = args.input,
        output_dir     = args.output_dir,
        debug          = args.debug,
        max_dim        = args.max_dim,
        mp_model       = args.mp_model,
        mp_confidence  = args.mp_confidence,
        beard_ms_sr    = args.beard_ms_sr,
        beard_min_cnt  = args.beard_min_cnt,
        hair_threshold = args.hair_threshold,
        hair_angles    = args.hair_angles,
        spur_iters     = args.spur_iters,
        epsilon        = args.epsilon,
        nn_cands       = args.nn_cands,
        min_stroke     = args.min_stroke,
    )