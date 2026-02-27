"""
Portrait Robot – Full Pipeline Runner (v7)
==========================================
Usage:
    python run_pipeline.py portrait.jpg --output-dir ./output --debug
"""
import argparse
import logging
from pathlib import Path

from phase1_edge_skeleton import Config as P1Config, run_phase1
from phase2_path_planner  import Phase2Config, run_phase2

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def run_pipeline(input_image, output_dir, debug=False,
                 # ── Phase 1 ──────────────────────────────────────────
                 max_dim             = P1Config.MAX_DIM,
                 mp_model            = P1Config.MP_MODEL_PATH,
                 mp_confidence       = P1Config.MP_CONFIDENCE,
                 pad_top             = P1Config.PADDING_TOP,
                 pad_sides           = P1Config.PADDING_SIDES,
                 pad_bottom          = P1Config.PADDING_BOTTOM,
                 spline_pts          = P1Config.SPLINE_POINTS,
                 spline_smooth       = P1Config.SPLINE_SMOOTHING,
                 draw_lower_lid      = P1Config.DRAW_LOWER_LID,
                 fdog_sigma_e        = P1Config.FDOG_SIGMA_E,
                 fdog_sigma_r        = P1Config.FDOG_SIGMA_R,
                 fdog_line_len       = P1Config.FDOG_LINE_LEN,
                 fdog_tau            = P1Config.FDOG_TAU,
                 fdog_low_t          = P1Config.FDOG_LOW_T,
                 fdog_high_t         = P1Config.FDOG_HIGH_T,
                 beard_shadow_thresh = P1Config.BEARD_SHADOW_THRESH,
                 beard_hatch_spacing = P1Config.BEARD_HATCH_SPACING,
                 beard_hatch_angle   = P1Config.BEARD_HATCH_ANGLE,
                 beard_adaptive_block= P1Config.BEARD_ADAPTIVE_BLOCK,
                 frangi_fine_max     = P1Config.FRANGI_FINE_MAX,
                 frangi_coarse_max   = P1Config.FRANGI_COARSE_MAX,
                 frangi_fine_thresh  = P1Config.FRANGI_FINE_THRESH,
                 frangi_min_contour  = P1Config.FRANGI_MIN_CONTOUR,
                 spur_iters          = P1Config.SPUR_ITERATIONS,
                 # ── Phase 2 ──────────────────────────────────────────
                 epsilon             = Phase2Config.SIMPLIFY_EPSILON,
                 nn_cands            = Phase2Config.NN_CANDIDATES,
                 min_stroke          = Phase2Config.MIN_STROKE_LENGTH):

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    skeleton_path = str(out / "skeleton.png")
    json_path     = str(out / "robot_path.json")
    svg_path      = str(out / "preview.svg")

    log.info("━━━  PHASE 1  ━━━")
    cfg                      = P1Config()
    cfg.MAX_DIM              = max_dim
    cfg.MP_MODEL_PATH        = mp_model
    cfg.MP_CONFIDENCE        = mp_confidence
    cfg.PADDING_TOP          = pad_top
    cfg.PADDING_SIDES        = pad_sides
    cfg.PADDING_BOTTOM       = pad_bottom
    cfg.SPLINE_POINTS        = spline_pts
    cfg.SPLINE_SMOOTHING     = spline_smooth
    cfg.DRAW_LOWER_LID       = draw_lower_lid
    cfg.FDOG_SIGMA_E         = fdog_sigma_e
    cfg.FDOG_SIGMA_R         = fdog_sigma_r
    cfg.FDOG_LINE_LEN        = fdog_line_len
    cfg.FDOG_TAU             = fdog_tau
    cfg.FDOG_LOW_T           = fdog_low_t
    cfg.FDOG_HIGH_T          = fdog_high_t
    cfg.BEARD_SHADOW_THRESH  = beard_shadow_thresh
    cfg.BEARD_HATCH_SPACING  = beard_hatch_spacing
    cfg.BEARD_HATCH_ANGLE    = beard_hatch_angle
    cfg.BEARD_ADAPTIVE_BLOCK = beard_adaptive_block
    cfg.FRANGI_FINE_MAX      = frangi_fine_max
    cfg.FRANGI_COARSE_MAX    = frangi_coarse_max
    cfg.FRANGI_FINE_THRESH   = frangi_fine_thresh
    cfg.FRANGI_MIN_CONTOUR   = frangi_min_contour
    cfg.SPUR_ITERATIONS      = spur_iters
    run_phase1(input_image, skeleton_path, debug=debug, cfg=cfg)

    log.info("━━━  PHASE 2  ━━━")
    p2cfg                   = Phase2Config()
    p2cfg.SIMPLIFY_EPSILON  = epsilon
    p2cfg.NN_CANDIDATES     = nn_cands
    p2cfg.MIN_STROKE_LENGTH = min_stroke
    result = run_phase2(skeleton_path, json_path, svg_path=svg_path, cfg=p2cfg)

    log.info(f"━━━  DONE  ━━━\n"
             f"  skeleton → {skeleton_path}\n"
             f"  JSON     → {json_path}\n"
             f"  SVG      → {svg_path}\n"
             f"  strokes  : {result['total_strokes']}\n"
             f"  points   : {result['total_points']}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Portrait Robot – full pipeline v7")
    p.add_argument("input")
    p.add_argument("--output-dir",           default="./output")
    p.add_argument("--debug",                action="store_true")

    g = p.add_argument_group("Bbox")
    g.add_argument("--max-dim",              type=int,   default=P1Config.MAX_DIM)
    g.add_argument("--mp-model",             type=str,   default=P1Config.MP_MODEL_PATH)
    g.add_argument("--mp-confidence",        type=float, default=P1Config.MP_CONFIDENCE)
    g.add_argument("--pad-top",              type=float, default=P1Config.PADDING_TOP)
    g.add_argument("--pad-sides",            type=float, default=P1Config.PADDING_SIDES)
    g.add_argument("--pad-bottom",           type=float, default=P1Config.PADDING_BOTTOM)

    g = p.add_argument_group("Landmarks")
    g.add_argument("--spline-pts",           type=int,   default=P1Config.SPLINE_POINTS)
    g.add_argument("--spline-smooth",        type=float, default=P1Config.SPLINE_SMOOTHING)
    g.add_argument("--draw-lower-lid",       action="store_true")

    g = p.add_argument_group("FDoG")
    g.add_argument("--fdog-sigma-e",         type=float, default=P1Config.FDOG_SIGMA_E)
    g.add_argument("--fdog-sigma-r",         type=float, default=P1Config.FDOG_SIGMA_R)
    g.add_argument("--fdog-line-len",        type=int,   default=P1Config.FDOG_LINE_LEN)
    g.add_argument("--fdog-tau",             type=float, default=P1Config.FDOG_TAU)
    g.add_argument("--fdog-low-t",           type=float, default=P1Config.FDOG_LOW_T)
    g.add_argument("--fdog-high-t",          type=float, default=P1Config.FDOG_HIGH_T)

    g = p.add_argument_group("Beard")
    g.add_argument("--beard-shadow-thresh",  type=int,   default=P1Config.BEARD_SHADOW_THRESH)
    g.add_argument("--beard-hatch-spacing",  type=int,   default=P1Config.BEARD_HATCH_SPACING)
    g.add_argument("--beard-hatch-angle",    type=float, default=P1Config.BEARD_HATCH_ANGLE)
    g.add_argument("--beard-adaptive-block", type=int,   default=P1Config.BEARD_ADAPTIVE_BLOCK)

    g = p.add_argument_group("Hair (Frangi)")
    g.add_argument("--frangi-fine-max",      type=float, default=P1Config.FRANGI_FINE_MAX)
    g.add_argument("--frangi-coarse-max",    type=float, default=P1Config.FRANGI_COARSE_MAX)
    g.add_argument("--frangi-fine-thresh",   type=float, default=P1Config.FRANGI_FINE_THRESH)
    g.add_argument("--frangi-min-cnt",       type=int,   default=P1Config.FRANGI_MIN_CONTOUR)

    g = p.add_argument_group("Misc")
    g.add_argument("--spur-iters",           type=int,   default=P1Config.SPUR_ITERATIONS)
    g.add_argument("--epsilon",              type=float, default=Phase2Config.SIMPLIFY_EPSILON)
    g.add_argument("--nn-cands",             type=int,   default=Phase2Config.NN_CANDIDATES)
    g.add_argument("--min-stroke",           type=int,   default=Phase2Config.MIN_STROKE_LENGTH)

    args = p.parse_args()

    run_pipeline(
        input_image          = args.input,
        output_dir           = args.output_dir,
        debug                = args.debug,
        max_dim              = args.max_dim,
        mp_model             = args.mp_model,
        mp_confidence        = args.mp_confidence,
        pad_top              = args.pad_top,
        pad_sides            = args.pad_sides,
        pad_bottom           = args.pad_bottom,
        spline_pts           = args.spline_pts,
        spline_smooth        = args.spline_smooth,
        draw_lower_lid       = args.draw_lower_lid,
        fdog_sigma_e         = args.fdog_sigma_e,
        fdog_sigma_r         = args.fdog_sigma_r,
        fdog_line_len        = args.fdog_line_len,
        fdog_tau             = args.fdog_tau,
        fdog_low_t           = args.fdog_low_t,
        fdog_high_t          = args.fdog_high_t,
        beard_shadow_thresh  = args.beard_shadow_thresh,
        beard_hatch_spacing  = args.beard_hatch_spacing,
        beard_hatch_angle    = args.beard_hatch_angle,
        beard_adaptive_block = args.beard_adaptive_block,
        frangi_fine_max      = args.frangi_fine_max,
        frangi_coarse_max    = args.frangi_coarse_max,
        frangi_fine_thresh   = args.frangi_fine_thresh,
        frangi_min_contour   = args.frangi_min_cnt,
        spur_iters           = args.spur_iters,
        epsilon              = args.epsilon,
        nn_cands             = args.nn_cands,
        min_stroke           = args.min_stroke,
    )