"""
Phase 1 v7: Likeness-Preserving Portrait Sketching
====================================================

Three targeted fixes over v6:

  1. SELECTIVE LANDMARK RENDERING  (replaces full closed-loop drawing)
     - Lips:      only the lip parting line (inner contour upper edge)
                  + a short shadow curve under the bottom lip centre
     - Eyes:      upper lash line drawn thick; lower lid omitted
     - Nose:      NO bridge line. Only nostrils + a short undertip shadow
     - Face oval: broken at the top (let FDoG handle jaw shadow)
                  only the jaw arc is drawn, not the full loop

  2. BEARD / SHADOW TEXTURE PASS  (new layer)
     - A dedicated beard mask is built from lower-face landmarks
       (below nose tip, inside face oval)
     - Inside this mask, adaptive thresholding finds high-frequency
       dark regions (beard stubble, shadow) without pre-blurring
     - The darkest regions (intensity shadow map) generate a
       hatching pattern: parallel lines at ~45° spaced to match
       beard density, clipped to the shadow mask
     - Result: the beard reads as a filled dark region rather than
       a blank lower face

  3. MULTI-SCALE FRANGI + BOUNDARY COMBINATION  (replaces single-scale)
     - Fine sigmas (1–3 px) detect individual hair strands inside the
       hair mask
     - Coarse sigmas (4–8 px) capture major hair clumps
     - Both responses are OR-combined with the hair boundary
       (detected by Canny on the hair mask edge)
     - This gives both internal strand texture AND the outer silhouette
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.filters import frangi
from scipy.interpolate import splprep, splev
from pathlib import Path
import argparse
import logging
from dataclasses import dataclass, field
from typing import List

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _MP_AVAILABLE = True
except ImportError:
    _MP_AVAILABLE = False
    log.error("mediapipe not installed.  pip install mediapipe")


# ─── Landmark index groups ────────────────────────────────────────────────────

class LM:
    # Full face oval — we'll use only the LOWER arc (jaw)
    FACE_OVAL_FULL = [10,338,297,332,284,251,389,356,454,323,361,288,
                      397,365,379,378,400,377,152,148,176,149,150,136,
                      172,58,132,93,234,127,162,21,54,103,67,109,10]

    # Just the jaw arc: from left temple down through chin to right temple
    # indices 7 → 28 of the oval list (the bottom portion)
    JAWLINE = [356,454,323,361,288,397,365,379,378,400,377,
               152,148,176,149,150,136,172,58,132,93,234,127]

    # Upper eyelid lash lines only (defines the eye shape most)
    LEFT_EYE_UPPER  = [263,466,388,387,386,385,384,398,362]
    RIGHT_EYE_UPPER = [133,173,157,158,159,160,161,246,33]

    # Lower lids (very sparse — drawn lightly or omitted)
    LEFT_EYE_LOWER  = [362,382,381,380,374,373,390,249,263]
    RIGHT_EYE_LOWER = [33,7,163,144,145,153,154,155,133]

    LEFT_IRIS       = [474,475,476,477]
    RIGHT_IRIS      = [469,470,471,472]

    LEFT_BROW       = [336,296,334,293,300,276,283,282,295,285]
    RIGHT_BROW      = [70,63,105,66,107,55,65,52,53,46]

    # Nostrils only — NO bridge line
    LEFT_NOSTRIL    = [358,429,420,432,422,424,418,421,200,201,194,204]
    RIGHT_NOSTRIL   = [129,209,198,212,202,204,194,201,200,204,202,212]

    # Undertip shadow: a short arc at the base of the nose
    NOSE_BASE       = [2,326,2,97,2]   # short arc under nose tip

    # Lip parting line: where upper and lower lip meet
    # Upper edge of the inner lip contour = the crease line
    LIP_PART_UPPER  = [78,95,88,178,87,14,317,402,318,324,308]  # inner upper
    LIP_PART_LOWER  = [78,191,80,81,82,13,312,311,310,415,308]  # inner lower

    # Bottom lip shadow: centre section of the bottom outer lip
    BOTTOM_LIP_SHADOW = [17,314,405,321]   # short arc, centre-bottom of lower lip

    # Beard zone boundary: lower face below the nose
    # We use the lower portion of the face oval + nose base
    LOWER_FACE_BOUNDARY = [2,97,2,326,2]   # nose base points
    # Nose tip landmark for beard mask cutoff
    NOSE_TIP_IDX    = 4   # landmark index of nose tip


# ─── Config ───────────────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── Bounding box ─────────────────────────────────────────────────
    PADDING_TOP:    float = 0.65
    PADDING_SIDES:  float = 0.35
    PADDING_BOTTOM: float = 0.20

    # ── Spline ───────────────────────────────────────────────────────
    SPLINE_POINTS:      int   = 200
    SPLINE_SMOOTHING:   float = 0.0

    # ── Landmark rendering ───────────────────────────────────────────
    LM_THICK_UPPER_LID: int   = 2     # upper eyelid line width (thicker = more defined)
    LM_THICK_DEFAULT:   int   = 1     # all other landmark lines
    DRAW_LOWER_LID:     bool  = False # lower eyelid — usually best left off

    # ── FDoG face edges ──────────────────────────────────────────────
    FDOG_SIGMA_E:       float = 1.0
    FDOG_SIGMA_R:       float = 3.0
    FDOG_ETF_ITERS:     int   = 3
    FDOG_LINE_LEN:      int   = 10
    FDOG_TAU:           float = 0.97
    FDOG_LOW_T:         float = 0.05
    FDOG_HIGH_T:        float = 0.20

    # ── Beard / shadow texture pass ──────────────────────────────────
    BEARD_SHADOW_THRESH:    int   = 80    # pixel intensity below this = shadow/beard
    BEARD_HATCH_SPACING:    int   = 4     # pixels between hatch lines
    BEARD_HATCH_ANGLE:      float = 45.0  # degrees
    BEARD_ADAPTIVE_BLOCK:   int   = 11    # adaptive threshold block size (odd)
    BEARD_ADAPTIVE_C:       int   = 4     # adaptive threshold constant

    # ── Frangi hair ──────────────────────────────────────────────────
    FRANGI_FINE_MIN:    float = 1.0   # fine scale: catches individual strands
    FRANGI_FINE_MAX:    float = 3.0
    FRANGI_COARSE_MIN:  float = 4.0   # coarse scale: catches major clumps
    FRANGI_COARSE_MAX:  float = 8.0
    FRANGI_SCALE_STEP:  float = 1.0
    FRANGI_BETA:        float = 0.5
    FRANGI_GAMMA_F:     float = 15.0
    FRANGI_FINE_THRESH: float = 0.01  # lower = more fine strands
    FRANGI_COARSE_THRESH: float = 0.02
    FRANGI_MIN_CONTOUR: int   = 20
    HAIR_BOUNDARY_CANNY_LOW:  int = 30
    HAIR_BOUNDARY_CANNY_HIGH: int = 80

    # ── Spur pruning ─────────────────────────────────────────────────
    SPUR_ITERATIONS:    int   = 12

    # ── Misc ─────────────────────────────────────────────────────────
    MAX_DIM:            int   = 1024
    MP_MODEL_PATH:      str   = "face_landmarker.task"
    MP_CONFIDENCE:      float = 0.5


# ─── Model download ───────────────────────────────────────────────────────────

def ensure_model(path: str) -> str:
    if Path(path).exists():
        return path
    url = ("https://storage.googleapis.com/mediapipe-models/"
           "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
    log.info(f"Downloading model → {path}")
    import urllib.request
    urllib.request.urlretrieve(url, path)
    return path


# ─── Load ────────────────────────────────────────────────────────────────────

def load_image(path: str, max_dim: int) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot open: {path}")
    h, w = img.shape[:2]
    if max_dim > 0 and max(h, w) > max_dim:
        s = max_dim / max(h, w)
        img = cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
    log.info(f"Loaded {img.shape[1]}×{img.shape[0]} px")
    return img


# ─── MediaPipe ───────────────────────────────────────────────────────────────

def run_mediapipe(img: np.ndarray, cfg: Config):
    if not _MP_AVAILABLE:
        raise RuntimeError("mediapipe not installed")
    model_path = ensure_model(cfg.MP_MODEL_PATH)
    options    = mp_vision.FaceLandmarkerOptions(
        base_options                  = mp_python.BaseOptions(model_asset_path=model_path),
        running_mode                  = mp_vision.RunningMode.IMAGE,
        num_faces                     = 1,
        min_face_detection_confidence = cfg.MP_CONFIDENCE,
        min_face_presence_confidence  = cfg.MP_CONFIDENCE,
        min_tracking_confidence       = cfg.MP_CONFIDENCE,
        output_face_blendshapes       = False,
        output_facial_transformation_matrixes = False,
    )
    h, w     = img.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    with mp_vision.FaceLandmarker.create_from_options(options) as det:
        result = det.detect(mp_image)
    if not result.face_landmarks:
        raise RuntimeError("No face detected.")

    lms  = result.face_landmarks[0]
    xs   = [lm.x*w for lm in lms]; ys = [lm.y*h for lm in lms]
    fx0, fy0 = int(min(xs)), int(min(ys))
    fx1, fy1 = int(max(xs)), int(max(ys))
    fw, fh   = fx1-fx0, fy1-fy0
    x0 = max(0, fx0 - int(fw*cfg.PADDING_SIDES))
    y0 = max(0, fy0 - int(fh*cfg.PADDING_TOP))
    x1 = min(w, fx1 + int(fw*cfg.PADDING_SIDES))
    y1 = min(h, fy1 + int(fh*cfg.PADDING_BOTTOM))
    crop = img[y0:y1, x0:x1].copy()
    ch, cw = crop.shape[:2]

    crop_mp = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    with mp_vision.FaceLandmarker.create_from_options(options) as det:
        cr = det.detect(crop_mp)

    if cr.face_landmarks:
        landmarks = cr.face_landmarks[0]
    else:
        log.warning("Crop re-detection failed, reprojecting")
        class _LM:
            def __init__(self,x,y,z=0): self.x,self.y,self.z=x,y,z
        landmarks = [_LM((lm.x*w-x0)/cw,(lm.y*h-y0)/ch,lm.z) for lm in lms]

    log.info(f"Crop {cw}×{ch}  landmarks: {len(landmarks)}")
    return landmarks, crop


# ─── Masks ───────────────────────────────────────────────────────────────────

def build_masks(landmarks, crop: np.ndarray):
    """
    Returns face_mask, hair_mask, beard_mask.
    beard_mask = face oval below the nose tip.
    """
    ch, cw = crop.shape[:2]

    def px(idx):
        return int(landmarks[idx].x*cw), int(landmarks[idx].y*ch)

    # Face oval
    oval_pts  = np.array([px(i) for i in LM.FACE_OVAL_FULL], dtype=np.int32)
    face_mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.fillPoly(face_mask, [oval_pts], 255)

    # Hair = crop minus face oval
    hair_mask = cv2.bitwise_not(face_mask)

    # Beard = face oval below nose tip y-coordinate
    nose_y    = px(LM.NOSE_TIP_IDX)[1]
    beard_mask = face_mask.copy()
    beard_mask[:nose_y, :] = 0   # zero everything above nose tip

    return face_mask, hair_mask, beard_mask


# ─── B-Spline helpers ────────────────────────────────────────────────────────

def _spline(points: np.ndarray, n: int, closed: bool, s: float) -> np.ndarray:
    if len(points) < 4:
        return points.astype(np.float32)
    pts = points.astype(np.float32)
    if closed:
        pts = np.vstack([pts, pts[0]])
    try:
        tck, _ = splprep([pts[:,0], pts[:,1]], s=s, per=closed, k=min(3,len(pts)-1))
        x, y   = splev(np.linspace(0,1,n), tck)
        return np.column_stack([x,y]).astype(np.float32)
    except Exception:
        return pts


def _draw_spline(canvas, points, n, closed, s, thickness):
    curve = _spline(points, n, closed, s)
    ipts  = curve.astype(np.int32).reshape(-1,1,2)
    # LINE_8 (not LINE_AA): antialiased lines produce grey pixels that
    # after binarisation become thick filled blobs on narrow features.
    cv2.polylines(canvas, [ipts], isClosed=closed,
                  color=255, thickness=thickness, lineType=cv2.LINE_8)


# ─── SELECTIVE landmark rendering ────────────────────────────────────────────

def draw_landmark_strokes(landmarks, crop: np.ndarray, cfg: Config) -> np.ndarray:
    """
    Selective landmark rendering — only the lines that define likeness:

    EYES:   upper lash line ONLY (thick). Lower lid omitted or very faint.
            Iris circle gives the eye shape.
    NOSE:   nostrils only + a short under-tip shadow arc.
            The bridge line is removed — it creates a hard geometric
            ridge that destroys likeness.
    LIPS:   the parting line (where lips meet) + a short bottom-lip
            shadow arc. No full outer contour — that creates a
            "lipstick" coloring-book effect.
    BROWS:  full spline (they strongly define identity).
    FACE:   only the jaw arc from ear to ear — NOT a closed loop.
            The top of the face oval is left open so the hair region
            blends naturally.
    """
    ch, cw = crop.shape[:2]
    canvas = np.zeros((ch, cw), dtype=np.uint8)
    n  = cfg.SPLINE_POINTS
    s  = cfg.SPLINE_SMOOTHING
    t  = cfg.LM_THICK_DEFAULT
    tl = cfg.LM_THICK_UPPER_LID

    def px(idx):
        return int(landmarks[idx].x*cw), int(landmarks[idx].y*ch)

    def pts(indices):
        return np.array([px(i) for i in indices], dtype=np.int32)

    # ── Jawline only (open arc — NOT closed face oval) ────────────────
    _draw_spline(canvas, pts(LM.JAWLINE), n, closed=False, s=s, thickness=1)

    # ── Upper eyelids — thickness=1, open arc, no fill ────────────────
    # LINE_8 (not LINE_AA) avoids grey antialiasing pixels that
    # look white in preview but render as filled blobs after binarisation.
    _draw_spline(canvas, pts(LM.LEFT_EYE_UPPER),  n, closed=False, s=s, thickness=1)
    _draw_spline(canvas, pts(LM.RIGHT_EYE_UPPER), n, closed=False, s=s, thickness=1)

    # ── Lower eyelids — optional ──────────────────────────────────────
    if cfg.DRAW_LOWER_LID:
        _draw_spline(canvas, pts(LM.LEFT_EYE_LOWER),  n, closed=False, s=s, thickness=1)
        _draw_spline(canvas, pts(LM.RIGHT_EYE_LOWER), n, closed=False, s=s, thickness=1)

    # ── Iris: hollow circle, thickness=1, no fill ─────────────────────
    for iris_idx in [LM.LEFT_IRIS, LM.RIGHT_IRIS]:
        ip = pts(iris_idx)
        cx = int(ip[:,0].mean()); cy = int(ip[:,1].mean())
        r  = max(2, int(np.mean(np.hypot(ip[:,0]-cx, ip[:,1]-cy))))
        cv2.circle(canvas, (cx, cy), r, 255, thickness=1)  # hollow, no LINE_AA

    # ── Eyebrows: 5-point subsampled single spline, thickness=1 ──────
    for brow_pts in [pts(LM.LEFT_BROW), pts(LM.RIGHT_BROW)]:
        idx    = np.round(np.linspace(0, len(brow_pts)-1, 5)).astype(int)
        sparse = brow_pts[idx]
        _draw_spline(canvas, sparse, n, closed=False, s=s, thickness=1)

    # ── Nostrils only — NO bridge line ───────────────────────────────
    _draw_spline(canvas, pts(LM.LEFT_NOSTRIL),  n, closed=True, s=s, thickness=t)
    _draw_spline(canvas, pts(LM.RIGHT_NOSTRIL), n, closed=True, s=s, thickness=t)

    # ── Nose undertip shadow arc ──────────────────────────────────────
    # Use the bottom of the nose: landmarks 2 (columella base),
    # 326 (right alar), 97 (left alar) — a short 3-point arc
    undertip = pts([98, 97, 2, 326, 327])
    _draw_spline(canvas, undertip, 60, closed=False, s=s, thickness=t)

    # ── Lip parting line: where upper and lower lip meet ─────────────
    # This is the single most important line for lip likeness.
    # Draw both the upper and lower edge of the parting gap.
    _draw_spline(canvas, pts(LM.LIP_PART_UPPER), n, closed=False, s=s, thickness=t)
    _draw_spline(canvas, pts(LM.LIP_PART_LOWER), n, closed=False, s=s, thickness=t)

    # ── Bottom lip shadow arc (short centre curve only) ───────────────
    _draw_spline(canvas, pts(LM.BOTTOM_LIP_SHADOW), 60, closed=False, s=s, thickness=t)

    log.info(f"Selective landmarks: {np.count_nonzero(canvas)} px")
    return canvas


# ─── FDoG face edges ─────────────────────────────────────────────────────────

def _compute_etf(gray, n_iters):
    gx  = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
    gy  = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)
    mag = np.sqrt(gx**2 + gy**2) + 1e-8
    tx, ty = -gy/mag, gx/mag
    for _ in range(n_iters):
        tx_s = cv2.GaussianBlur(tx*mag, (5,5), 1.0)
        ty_s = cv2.GaussianBlur(ty*mag, (5,5), 1.0)
        m    = np.sqrt(tx_s**2+ty_s**2)+1e-8
        tx, ty = tx_s/m, ty_s/m
    return tx, ty


def _fdog_response(gray, tx, ty, se, sr, ll, tau):
    h, w  = gray.shape
    img_f = gray.astype(np.float32)/255.0
    t_vals = np.arange(-ll, ll+1, dtype=np.float32)
    we = np.exp(-t_vals**2/(2*se**2)); we /= we.sum()
    wr = np.exp(-t_vals**2/(2*sr**2)); wr /= wr.sum()
    xs, ys = np.meshgrid(np.arange(w,dtype=np.float32),
                          np.arange(h,dtype=np.float32))
    ae = np.zeros((h,w),dtype=np.float32)
    ar = np.zeros((h,w),dtype=np.float32)
    for i, t in enumerate(t_vals):
        sx = np.clip(xs+t*tx, 0, w-1).astype(np.float32)
        sy = np.clip(ys+t*ty, 0, h-1).astype(np.float32)
        samp = cv2.remap(img_f, sx, sy, cv2.INTER_LINEAR, cv2.BORDER_REPLICATE)
        ae += samp*we[i]; ar += samp*wr[i]
    return ae - tau*ar


def _hysteresis(resp, lo, hi):
    mx     = resp.max()+1e-8
    strong = (resp > hi*mx).astype(np.uint8)*255
    weak   = ((resp > lo*mx)&(resp <= hi*mx)).astype(np.uint8)*255
    k      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    conn   = cv2.dilate(strong, k, iterations=2)
    return cv2.bitwise_or(strong, cv2.bitwise_and(weak, conn))


def detect_face_edges(crop: np.ndarray, face_mask: np.ndarray, cfg: Config) -> np.ndarray:
    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # ── Bilateral filter: "digital makeup" ───────────────────────────
    # A bilateral filter smooths flat regions (skin, pores, subtle
    # gradients) while PRESERVING sharp edges (jawline, nasolabial
    # folds, eye socket shadow). Without this, FDoG picks up every
    # pore and produces the cracked/noise look.
    # d=9:        9px neighbourhood diameter
    # sigmaColor=75: colours within 75 units are blended (kills pores)
    # sigmaSpace=75: spatial weight (pixels up to 75px away influence each other)
    # Apply twice for a stronger effect without halo artifacts.
    gray  = cv2.bilateralFilter(gray, d=9,  sigmaColor=75, sigmaSpace=75)
    gray  = cv2.bilateralFilter(gray, d=9,  sigmaColor=75, sigmaSpace=75)

    # CLAHE after bilateral: boosts structural contrast on the now-smooth face
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray  = clahe.apply(gray)

    tx, ty = _compute_etf(gray, cfg.FDOG_ETF_ITERS)
    resp   = _fdog_response(gray, tx, ty, cfg.FDOG_SIGMA_E, cfg.FDOG_SIGMA_R,
                             cfg.FDOG_LINE_LEN, cfg.FDOG_TAU)
    edges  = _hysteresis(resp, cfg.FDOG_LOW_T, cfg.FDOG_HIGH_T)
    edges  = cv2.bitwise_and(edges, face_mask)
    log.info(f"FDoG face edges: {np.count_nonzero(edges)} px")
    return edges


# ─── Beard / shadow texture pass ─────────────────────────────────────────────

def _generate_hatch_mask(shape: tuple, spacing: int, angle_deg: float) -> np.ndarray:
    """
    Generate a full-image hatching pattern: parallel lines at `angle_deg`
    spaced `spacing` pixels apart.
    The pattern is then clipped to the beard shadow mask downstream.
    """
    h, w   = shape
    hatch  = np.zeros((h, w), dtype=np.uint8)
    angle  = np.radians(angle_deg)
    # Project each pixel onto the axis perpendicular to the hatch lines
    ys, xs = np.mgrid[0:h, 0:w]
    proj   = (xs * np.cos(angle) + ys * np.sin(angle)).astype(np.int32)
    hatch[proj % spacing == 0] = 255
    return hatch


def detect_beard_texture(crop: np.ndarray, beard_mask: np.ndarray,
                          cfg: Config) -> np.ndarray:
    """
    Beard and shadow rendering — two complementary layers:

    Layer 1: Adaptive threshold
      OpenCV's adaptiveThreshold finds locally dark regions (stubble,
      shadow) WITHOUT pre-blurring, so individual beard hairs survive.
      THRESH_BINARY_INV inverts so dark=255, used as a shadow map.

    Layer 2: Shadow-based hatching
      The beard area is divided into light and dark by a global intensity
      threshold. Dark regions (dense beard / shadow) get a hatching
      overlay at BEARD_HATCH_ANGLE. This creates the visual impression
      of filled shadow that a human artist would draw as cross-hatching.

    Both layers are masked to beard_mask and OR-combined.
    """
    ch, cw = crop.shape[:2]
    canvas = np.zeros((ch, cw), dtype=np.uint8)

    if not np.any(beard_mask):
        return canvas

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # ── Layer 1: adaptive threshold (finds dark hair pixels) ─────────
    # No pre-blur: we want individual stubble hairs
    adaptive = cv2.adaptiveThreshold(
        gray,
        maxValue    = 255,
        adaptiveMethod = cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType  = cv2.THRESH_BINARY_INV,
        blockSize   = cfg.BEARD_ADAPTIVE_BLOCK,
        C           = cfg.BEARD_ADAPTIVE_C,
    )
    adaptive = cv2.bitwise_and(adaptive, beard_mask)

    # ── Layer 2: shadow hatching in the darkest beard regions ────────
    # Build shadow mask: pixels below intensity threshold = shadow/beard
    shadow_map = np.zeros((ch, cw), dtype=np.uint8)
    shadow_map[gray < cfg.BEARD_SHADOW_THRESH] = 255
    shadow_map  = cv2.bitwise_and(shadow_map, beard_mask)

    # Generate diagonal hatch lines, clip to shadow map
    hatch       = _generate_hatch_mask((ch, cw),
                                        cfg.BEARD_HATCH_SPACING,
                                        cfg.BEARD_HATCH_ANGLE)
    hatch_layer = cv2.bitwise_and(hatch, shadow_map)

    # Also add a perpendicular hatch for denser shadow regions
    hatch2      = _generate_hatch_mask((ch, cw),
                                        cfg.BEARD_HATCH_SPACING,
                                        cfg.BEARD_HATCH_ANGLE + 90)
    # Use denser cross-hatch only for the darkest pixels
    very_dark   = np.zeros((ch, cw), dtype=np.uint8)
    very_dark[gray < cfg.BEARD_SHADOW_THRESH - 20] = 255
    very_dark   = cv2.bitwise_and(very_dark, beard_mask)
    hatch2_layer= cv2.bitwise_and(hatch2, very_dark)

    canvas = cv2.bitwise_or(adaptive, hatch_layer)
    canvas = cv2.bitwise_or(canvas,   hatch2_layer)

    log.info(f"Beard texture: {np.count_nonzero(canvas)} px")
    return canvas


# ─── Multi-scale Frangi hair ─────────────────────────────────────────────────

def detect_hair_strokes(crop: np.ndarray, hair_mask: np.ndarray,
                         cfg: Config) -> np.ndarray:
    """
    Multi-scale Frangi + hair boundary:

    Fine scale (1–3 px sigmas):
      Detects individual hair strands — thin tube-like structures.
      Low threshold to be sensitive to fine strands.

    Coarse scale (4–8 px sigmas):
      Detects major hair clumps and thick bundles.
      Slightly higher threshold to avoid blob false-positives.

    Boundary:
      Canny on the hair mask edge (the silhouette of the hair mass
      against the background). This captures the outer profile.

    All three are OR-combined, then contour-filtered for cleanliness.
    """
    ch, cw = crop.shape[:2]
    canvas = np.zeros((ch, cw), dtype=np.uint8)

    if not np.any(hair_mask):
        return canvas

    gray        = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_masked = cv2.bitwise_and(gray, hair_mask)
    gray_f      = gray_masked.astype(np.float64) / 255.0

    # ── Fine scale: individual strands ───────────────────────────────
    # black_ridges=True: hair is DARK on a lighter background.
    # With black_ridges=False the filter looks for bright tubes and will
    # only ever find the bright boundary between dark hair and light wall.
    fine_scales = np.arange(cfg.FRANGI_FINE_MIN,
                             cfg.FRANGI_FINE_MAX + cfg.FRANGI_SCALE_STEP,
                             cfg.FRANGI_SCALE_STEP)
    v_fine = frangi(gray_f, sigmas=fine_scales,
                    beta=cfg.FRANGI_BETA, gamma=cfg.FRANGI_GAMMA_F,
                    black_ridges=True)
    if v_fine.max() > 0:
        v_fine /= v_fine.max()
    fine_binary = (v_fine > cfg.FRANGI_FINE_THRESH).astype(np.uint8) * 255
    fine_binary = cv2.bitwise_and(fine_binary, hair_mask)

    # ── Coarse scale: major clumps ────────────────────────────────────
    coarse_scales = np.arange(cfg.FRANGI_COARSE_MIN,
                               cfg.FRANGI_COARSE_MAX + cfg.FRANGI_SCALE_STEP,
                               cfg.FRANGI_SCALE_STEP)
    v_coarse = frangi(gray_f, sigmas=coarse_scales,
                      beta=cfg.FRANGI_BETA, gamma=cfg.FRANGI_GAMMA_F,
                      black_ridges=True)
    if v_coarse.max() > 0:
        v_coarse /= v_coarse.max()
    coarse_binary = (v_coarse > cfg.FRANGI_COARSE_THRESH).astype(np.uint8) * 255
    coarse_binary = cv2.bitwise_and(coarse_binary, hair_mask)

    # ── Hair boundary: Canny on dilated hair mask edge ────────────────
    # Dilate hair mask slightly then detect its contour with Canny
    k        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    mask_edge= cv2.dilate(hair_mask, k, iterations=2)
    boundary = cv2.Canny(mask_edge, cfg.HAIR_BOUNDARY_CANNY_LOW,
                          cfg.HAIR_BOUNDARY_CANNY_HIGH)
    # Expand boundary back onto original image edges for clean silhouette
    hair_edge = cv2.Canny(gray_masked,
                           cfg.HAIR_BOUNDARY_CANNY_LOW,
                           cfg.HAIR_BOUNDARY_CANNY_HIGH)
    boundary  = cv2.bitwise_or(boundary, hair_edge)
    boundary  = cv2.bitwise_and(boundary, hair_mask)

    # ── Combine all three ─────────────────────────────────────────────
    combined = cv2.bitwise_or(fine_binary,  coarse_binary)
    combined = cv2.bitwise_or(combined,      boundary)

    # Close small gaps between nearby strands
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k)

    # Filter out very short contours
    cnts, _  = cv2.findContours(combined, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for cnt in cnts:
        if len(cnt) >= cfg.FRANGI_MIN_CONTOUR:
            cv2.drawContours(canvas, [cnt], -1, 255, 1)

    kept = len([c for c in cnts if len(c) >= cfg.FRANGI_MIN_CONTOUR])
    log.info(f"Frangi hair: fine={np.count_nonzero(fine_binary)} "
             f"coarse={np.count_nonzero(coarse_binary)} "
             f"boundary={np.count_nonzero(boundary)}  "
             f"kept {kept} contours")
    return canvas


# ─── Skeletonise + prune ─────────────────────────────────────────────────────

def skeletonize_and_prune(edges: np.ndarray, iters: int = 12, spur_iters: int = None) -> np.ndarray:
    n = spur_iters if spur_iters is not None else iters
    skel   = skeletonize(edges.astype(bool))
    binary = (skel * 255).astype(np.uint8)
    kernel = np.ones((3,3), dtype=np.uint8); kernel[1,1] = 0
    for _ in range(n):
        c = cv2.filter2D(binary, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        e = (binary==255)&(c==1)
        if not np.any(e): break
        binary[e] = 0
    log.info(f"Skeleton+prune → {np.count_nonzero(binary)} px")
    return binary


# ─── Debug mosaic ─────────────────────────────────────────────────────────────

def save_debug_mosaic(panels, labels, path):
    def to_bgr(img):
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim==2 else img
    target_h = panels[0].shape[0]
    out = []
    for img, label in zip(panels, labels):
        bgr = to_bgr(img.copy())
        ph, pw = bgr.shape[:2]
        scale  = target_h / ph
        p      = cv2.resize(bgr, (max(1,int(pw*scale)), target_h),
                             interpolation=cv2.INTER_AREA)
        cv2.putText(p, label, (8,28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0,200,255), 2)
        out.append(p)
    cv2.imwrite(path, np.hstack(out))
    log.info(f"Debug mosaic → {path}")


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run_phase1(input_path: str, output_path: str,
               debug: bool = False, cfg: Config = None) -> str:
    if cfg is None:
        cfg = Config()

    img                         = load_image(input_path, cfg.MAX_DIM)
    landmarks, crop             = run_mediapipe(img, cfg)
    face_mask, hair_mask, beard_mask = build_masks(landmarks, crop)

    # Layer A: selective B-spline landmarks
    # Skeletonize to guarantee exactly 1px-wide strokes — prevents any
    # accidental thick segments from becoming filled blobs on the robot.
    lm_layer    = draw_landmark_strokes(landmarks, crop, cfg)
    lm_layer    = skeletonize_and_prune(lm_layer, spur_iters=3)  # light prune only

    # Layer B: FDoG structural edges (face zone, NO pre-blur)
    fdog_layer  = detect_face_edges(crop, face_mask, cfg)
    fdog_layer  = skeletonize_and_prune(fdog_layer, cfg.SPUR_ITERATIONS)

    # Layer C: beard / shadow texture
    beard_layer = detect_beard_texture(crop, beard_mask, cfg)
    beard_layer = skeletonize_and_prune(beard_layer, cfg.SPUR_ITERATIONS)

    # Layer D: multi-scale Frangi + boundary hair
    hair_layer  = detect_hair_strokes(crop, hair_mask, cfg)
    hair_layer  = skeletonize_and_prune(hair_layer, cfg.SPUR_ITERATIONS)

    # Composite
    final = lm_layer.copy()
    for layer in [fdog_layer, beard_layer, hair_layer]:
        final = cv2.bitwise_or(final, layer)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, cv2.bitwise_not(final))
    log.info(f"Saved → {output_path}")

    if debug:
        stem    = Path(output_path).stem
        debug_p = str(Path(output_path).with_name(f"{stem}_debug_mosaic.png"))

        def ov(mask, color):
            o = crop.copy()
            o[mask>0] = (o[mask>0]*0.4+np.array(color)*0.6).clip(0,255).astype(np.uint8)
            return o

        save_debug_mosaic(
            panels=[img, crop,
                    ov(face_mask,[0,220,0]),
                    ov(beard_mask,[0,100,255]),
                    cv2.bitwise_not(lm_layer),
                    cv2.bitwise_not(fdog_layer),
                    cv2.bitwise_not(beard_layer),
                    cv2.bitwise_not(hair_layer),
                    cv2.bitwise_not(final)],
            labels=["1 Original","2 Crop",
                    "3 Face mask","4 Beard mask",
                    "5 Select LM","6 FDoG",
                    "7 Beard tex","8 Frangi hair",
                    "9 Final"],
            path=debug_p,
        )
    return output_path


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Phase 1 v7 – likeness-preserving portrait sketch")
    p.add_argument("input"); p.add_argument("output")
    p.add_argument("--debug", action="store_true")

    g = p.add_argument_group("Bbox")
    g.add_argument("--pad-top",     type=float, default=Config.PADDING_TOP)
    g.add_argument("--pad-sides",   type=float, default=Config.PADDING_SIDES)
    g.add_argument("--pad-bottom",  type=float, default=Config.PADDING_BOTTOM)

    g = p.add_argument_group("Landmarks")
    g.add_argument("--spline-pts",    type=int,   default=Config.SPLINE_POINTS)
    g.add_argument("--spline-smooth", type=float, default=Config.SPLINE_SMOOTHING)
    g.add_argument("--draw-lower-lid",action="store_true")

    g = p.add_argument_group("FDoG")
    g.add_argument("--fdog-sigma-e",  type=float, default=Config.FDOG_SIGMA_E)
    g.add_argument("--fdog-sigma-r",  type=float, default=Config.FDOG_SIGMA_R)
    g.add_argument("--fdog-line-len", type=int,   default=Config.FDOG_LINE_LEN)
    g.add_argument("--fdog-tau",      type=float, default=Config.FDOG_TAU)
    g.add_argument("--fdog-low-t",    type=float, default=Config.FDOG_LOW_T)
    g.add_argument("--fdog-high-t",   type=float, default=Config.FDOG_HIGH_T)

    g = p.add_argument_group("Beard")
    g.add_argument("--beard-shadow-thresh",  type=int,   default=Config.BEARD_SHADOW_THRESH)
    g.add_argument("--beard-hatch-spacing",  type=int,   default=Config.BEARD_HATCH_SPACING)
    g.add_argument("--beard-hatch-angle",    type=float, default=Config.BEARD_HATCH_ANGLE)
    g.add_argument("--beard-adaptive-block", type=int,   default=Config.BEARD_ADAPTIVE_BLOCK)

    g = p.add_argument_group("Hair (Frangi)")
    g.add_argument("--frangi-fine-max",    type=float, default=Config.FRANGI_FINE_MAX)
    g.add_argument("--frangi-coarse-max",  type=float, default=Config.FRANGI_COARSE_MAX)
    g.add_argument("--frangi-fine-thresh", type=float, default=Config.FRANGI_FINE_THRESH)
    g.add_argument("--frangi-min-cnt",     type=int,   default=Config.FRANGI_MIN_CONTOUR)

    g = p.add_argument_group("Misc")
    g.add_argument("--spur-iters",     type=int,   default=Config.SPUR_ITERATIONS)
    g.add_argument("--mp-model",       type=str,   default=Config.MP_MODEL_PATH)
    g.add_argument("--mp-confidence",  type=float, default=Config.MP_CONFIDENCE)
    g.add_argument("--max-dim",        type=int,   default=Config.MAX_DIM)

    args = p.parse_args()
    cfg  = Config()
    cfg.PADDING_TOP          = args.pad_top
    cfg.PADDING_SIDES        = args.pad_sides
    cfg.PADDING_BOTTOM       = args.pad_bottom
    cfg.SPLINE_POINTS        = args.spline_pts
    cfg.SPLINE_SMOOTHING     = args.spline_smooth
    cfg.DRAW_LOWER_LID       = args.draw_lower_lid
    cfg.FDOG_SIGMA_E         = args.fdog_sigma_e
    cfg.FDOG_SIGMA_R         = args.fdog_sigma_r
    cfg.FDOG_LINE_LEN        = args.fdog_line_len
    cfg.FDOG_TAU             = args.fdog_tau
    cfg.FDOG_LOW_T           = args.fdog_low_t
    cfg.FDOG_HIGH_T          = args.fdog_high_t
    cfg.BEARD_SHADOW_THRESH  = args.beard_shadow_thresh
    cfg.BEARD_HATCH_SPACING  = args.beard_hatch_spacing
    cfg.BEARD_HATCH_ANGLE    = args.beard_hatch_angle
    cfg.BEARD_ADAPTIVE_BLOCK = args.beard_adaptive_block
    cfg.FRANGI_FINE_MAX      = args.frangi_fine_max
    cfg.FRANGI_COARSE_MAX    = args.frangi_coarse_max
    cfg.FRANGI_FINE_THRESH   = args.frangi_fine_thresh
    cfg.FRANGI_MIN_CONTOUR   = args.frangi_min_cnt
    cfg.SPUR_ITERATIONS      = args.spur_iters
    cfg.MP_MODEL_PATH        = args.mp_model
    cfg.MP_CONFIDENCE        = args.mp_confidence
    cfg.MAX_DIM              = args.max_dim

    run_phase1(args.input, args.output, debug=args.debug, cfg=cfg)