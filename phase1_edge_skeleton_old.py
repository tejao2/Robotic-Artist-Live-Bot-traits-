"""
Phase 1 v4: MediaPipe-Driven Portrait Edge Detection
=====================================================
Architecture:
  - MediaPipe Face Detector  → bounding box, background mask
  - MediaPipe Face Mesh      → 468 landmarks → semantic region masks
  - Per-region strategy:
      • Facial features (eyes/nose/lips/brows/face oval)
                             → draw landmark contours DIRECTLY (no Canny)
      • Beard zone           → mean-shift flatten → silhouette Canny only
      • Hair zone            → Gabor filter bank → directional edge detection
      • Skin zone            → high-threshold Canny for structural lines only
  - Composite all layers → skeletonize raster layers → spur pruning
  - 8-panel debug mosaic

Output: clean black-on-white 1px skeleton PNG ready for Phase 2.
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize
from pathlib import Path
import argparse
import logging
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ── MediaPipe Tasks API import (0.10.x+) ─────────────────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _MP_AVAILABLE = True
except ImportError:
    _MP_AVAILABLE = False
    log.error("mediapipe not installed. Run:  pip install mediapipe")

# Default model path – can be overridden via Config.MP_MODEL_PATH
# Auto-downloaded on first run, or download manually with:
#   wget -O face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
_DEFAULT_MODEL_PATH = "face_landmarker.task"


def ensure_model(model_path: str) -> str:
    """
    Auto-download the FaceLandmarker .task model if it doesn't exist locally.
    The file is ~6 MB and only downloaded once.
    """
    p = Path(model_path)
    if p.exists():
        return str(p)
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    log.info(f"Downloading FaceLandmarker model → {model_path} ...")
    try:
        import urllib.request
        urllib.request.urlretrieve(url, model_path)
        log.info("Model download complete.")
    except Exception as e:
        raise RuntimeError(
            f"Could not auto-download model.\n"
            f"Download manually:  wget -O {model_path} {url}\n"
            f"Error: {e}"
        )
    return model_path


# ─── MediaPipe landmark index groups ─────────────────────────────────────────
# Full index reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png

class LM:
    """Landmark index sets for every semantic region we care about."""

    # Face silhouette / oval
    FACE_OVAL = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58,  132, 93,  234, 127, 162, 21,  54,  103, 67,  109, 10
    ]

    # Left eye (from subject's perspective)
    LEFT_EYE = [
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398
    ]
    # Right eye
    RIGHT_EYE = [
        33,  7,   163, 144, 145, 153, 154, 155,
        133, 173, 157, 158, 159, 160, 161, 246
    ]
    # Left iris outline
    LEFT_IRIS  = [474, 475, 476, 477]
    # Right iris outline
    RIGHT_IRIS = [469, 470, 471, 472]

    # Eyebrows
    LEFT_EYEBROW  = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
    RIGHT_EYEBROW = [70,  63,  105, 66,  107, 55,  65,  52,  53,  46 ]

    # Nose bridge + tip + nostrils
    NOSE_BRIDGE   = [168, 6, 197, 195, 5]
    NOSE_TIP      = [4,   1, 19,  94,  2]
    NOSE_LEFT     = [279, 278, 294, 455, 305, 290]
    NOSE_RIGHT    = [49,  48,  64,  235, 75,  60 ]
    LEFT_NOSTRIL  = [358, 429, 420, 432, 422, 424, 418, 421, 200, 201, 194, 204]
    RIGHT_NOSTRIL = [129, 209, 198, 212, 202, 204, 194, 201, 200, 204, 202, 212]

    # Lips – outer contour
    LIPS_OUTER = [
        61,  146, 91,  181, 84,  17,  314, 405, 321, 375,
        291, 409, 270, 269, 267, 0,   37,  39,  40,  185
    ]
    # Lips – inner contour
    LIPS_INNER = [
        78,  95,  88,  178, 87,  14,  317, 402, 318, 324,
        308, 415, 310, 311, 312, 13,  82,  81,  80,  191
    ]

    # Jaw line (used to define the beard zone lower boundary)
    JAW = [
        172, 136, 150, 149, 176, 148, 152, 377, 400, 378,
        379, 365, 397, 288, 361, 323
    ]

    # Philtrum / upper beard zone boundary (bottom of nose to lip corners)
    PHILTRUM = [2, 326, 2, 97]  # approximate

    # All landmark indices used for facial features (everything except hair)
    @classmethod
    def all_feature_indices(cls):
        sets = [
            cls.FACE_OVAL, cls.LEFT_EYE, cls.RIGHT_EYE,
            cls.LEFT_IRIS, cls.RIGHT_IRIS,
            cls.LEFT_EYEBROW, cls.RIGHT_EYEBROW,
            cls.NOSE_BRIDGE, cls.NOSE_TIP, cls.NOSE_LEFT, cls.NOSE_RIGHT,
            cls.LEFT_NOSTRIL, cls.RIGHT_NOSTRIL,
            cls.LIPS_OUTER, cls.LIPS_INNER,
        ]
        return list({i for s in sets for i in s})


# ─── Config ───────────────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── General ─────────────────────────────────────────────────────
    MAX_DIM: int         = 1024

    # ── Landmark drawing ─────────────────────────────────────────────
    LANDMARK_LINE_WIDTH: int = 1    # px; keep at 1 for clean skeletonisation

    # ── Beard zone ───────────────────────────────────────────────────
    BEARD_MEANSHIFT_SP: int  = 25
    BEARD_MEANSHIFT_SR: int  = 40   # increase to merge more hair texture
    BEARD_BILATERAL_D: int   = 15
    BEARD_CANNY_LOW: int     = 30
    BEARD_CANNY_HIGH: int    = 80
    # Minimum contour length to keep (kills internal texture rings)
    BEARD_MIN_CONTOUR: int   = 60

    # ── Hair zone ────────────────────────────────────────────────────
    HAIR_GABOR_KSIZE: int    = 31   # Gabor kernel size (must be odd)
    HAIR_GABOR_SIGMA: float  = 4.0
    HAIR_GABOR_ANGLES: int   = 8    # number of orientations (4–8)
    HAIR_GABOR_LAMBDA: float = 10.0 # wavelength of sinusoidal factor
    HAIR_GABOR_GAMMA: float  = 0.5
    HAIR_THRESHOLD: int      = 30   # response threshold after Gabor bank
    HAIR_MIN_CONTOUR: int    = 40

    # ── Skin zone ────────────────────────────────────────────────────
    SKIN_CANNY_LOW: int      = 60   # high thresholds → only strong structural lines
    SKIN_CANNY_HIGH: int     = 140

    # ── Spur pruning ─────────────────────────────────────────────────
    SPUR_ITERATIONS: int     = 12

    # ── Morphological closing ─────────────────────────────────────────
    CLOSE_KERNEL_SIZE: int   = 2

    # ── MediaPipe ────────────────────────────────────────────────────
    MP_MODEL_PATH: str           = "face_landmarker.task"  # auto-downloaded if missing
    MP_DETECTION_CONFIDENCE: float  = 0.5
    MP_TRACKING_CONFIDENCE: float   = 0.5


# ─── Utilities ────────────────────────────────────────────────────────────────

def load_and_resize(path: str, max_dim: int):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot open: {path}")
    h, w = img.shape[:2]
    if max(h, w) > max_dim > 0:
        scale = max_dim / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    log.info(f"Image: {img.shape[1]}×{img.shape[0]} px")
    return img


def lm_to_px(landmark, w: int, h: int):
    """Convert a single MediaPipe normalised landmark to pixel coords."""
    return int(landmark.x * w), int(landmark.y * h)


def indices_to_points(landmarks, indices: list, w: int, h: int):
    """Extract pixel points for a list of landmark indices."""
    return np.array(
        [lm_to_px(landmarks[i], w, h) for i in indices],
        dtype=np.int32,
    )


def draw_polyline(canvas: np.ndarray, pts: np.ndarray,
                  closed: bool = False, thickness: int = 1) -> None:
    """Draw a polyline onto canvas (white on black)."""
    if len(pts) < 2:
        return
    cv2.polylines(canvas, [pts.reshape(-1, 1, 2)],
                  isClosed=closed, color=255, thickness=thickness)


def fill_polygon(canvas: np.ndarray, pts: np.ndarray) -> None:
    """Fill a polygon on canvas (white)."""
    cv2.fillPoly(canvas, [pts.reshape(-1, 1, 2)], color=255)


# ─── Step 1 – MediaPipe detection (Tasks API – mediapipe 0.10.x+) ────────────

def run_mediapipe(img: np.ndarray, cfg: Config):
    """
    Run MediaPipe FaceLandmarker (Tasks API) on the image.

    mediapipe 0.10+ replaced mp.solutions.face_mesh with the Tasks API:
      - Requires a downloaded .task model file (auto-downloaded if missing)
      - Uses mp.tasks.python.vision.FaceLandmarker instead of FaceMesh
      - Landmarks come from result.face_landmarks[0] (list of NormalizedLandmark)
      - mp.Image wraps the numpy array instead of calling .process(rgb)

    Returns a list of NormalizedLandmark objects with .x / .y / .z attributes,
    identical interface to the old API so the rest of the code is unchanged.
    """
    if not _MP_AVAILABLE:
        raise RuntimeError("mediapipe is not installed")

    # Ensure the .task model file exists (auto-download ~6 MB if needed)
    model_path = ensure_model(cfg.MP_MODEL_PATH)

    # Build options using the Tasks API
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options      = mp_vision.FaceLandmarkerOptions(
        base_options                   = base_options,
        running_mode                   = mp_vision.RunningMode.IMAGE,
        num_faces                      = 1,
        min_face_detection_confidence  = cfg.MP_DETECTION_CONFIDENCE,
        min_face_presence_confidence   = cfg.MP_DETECTION_CONFIDENCE,
        min_tracking_confidence        = cfg.MP_TRACKING_CONFIDENCE,
        output_face_blendshapes        = False,
        output_facial_transformation_matrixes = False,
    )

    # Convert BGR numpy array → mediapipe Image (expects RGB)
    rgb      = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        raise RuntimeError(
            "MediaPipe found no face in the image.\n"
            "Tips: use a clear frontal portrait, or lower --mp-confidence."
        )

    # result.face_landmarks[0] is a list of NormalizedLandmark with .x/.y/.z
    # This is the same interface as the old multi_face_landmarks[0].landmark
    landmarks = result.face_landmarks[0]
    log.info(f"MediaPipe: {len(landmarks)} landmarks detected")
    return landmarks


# ─── Step 2 – Region masks ────────────────────────────────────────────────────

def build_masks(landmarks, img: np.ndarray):
    """
    Build pixel masks for each semantic region.

    Returns a dict:
      face_mask    – everything inside the face oval
      hair_mask    – above the face oval, constrained to head width
      beard_mask   – lower face below nose landmarks
      skin_mask    – face oval minus eyes/nose/lips/beard
      background   – outside face oval (always ignored)
    """
    h, w = img.shape[:2]

    # ── Face oval ────────────────────────────────────────────────────
    oval_pts  = indices_to_points(landmarks, LM.FACE_OVAL, w, h)
    face_mask = np.zeros((h, w), dtype=np.uint8)
    fill_polygon(face_mask, oval_pts)

    # ── Hair mask ────────────────────────────────────────────────────
    # Strategy: build an ellipse whose width matches the face oval's
    # horizontal extent, and whose height extends from the top of the
    # image down to the top of the face oval.  This avoids flooding the
    # full image width (the original bug) while still covering side hair.
    #
    # 1. Find the face oval bounding box
    oval_x, oval_y, oval_w, oval_h = cv2.boundingRect(oval_pts)
    oval_top_y    = oval_y                      # topmost row of face oval
    oval_cx       = oval_x + oval_w // 2        # horizontal centre of face
    oval_half_w   = oval_w // 2                 # half-width of face

    # 2. Build the hair mask as a filled polygon that covers the region
    #    above the face oval, bounded horizontally by the head width.
    #
    #    We construct this by taking a rectangle from the image top down to
    #    the face oval top, then masking it with a vertically-stretched
    #    version of the face oval itself (to follow the head silhouette).
    #
    #    Concretely:
    #      a) Scale the face oval points: keep x positions, shift y positions
    #         upward so the oval's top maps to y=0 (image top).
    #      b) Fill that stretched polygon → "head column" mask.
    #      c) Keep only the rows ABOVE the face oval top (clip bottom).
    #      d) Subtract the face oval so there's no overlap.

    hair_mask = np.zeros((h, w), dtype=np.uint8)

    if oval_top_y > 4:
        # Scale oval y-coords: map [oval_top_y .. oval_top_y+oval_h] → [0 .. oval_top_y]
        # i.e. compress the top half of the oval upward to fill the gap to the image top.
        scaled_pts = oval_pts.copy().astype(np.float32)
        # Only remap points that are in the upper half of the oval (y <= oval_top_y + oval_h/2)
        # — these define the head silhouette width at each height.
        # Simpler & more robust: just dilate the face oval upward by shifting all
        # oval points straight up by oval_top_y pixels, giving us a "head width" column.
        shifted_pts = oval_pts.copy()
        shifted_pts[:, 1] = shifted_pts[:, 1] - oval_top_y   # shift up to image top

        # Fill the convex hull of original + shifted points to get a solid column
        combined   = np.vstack([oval_pts, shifted_pts])
        hull       = cv2.convexHull(combined)
        cv2.fillPoly(hair_mask, [hull], 255)

        # Clip: zero out everything at or below the face oval top
        # (we only want the region ABOVE the face)
        hair_mask[oval_top_y:, :] = 0

        # Remove the face oval area from the hair mask
        hair_mask = cv2.bitwise_and(hair_mask, cv2.bitwise_not(face_mask))

    # ── Beard mask: lower half of face oval, below nose tip ──────────
    nose_tip_y = int(landmarks[4].y * h)   # landmark 4 = nose tip
    beard_mask = face_mask.copy()
    beard_mask[:nose_tip_y, :] = 0

    # Dilate slightly to catch stubble at the jaw line
    kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    beard_mask = cv2.dilate(beard_mask, kernel, iterations=1)
    # Re-clamp to image bounds after dilation
    beard_mask = cv2.bitwise_and(
        beard_mask,
        np.full((h, w), 255, dtype=np.uint8)
    )

    # ── Skin mask: face oval minus beard zone ─────────────────────────
    skin_mask = cv2.bitwise_and(face_mask, cv2.bitwise_not(beard_mask))
    # Remove the very top of the face (forehead) from skin —
    # the hair ellipse already covers that region
    skin_mask[:oval_top_y, :] = 0

    log.info(
        f"Masks built — face oval: {oval_w}×{oval_h} px at ({oval_x},{oval_y}), "
        f"hair region: above y={oval_top_y}, head width={oval_w} px"
    )
    return {
        "face":  face_mask,
        "hair":  hair_mask,
        "beard": beard_mask,
        "skin":  skin_mask,
    }


# ─── Step 3 – Landmark strokes layer ─────────────────────────────────────────

def draw_landmark_features(landmarks, img: np.ndarray, cfg: Config) -> np.ndarray:
    """
    Draw facial feature contours directly from landmark coordinates.
    No edge detection — these are perfect vector-quality strokes.

    Returns a binary uint8 image (255 = stroke).
    """
    h, w    = img.shape[:2]
    canvas  = np.zeros((h, w), dtype=np.uint8)
    lw      = cfg.LANDMARK_LINE_WIDTH

    def pts(indices, closed=False):
        p = indices_to_points(landmarks, indices, w, h)
        draw_polyline(canvas, p, closed=closed, thickness=lw)

    # Face oval (outermost silhouette)
    pts(LM.FACE_OVAL,       closed=True)

    # Eyes (closed loops)
    pts(LM.LEFT_EYE,        closed=True)
    pts(LM.RIGHT_EYE,       closed=True)

    # Iris circles (small circles, drawn as polygons)
    for iris_indices in [LM.LEFT_IRIS, LM.RIGHT_IRIS]:
        iris_pts = indices_to_points(landmarks, iris_indices, w, h)
        if len(iris_pts) >= 3:
            cx = int(np.mean(iris_pts[:, 0]))
            cy = int(np.mean(iris_pts[:, 1]))
            r  = int(np.mean(np.sqrt(
                (iris_pts[:, 0] - cx)**2 + (iris_pts[:, 1] - cy)**2
            )))
            if r > 2:
                cv2.circle(canvas, (cx, cy), r, 255, thickness=lw)

    # Eyebrows (open polylines)
    pts(LM.LEFT_EYEBROW,    closed=False)
    pts(LM.RIGHT_EYEBROW,   closed=False)

    # Nose
    pts(LM.NOSE_BRIDGE,     closed=False)
    pts(LM.NOSE_TIP,        closed=False)
    pts(LM.LEFT_NOSTRIL,    closed=True)
    pts(LM.RIGHT_NOSTRIL,   closed=True)

    # Lips (outer + inner contours)
    pts(LM.LIPS_OUTER,      closed=True)
    pts(LM.LIPS_INNER,      closed=True)

    count = np.count_nonzero(canvas)
    log.info(f"Landmark strokes: {count} pixels drawn")
    return canvas


# ─── Step 4 – Beard zone: silhouette-only edge detection ─────────────────────

def detect_beard_edges(img: np.ndarray, beard_mask: np.ndarray,
                        cfg: Config) -> np.ndarray:
    """
    Suppress all beard texture, then detect only the silhouette boundary.

    1. Mean-shift filter to merge individual hairs into a flat region
    2. Bilateral for any remaining micro-contrast
    3. Canny to find the region boundary
    4. Keep only long contours (discard internal texture rings)
    5. Apply beard_mask to suppress any edges outside the beard zone
    """
    h, w   = img.shape[:2]
    canvas = np.zeros((h, w), dtype=np.uint8)

    if not np.any(beard_mask):
        return canvas

    # Work on a mean-shift smoothed version
    ms     = cv2.pyrMeanShiftFiltering(img, cfg.BEARD_MEANSHIFT_SP,
                                        cfg.BEARD_MEANSHIFT_SR)
    gray   = cv2.cvtColor(ms, cv2.COLOR_BGR2GRAY)
    gray   = cv2.bilateralFilter(gray, cfg.BEARD_BILATERAL_D, 80, 80)

    # Canny
    edges  = cv2.Canny(gray, cfg.BEARD_CANNY_LOW, cfg.BEARD_CANNY_HIGH,
                        L2gradient=True)

    # Keep only edges inside the beard mask
    edges  = cv2.bitwise_and(edges, beard_mask)

    # Discard short contours (the internal texture rings)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for cnt in cnts:
        if len(cnt) >= cfg.BEARD_MIN_CONTOUR:
            cv2.drawContours(canvas, [cnt], -1, 255, 1)

    log.info(f"Beard edges: {np.count_nonzero(canvas)} pixels "
             f"({len([c for c in cnts if len(c) >= cfg.BEARD_MIN_CONTOUR])} contours kept)")
    return canvas


# ─── Step 5 – Hair zone: Gabor filter bank ───────────────────────────────────

def build_gabor_bank(cfg: Config) -> list:
    """
    Build a bank of Gabor filters at evenly-spaced orientations.
    Each filter responds to edges oriented at its angle.
    Together they capture edges in any direction — critical for hair
    which can flow at any angle across the image.
    """
    filters = []
    for i in range(cfg.HAIR_GABOR_ANGLES):
        theta = i * np.pi / cfg.HAIR_GABOR_ANGLES
        kern  = cv2.getGaborKernel(
            ksize  = (cfg.HAIR_GABOR_KSIZE, cfg.HAIR_GABOR_KSIZE),
            sigma  = cfg.HAIR_GABOR_SIGMA,
            theta  = theta,
            lambd  = cfg.HAIR_GABOR_LAMBDA,
            gamma  = cfg.HAIR_GABOR_GAMMA,
            psi    = 0,
            ktype  = cv2.CV_32F,
        )
        kern /= kern.sum() if kern.sum() != 0 else 1   # normalise
        filters.append(kern)
    return filters


def detect_hair_edges(img: np.ndarray, hair_mask: np.ndarray,
                       cfg: Config) -> np.ndarray:
    """
    Apply a Gabor filter bank to detect directional hair edges.

    The maximum response across all orientations gives us edges in any
    direction. We then threshold and apply the hair mask, and filter
    out very short contours.
    """
    h, w   = img.shape[:2]
    canvas = np.zeros((h, w), dtype=np.uint8)

    if not np.any(hair_mask):
        return canvas

    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Light blur to suppress noise before Gabor
    gray   = cv2.GaussianBlur(gray, (3, 3), 0)

    # Apply filter bank — take max response per pixel across all orientations
    bank      = build_gabor_bank(cfg)
    response  = np.zeros_like(gray, dtype=np.float32)
    for kern in bank:
        filtered = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kern)
        np.maximum(response, np.abs(filtered), out=response)

    # Normalise and threshold
    cv2.normalize(response, response, 0, 255, cv2.NORM_MINMAX)
    _, binary = cv2.threshold(response.astype(np.uint8),
                               cfg.HAIR_THRESHOLD, 255, cv2.THRESH_BINARY)

    # Mask to hair region only
    binary = cv2.bitwise_and(binary, hair_mask)

    # Filter short contours
    cnts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for cnt in cnts:
        if len(cnt) >= cfg.HAIR_MIN_CONTOUR:
            cv2.drawContours(canvas, [cnt], -1, 255, 1)

    log.info(f"Hair edges: {np.count_nonzero(canvas)} pixels")
    return canvas


# ─── Step 6 – Skin zone: structural edges only ───────────────────────────────

def detect_skin_edges(img: np.ndarray, skin_mask: np.ndarray,
                       cfg: Config) -> np.ndarray:
    """
    High-threshold Canny within the skin mask.
    Only picks up strong structural lines: nasolabial folds,
    forehead wrinkles, cheekbone shadows.
    Skin texture (pores etc.) is filtered out by the high threshold.
    """
    h, w   = img.shape[:2]
    canvas = np.zeros((h, w), dtype=np.uint8)

    if not np.any(skin_mask):
        return canvas

    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray   = cv2.bilateralFilter(gray, 9, 50, 50)
    edges  = cv2.Canny(gray, cfg.SKIN_CANNY_LOW, cfg.SKIN_CANNY_HIGH,
                        L2gradient=True)
    canvas = cv2.bitwise_and(edges, skin_mask)

    log.info(f"Skin structural edges: {np.count_nonzero(canvas)} pixels")
    return canvas


# ─── Step 7 – Composite, skeletonise, prune ──────────────────────────────────

def composite_layers(
    landmark_layer: np.ndarray,
    beard_layer:    np.ndarray,
    hair_layer:     np.ndarray,
    skin_layer:     np.ndarray,
) -> np.ndarray:
    """Merge all layers with OR — any lit pixel from any layer is kept."""
    result = cv2.bitwise_or(landmark_layer, beard_layer)
    result = cv2.bitwise_or(result, hair_layer)
    result = cv2.bitwise_or(result, skin_layer)
    log.info(f"Composite: {np.count_nonzero(result)} total edge pixels")
    return result


def close_gaps(edges: np.ndarray, k: int) -> np.ndarray:
    if k < 1:
        return edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def skeletonize_layer(edges: np.ndarray) -> np.ndarray:
    """
    Skeletonize only the raster layers (beard/hair/skin).
    Landmark layer is already 1px wide so doesn't need it.
    """
    skel = skeletonize(edges.astype(bool))
    return (skel * 255).astype(np.uint8)


def prune_spurs(skeleton: np.ndarray, iterations: int) -> np.ndarray:
    """Remove dead-end 1-neighbour pixels iteratively."""
    if iterations < 1:
        return skeleton
    binary = (skeleton > 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    for i in range(iterations):
        counts    = cv2.filter2D(binary, -1, kernel,
                                  borderType=cv2.BORDER_CONSTANT)
        endpoints = (binary == 1) & (counts == 1)
        if not np.any(endpoints):
            log.info(f"Spur pruning converged at iter {i}")
            break
        binary[endpoints] = 0
    pruned = (binary * 255).astype(np.uint8)
    log.info(f"Spur pruning: {np.count_nonzero(skeleton)} "
             f"→ {np.count_nonzero(pruned)} pixels")
    return pruned


# ─── Debug mosaic ─────────────────────────────────────────────────────────────

def save_debug_mosaic(panels: list, labels: list, out_path: str) -> None:
    def to_bgr(img):
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img

    h, w = panels[0].shape[:2]
    out  = []
    for img, label in zip(panels, labels):
        p = cv2.resize(to_bgr(img.copy()), (w, h))
        cv2.putText(p, label, (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2)
        out.append(p)

    cv2.imwrite(out_path, np.hstack(out))
    log.info(f"Debug mosaic ({len(out)} panels) → {out_path}")


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run_phase1(
    input_path:  str,
    output_path: str,
    debug:       bool   = False,
    cfg:         Config = None,
) -> str:
    if cfg is None:
        cfg = Config()

    # ── 1. Load ───────────────────────────────────────────────────────
    img = load_and_resize(input_path, cfg.MAX_DIM)
    h, w = img.shape[:2]

    # ── 2. MediaPipe landmarks ────────────────────────────────────────
    landmarks = run_mediapipe(img, cfg)

    # ── 3. Build region masks ─────────────────────────────────────────
    masks = build_masks(landmarks, img)

    # ── 4. Layer A: landmark feature strokes (eyes, nose, lips…) ─────
    landmark_layer = draw_landmark_features(landmarks, img, cfg)

    # ── 5. Layer B: beard silhouette ──────────────────────────────────
    beard_layer = detect_beard_edges(img, masks["beard"], cfg)

    # ── 6. Layer C: hair (Gabor bank) ─────────────────────────────────
    hair_layer = detect_hair_edges(img, masks["hair"], cfg)

    # ── 7. Layer D: skin structural lines ────────────────────────────
    skin_layer = detect_skin_edges(img, masks["skin"], cfg)

    # ── 8. Composite raster layers (not landmark — already 1px) ──────
    raster = composite_layers(
        np.zeros_like(landmark_layer),  # landmark handled separately
        beard_layer, hair_layer, skin_layer,
    )
    raster = close_gaps(raster, cfg.CLOSE_KERNEL_SIZE)
    raster = skeletonize_layer(raster)
    raster = prune_spurs(raster, cfg.SPUR_ITERATIONS)

    # ── 9. Merge landmark strokes back in ─────────────────────────────
    final  = cv2.bitwise_or(landmark_layer, raster)

    # ── 10. Save ──────────────────────────────────────────────────────
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, cv2.bitwise_not(final))
    log.info(f"Saved skeleton → {output_path}")

    if debug:
        # Visualise masks as coloured overlays for the mosaic
        def mask_overlay(mask, color_bgr):
            overlay = img.copy()
            overlay[mask > 0] = (
                overlay[mask > 0] * 0.5 +
                np.array(color_bgr, dtype=np.float32) * 0.5
            ).astype(np.uint8)
            return overlay

        stem    = Path(output_path).stem
        debug_p = str(Path(output_path).with_name(f"{stem}_debug_mosaic.png"))

        save_debug_mosaic(
            panels=[
                img,
                mask_overlay(masks["face"],  [0, 255, 0]),
                mask_overlay(masks["hair"],  [255, 100, 0]),
                mask_overlay(masks["beard"], [0, 100, 255]),
                cv2.bitwise_not(landmark_layer),
                cv2.bitwise_not(beard_layer),
                cv2.bitwise_not(hair_layer),
                cv2.bitwise_not(final),
            ],
            labels=[
                "1 Original",
                "2 Face mask",
                "3 Hair mask",
                "4 Beard mask",
                "5 Landmarks",
                "6 Beard edges",
                "7 Hair (Gabor)",
                "8 Final skeleton",
            ],
            out_path=debug_p,
        )

    return output_path


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 1 v4 – MediaPipe landmark-driven portrait sketching"
    )
    parser.add_argument("input",  help="Input portrait image")
    parser.add_argument("output", help="Output skeleton PNG")
    parser.add_argument("--debug", action="store_true",
                        help="Save 8-panel debug mosaic")

    # MediaPipe
    parser.add_argument("--mp-model",      type=str,   default=Config.MP_MODEL_PATH,
                        help=f"Path to face_landmarker.task model (auto-downloaded if missing)")
    parser.add_argument("--mp-confidence", type=float,
                        default=Config.MP_DETECTION_CONFIDENCE,
                        help="MediaPipe detection confidence (default 0.5)")

    # Beard
    parser.add_argument("--beard-ms-sr",    type=int,
                        default=Config.BEARD_MEANSHIFT_SR,
                        help="Beard mean-shift colour radius (default 40)")
    parser.add_argument("--beard-min-cnt",  type=int,
                        default=Config.BEARD_MIN_CONTOUR,
                        help="Beard min contour length (default 60)")

    # Hair
    parser.add_argument("--hair-threshold", type=int,
                        default=Config.HAIR_THRESHOLD,
                        help="Gabor response threshold for hair (default 30)")
    parser.add_argument("--hair-angles",    type=int,
                        default=Config.HAIR_GABOR_ANGLES,
                        help="Number of Gabor orientations (default 8)")

    # Spur pruning
    parser.add_argument("--spur-iters",     type=int,
                        default=Config.SPUR_ITERATIONS,
                        help="Spur pruning iterations (default 12)")

    # Misc
    parser.add_argument("--max-dim",        type=int,
                        default=Config.MAX_DIM)

    args = parser.parse_args()

    cfg                          = Config()
    cfg.MP_MODEL_PATH            = args.mp_model
    cfg.MP_DETECTION_CONFIDENCE  = args.mp_confidence
    cfg.BEARD_MEANSHIFT_SR       = args.beard_ms_sr
    cfg.BEARD_MIN_CONTOUR        = args.beard_min_cnt
    cfg.HAIR_THRESHOLD           = args.hair_threshold
    cfg.HAIR_GABOR_ANGLES        = args.hair_angles
    cfg.SPUR_ITERATIONS          = args.spur_iters
    cfg.MAX_DIM                  = args.max_dim

    run_phase1(args.input, args.output, debug=args.debug, cfg=cfg)