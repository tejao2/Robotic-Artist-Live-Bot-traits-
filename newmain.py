import cv2
import numpy as np
from pathlib import Path
import urllib.request

# ─── MediaPipe Imports ───────────────────────────────────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    raise ImportError("mediapipe not installed. Run: pip install mediapipe")


# ─── Phase 1 MediaPipe Logic & Constants ─────────────────────────────────────
class LM:
    # Face silhouette / oval indices
    FACE_OVAL = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58,  132, 93,  234, 127, 162, 21,  54,  103, 67,  109, 10
    ]

def ensure_model(model_path: str = "face_landmarker.task") -> str:
    """Auto-download the FaceLandmarker model if it doesn't exist."""
    p = Path(model_path)
    if p.exists():
        return str(p)
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    print(f"Downloading FaceLandmarker model → {model_path} ...")
    urllib.request.urlretrieve(url, model_path)
    return model_path

def lm_to_px(landmark, w: int, h: int):
    """Convert a single MediaPipe normalised landmark to pixel coords."""
    return int(landmark.x * w), int(landmark.y * h)

def crop_and_smooth_face(img: np.ndarray) -> np.ndarray:
    """Smooths the face region to remove fine details, then crops the image."""
    h, w = img.shape[:2]
    model_path = ensure_model()

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        print("No face detected by MediaPipe. Skipping crop and smooth.")
        return img

    landmarks = result.face_landmarks[0]
    
    # Extract pixel points for the FACE_OVAL
    oval_pts = np.array([lm_to_px(landmarks[i], w, h) for i in LM.FACE_OVAL], dtype=np.int32)
    
    # ─── 1. Face Smoothing Logic ─────────────────────────────────────────────
    # Create a solid white mask using the face oval points
    face_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(face_mask, [oval_pts], 255)
    
    # Blur the mask slightly to create a soft, natural transition at the jaw/hairline
    face_mask = cv2.GaussianBlur(face_mask, (21, 21), 0)
    mask_3c = cv2.cvtColor(face_mask, cv2.COLOR_GRAY2BGR) / 255.0
    
    # Apply a strong Bilateral Filter. 
    # This blurs texture (pores/fine lines) while preserving sharp edges (eyes/nose/lips).
    smoothed = cv2.bilateralFilter(img, d=21, sigmaColor=75, sigmaSpace=75)
    
    # Blend the smoothed face over the original image using our soft mask
    blended_img = (img * (1.0 - mask_3c) + smoothed * mask_3c).astype(np.uint8)


    # ─── 2. Cropping Logic ───────────────────────────────────────────────────
    # Get the strict face oval bounding box
    oval_x, oval_y, oval_w, oval_h = cv2.boundingRect(oval_pts)
    
    # Add proportional padding to capture the surrounding head area
    pad_x = int(oval_w * 0.4)       # 40% width padding on left/right
    pad_top = int(oval_h * 0.5)     # 50% height padding on top (for hair)
    pad_bottom = int(oval_h * 0.25) # 25% height padding on bottom (for chin/neck)
    
    crop_x_min = max(0, oval_x - pad_x)
    crop_x_max = min(w, oval_x + oval_w + pad_x)
    crop_y_min = max(0, oval_y - pad_top)
    crop_y_max = min(h, oval_y + oval_h + pad_bottom)

    return blended_img[crop_y_min:crop_y_max, crop_x_min:crop_x_max]


# ─── Main Sketch Logic ───────────────────────────────────────────────────────
if __name__ == "__main__":
    image = cv2.imread("image5.jpeg")
    
    if image is None:
        print("Error: Could not load adi.png")
        exit()

    # 🔥 Smooth the face to remove fine details, then crop
    image = crop_and_smooth_face(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    invert = cv2.bitwise_not(gray)
    blur = cv2.GaussianBlur(invert, (21, 21), 0)
    invertedblur = cv2.bitwise_not(blur)

    sketch = cv2.divide(gray, invertedblur, scale=256.0)

    threshold_value = 240
    _, binary_sketch = cv2.threshold(
        sketch, threshold_value, 255, cv2.THRESH_BINARY
    )

    # Resize BEFORE saving (major speedup)
    scale = 0.8   # try 0.3–0.5
    small = cv2.resize(binary_sketch, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_NEAREST)

    cv2.imwrite("output_small.jpg", small)
    print("Saved output_small.jpg successfully.")