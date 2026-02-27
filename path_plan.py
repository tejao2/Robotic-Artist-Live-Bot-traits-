import cv2
import numpy as np
import json
from skimage.morphology import skeletonize
from scipy.spatial import KDTree

# =========================
# 1. LOAD YOUR BINARY IMAGE
# =========================
img = cv2.imread("output.jpg", cv2.IMREAD_GRAYSCALE)
binary = (img == 0).astype(np.uint8)

# =========================
# 2. SKELETONIZE (1px strokes)
# =========================
skeleton = skeletonize(binary).astype(np.uint8)

h, w = skeleton.shape


# =========================
# 3. EXTRACT STROKE CHAINS
# =========================
visited = np.zeros_like(skeleton)
strokes = []

def neighbors(y, x):
    for dy in [-1,0,1]:
        for dx in [-1,0,1]:
            if dy == 0 and dx == 0:
                continue
            ny, nx = y+dy, x+dx
            if 0 <= ny < h and 0 <= nx < w:
                yield ny, nx

for y in range(h):
    for x in range(w):
        if skeleton[y,x] and not visited[y,x]:

            stack = [(y,x)]
            stroke = []

            while stack:
                cy,cx = stack.pop()
                if visited[cy,cx]:
                    continue
                visited[cy,cx] = 1
                stroke.append((cx/w, cy/h))  # normalized

                for ny,nx in neighbors(cy,cx):
                    if skeleton[ny,nx] and not visited[ny,nx]:
                        stack.append((ny,nx))

            if len(stroke) > 5:
                strokes.append(stroke)

print("Number of strokes:", len(strokes))

# =========================
# 4. TSP OVER STROKE CENTERS (FAST)
# =========================
centers = np.array([
    np.mean(stroke, axis=0)
    for stroke in strokes
])

tree = KDTree(centers)

visited = set()
order = []
current = 0
visited.add(current)
order.append(current)

for _ in range(len(centers)-1):
    dists, idxs = tree.query(centers[current], k=len(centers))
    for idx in idxs:
        if idx not in visited:
            visited.add(idx)
            order.append(idx)
            current = idx
            break

# =========================
# 5. BUILD FINAL DRAW PATH
# =========================
final_path = []

for idx in order:
    final_path.extend(strokes[idx])

with open("robot_path.json", "w") as f:
    json.dump(final_path, f)

print("Saved robot_path.json")