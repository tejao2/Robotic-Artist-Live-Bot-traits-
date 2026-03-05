import cv2
import numpy as np

image = cv2.imread("adi.png")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 1: Bilateral filter — smooths texture but preserves hard edges
smooth = cv2.bilateralFilter(gray, d=9, sigmaColor=100, sigmaSpace=100)

# Step 2: Canny edge detection — finds clean single-pixel edges
edges = cv2.Canny(smooth, threshold1=30, threshold2=100)

# Step 3: Dilate slightly to close small gaps in contours
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
edges = cv2.dilate(edges, kernel, iterations=1)

# Step 4: Invert so lines are black on white (like the reference image)
result = cv2.bitwise_not(edges)

# Resize
scale = 0.8
small = cv2.resize(result, None, fx=scale, fy=scale,
                   interpolation=cv2.INTER_NEAREST)
cv2.imwrite("output_small.jpg", small)