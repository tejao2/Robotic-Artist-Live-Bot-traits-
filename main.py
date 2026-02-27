import cv2

image = cv2.imread("image5.jpeg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

invert = cv2.bitwise_not(gray)
blur = cv2.GaussianBlur(invert, (21, 21), 0)
invertedblur = cv2.bitwise_not(blur)

sketch = cv2.divide(gray, invertedblur, scale=256.0)

threshold_value = 220
_, binary_sketch = cv2.threshold(
    sketch, threshold_value, 255, cv2.THRESH_BINARY
)

# 🔥 Resize BEFORE saving (major speedup)
scale = 0.8   # try 0.3–0.5
small = cv2.resize(binary_sketch, None, fx=scale, fy=scale,
                   interpolation=cv2.INTER_NEAREST)

cv2.imwrite("output_small.jpg", small)