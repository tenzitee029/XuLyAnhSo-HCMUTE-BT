import cv2
import numpy as np

img = cv2.imread('low_contrast.jpg', cv2.IMREAD_GRAYSCALE)

r1, s1 = 50, 10
r2, s2 = 150, 240
lut = np.zeros(256, dtype=np.uint8)
for r in range(256):
    if r < r1:
        val = (s1 / r1) * r
    elif r <= r2:
        val = ((s2 - s1) / (r2 - r1)) * (r - r1) + s1
    else:
        val = ((255 - s2) / (255 - r2)) * (r - r2) + s2
    lut[r] = np.clip(round(val), 0, 255)

img_stretched = cv2.LUT(img, lut)

cv2.imshow('Anh Goc (Low Contrast)', img)
cv2.imshow('Anh sau Bien doi LUT', img_stretched)
cv2.waitKey(0)
cv2.destroyAllWindows()