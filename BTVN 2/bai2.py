import cv2
import numpy as np

img = cv2.imread('dark_img.jpg', cv2.IMREAD_GRAYSCALE)

img_float = img.astype(np.float32)
img_plus_one = cv2.add(img_float, 1.0)
img_log_raw = cv2.log(img_plus_one)

_, max_val, _, _ = cv2.minMaxLoc(img)
c = 255.0 / np.log(1.0 + float(max_val))
img_log = cv2.convertScaleAbs(img_log_raw, alpha=c)

gamma = 0.5 
img_norm = img.astype(np.float32) / 255.0
img_pow = cv2.pow(img_norm, gamma)
img_gamma = cv2.convertScaleAbs(img_pow, alpha=255.0)

cv2.imshow('Anh Goc', img)
cv2.imshow('Bien doi Logarit', img_log)
cv2.imshow(f'Bien doi Gamma ({gamma})', img_gamma)
cv2.waitKey(0)
cv2.destroyAllWindows()