import cv2

img = cv2.imread('low_contrast.jpg', cv2.IMREAD_GRAYSCALE)

img_global_eq = cv2.equalizeHist(img)

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
img_clahe = clahe.apply(img)

cv2.imshow('Anh Goc', img)
cv2.imshow('Global Histogram Equalization', img_global_eq)
cv2.imshow('CLAHE', img_clahe)
cv2.waitKey(0)
cv2.destroyAllWindows()