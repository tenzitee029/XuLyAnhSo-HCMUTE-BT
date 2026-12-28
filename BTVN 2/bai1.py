import cv2
import numpy as np

img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is not None:
    img_negative = cv2.subtract(255, img)
    cv2.imshow('Anh Goc', img)
    cv2.imshow('1. Anh Am Ban', img_negative)
    cv2.waitKey(0)
    cv2.destroyAllWindows()