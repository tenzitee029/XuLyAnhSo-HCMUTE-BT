import cv2

img = cv2.imread('anh.jpg')
if img is None:
    print("Khong tim thay anh!")
    exit()

height, width = img.shape[:2]

cropped = img[100:300, 200:400]
resized = cv2.resize(img, (300, 300))

cv2.imshow('Anh goc', img)
cv2.imshow('Anh cat', cropped)
cv2.imshow('Anh resize', resized)

print("Kich thuoc anh goc:", img.shape)
print("Kich thuoc anh cat:", cropped.shape)
print("Kich thuoc anh resize:", resized.shape)

cv2.waitKey(0)
cv2.destroyAllWindows()


