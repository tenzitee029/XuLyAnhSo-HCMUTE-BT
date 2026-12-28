import cv2

img = cv2.imread('anh.jpg')

if img is None:
    print("Khong tim thay anh!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 100, 200)

cv2.imshow('Anh goc', img)
cv2.imshow('Bien Canny', edges)

cv2.waitKey(0)
cv2.destroyAllWindows()



