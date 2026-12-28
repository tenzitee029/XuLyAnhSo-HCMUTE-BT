import numpy as np

A = np.array([[10, 20, 30], [20, 40, 20], [30, 20, 10]], dtype=float)

# 1. LAPLACIAN
L = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=float)
M_lap = A * L
ket_qua_lap = np.sum(M_lap)

print("LAPLACIAN")
print("Ma tran anh:")
print(A)
print("\nMat na loc Laplacian:")
print(L)
print("\nMa tran sau khi nhan (Laplacian):")
print(M_lap)
print(f"\nGia tri diem anh trung tam (1, 1): {ket_qua_lap}")

# 2. ROBERTS (vung 2x2 goc tren-trai)
sub_A = A[0:2, 0:2]
Gx = np.array([[1, 0], [0, -1]], dtype=float)
Gy = np.array([[0, 1], [-1, 0]], dtype=float)

M_gx = sub_A * Gx
M_gy = sub_A * Gy
val_gx = np.sum(M_gx)
val_gy = np.sum(M_gy)
mag_roberts = np.sqrt(val_gx**2 + val_gy**2)

print("\nROBERTS")
print("Vung anh 2x2 dau tien:")
print(sub_A)
print("\nMat na Gx:")
print(Gx)
print("\nMa tran sau khi nhan Gx:")
print(M_gx)
print(f"\nGia tri Gx: {val_gx}")

print("\nMat na Gy:")
print(Gy)
print("\nMa tran sau khi nhan Gy:")
print(M_gy)
print(f"\nGia tri Gy: {val_gy}")
print(f"Magnitude Roberts M: {mag_roberts}")

# 3. SOBEL THEO PHUONG X
Sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
M_sx = A * Sx
ket_qua_sx = np.sum(M_sx)

print("\nSOBEL X")
print("Ma tran anh:")
print(A)
print("\nMat na loc Sobel X:")
print(Sx)
print("\nMa tran sau khi nhan (Sobel X):")
print(M_sx)
print(f"\nGia tri diem anh trung tam (1, 1): {ket_qua_sx}")