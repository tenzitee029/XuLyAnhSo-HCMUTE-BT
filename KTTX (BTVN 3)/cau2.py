import numpy as np

I = np.array([[50, 80, 50], [80, 120, 80], [50, 80, 50]], dtype=float)

# Average 3x3
H_avg = np.ones((3, 3), dtype=float) / 9
M_avg = I * H_avg
ket_qua_avg = np.sum(M_avg)

print("AVERAGE FILTER")
print("Ma tran anh:")
print(I)
print("\nMat na loc Average:")
print(H_avg)
print("\nMa tran sau khi nhan (Average):")
print(M_avg)
print(f"\nGia tri diem anh trung tam (1, 1): {ket_qua_avg}")

# Gaussian
G = np.array([[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625],], dtype=float,)
M_gauss = I * G
ket_qua_gauss = np.sum(M_gauss)

print("\nGAUSSIAN FILTER")
print("Ma tran anh:")
print(I)
print("\nMat na loc Gaussian:")
print(G)
print("\nMa tran sau khi nhan (Gaussian):")
print(M_gauss)
print(f"\nGia tri diem anh trung tam (1, 1): {ket_qua_gauss}")