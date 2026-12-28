import numpy as np

F = np.array([[10, 20, 30], [20, 40, 20], [10, 20, 10]], dtype=float)
H = np.ones((3, 3), dtype=float) / 9
H_flip = np.flip(H)
M = F * H_flip
ket_qua = np.sum(M)

print("Ma tran anh:")
print(F)
print("\nMat na loc:")
print(H_flip)
print("\nMa tran sau khi nhan:")
print(M)
print(f"\nGia tri diem anh trung tam: {ket_qua}")