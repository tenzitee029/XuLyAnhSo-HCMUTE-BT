import os
import cv2
import numpy as np

INPUT_DIR = "dataset"
OUTPUT_DIR = "output_bai1"
EXTS = (".png", ".jpg", ".jpeg", ".bmp")

def doc_anh_xam(path):
  data = np.fromfile(path, dtype=np.uint8)
  img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
  return img

def luu_anh(path, img):
  ext = os.path.splitext(path)[1]
  ok, buf = cv2.imencode(ext, img)
  if ok:
    buf.tofile(path)

def dft_giua_tam(gray):
  dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
  return np.fft.fftshift(dft, axes=(0, 1))

def idft_giua_tam(fshift):
  ishift = np.fft.ifftshift(fshift, axes=(0, 1))
  back = cv2.idft(ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
  return np.clip(back, 0, 255).astype(np.uint8)

def ma_tran_khoang_cach(shape):
  h, w = shape
  u, v = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
  return np.sqrt((u - h / 2) ** 2 + (v - w / 2) ** 2)

def loc_ideal_lpf(D, D0):
  return (D <= D0).astype(np.float32)

def loc_butterworth_lpf(D, D0, n):
  return (1.0 / (1.0 + (D / D0) ** (2 * n))).astype(np.float32)

def loc_gaussian_lpf(D, D0):
  return np.exp(-(D**2) / (2 * D0**2)).astype(np.float32)

def ap_dung_bo_loc(fshift, H):
  H2 = np.repeat(H[:, :, np.newaxis], 2, axis=2)
  return idft_giua_tam(fshift * H2)

def main():
  os.makedirs(os.path.join(OUTPUT_DIR, "Ideal_Lowpass"), exist_ok=True)
  os.makedirs(os.path.join(OUTPUT_DIR, "Butterworth_Lowpass"), exist_ok=True)
  os.makedirs(os.path.join(OUTPUT_DIR, "Gaussian_Lowpass"), exist_ok=True)

  files = [f for f in sorted(os.listdir(INPUT_DIR)) if f.lower().endswith(EXTS)][:15]
  d0_list = [10, 30, 60]

  for fname in files:
    gray = doc_anh_xam(os.path.join(INPUT_DIR, fname))
    if gray is None:
      continue

    name = os.path.splitext(fname)[0]
    fshift = dft_giua_tam(gray)
    D = ma_tran_khoang_cach(gray.shape)

    for d0 in d0_list:
      luu_anh(
          os.path.join(OUTPUT_DIR, "Ideal_Lowpass", f"{name}_ILPF_D0_{d0}.png"),
          ap_dung_bo_loc(fshift, loc_ideal_lpf(D, d0)),
      )
      luu_anh(
          os.path.join(
              OUTPUT_DIR, "Gaussian_Lowpass", f"{name}_GLPF_D0_{d0}.png"
          ),
          ap_dung_bo_loc(fshift, loc_gaussian_lpf(D, d0)),
      )
      for n in (2, 4):
        luu_anh(
            os.path.join(
                OUTPUT_DIR,
                "Butterworth_Lowpass",
                f"{name}_BLPF_n{n}_D0_{d0}.png",
            ),
            ap_dung_bo_loc(fshift, loc_butterworth_lpf(D, d0, n)),
        )

if __name__ == "__main__":
  main()