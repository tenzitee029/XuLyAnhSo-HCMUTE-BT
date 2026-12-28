import os
import cv2
import numpy as np

INPUT_DIR = "dataset"
OUTPUT_DIR = "output_bai2"
EXTS = (".png", ".jpg", ".jpeg", ".bmp")

def doc_anh_xam(path):
  data = np.fromfile(path, dtype=np.uint8)
  return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

def luu_anh(path, img):
  ext = os.path.splitext(path)[1]
  ok, buf = cv2.imencode(ext, img)
  if ok:
    buf.tofile(path)

def dft_giua_tam(img):
  dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
  return np.fft.fftshift(dft, axes=(0, 1))

def idft_giua_tam(fshift):
  ishift = np.fft.ifftshift(fshift, axes=(0, 1))
  back = cv2.idft(ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
  return np.clip(back, 0, 255).astype(np.uint8)

def ma_tran_khoang_cach(shape):
  h, w = shape
  u, v = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
  return np.sqrt((u - h / 2) ** 2 + (v - w / 2) ** 2)

def loc_ideal_hpf(D, D0):
  return (D > D0).astype(np.float32)

def loc_butterworth_hpf(D, D0, n):
  H = np.zeros_like(D, dtype=np.float32)
  mask = D > 0
  H[mask] = 1.0 / (1.0 + (D0 / D[mask]) ** (2 * n))
  return H

def loc_gaussian_hpf(D, D0):
  return (1.0 - np.exp(-(D**2) / (2 * D0**2))).astype(np.float32)

def loc_laplace_tan_so(gray, D, c=-1.0):
  f = np.float32(gray) / 255.0
  H_lap = (-4.0 * (np.pi**2) * (D**2)).astype(np.float32)

  lap_shift = dft_giua_tam(f) * np.repeat(H_lap[:, :, np.newaxis], 2, axis=2)
  lap_ishift = np.fft.ifftshift(lap_shift, axes=(0, 1))
  lap = cv2.idft(lap_ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)

  max_val = np.max(np.abs(lap))
  if max_val > 0:
    lap = lap / max_val

  out = f + c * lap
  return np.clip(out * 255.0, 0, 255).astype(np.uint8)

def ap_dung_bo_loc(fshift, H):
  H2 = np.repeat(H[:, :, np.newaxis], 2, axis=2)
  return idft_giua_tam(fshift * H2)

def main():
  os.makedirs(os.path.join(OUTPUT_DIR, "Ideal_Highpass"), exist_ok=True)
  os.makedirs(os.path.join(OUTPUT_DIR, "Butterworth_Highpass"), exist_ok=True)
  os.makedirs(os.path.join(OUTPUT_DIR, "Gaussian_Highpass"), exist_ok=True)
  os.makedirs(os.path.join(OUTPUT_DIR, "Laplacian_Frequency"), exist_ok=True)

  files = [f for f in sorted(os.listdir(INPUT_DIR)) if f.lower().endswith(EXTS)][:10]
  d0_list = [20, 40, 80]

  for fname in files:
    gray = doc_anh_xam(os.path.join(INPUT_DIR, fname))
    if gray is None:
      continue

    name = os.path.splitext(fname)[0]
    fshift = dft_giua_tam(gray)
    D = ma_tran_khoang_cach(gray.shape)

    for d0 in d0_list:
      luu_anh(
          os.path.join(
              OUTPUT_DIR, "Ideal_Highpass", f"{name}_IHPF_D0_{d0}.png"
          ),
          ap_dung_bo_loc(fshift, loc_ideal_hpf(D, d0)),
      )
      luu_anh(
          os.path.join(
              OUTPUT_DIR, "Gaussian_Highpass", f"{name}_GHPF_D0_{d0}.png"
          ),
          ap_dung_bo_loc(fshift, loc_gaussian_hpf(D, d0)),
      )
      for n in (1, 2):
        luu_anh(
            os.path.join(
                OUTPUT_DIR,
                "Butterworth_Highpass",
                f"{name}_BHPF_n{n}_D0_{d0}.png",
            ),
            ap_dung_bo_loc(fshift, loc_butterworth_hpf(D, d0, n)),
        )

    luu_anh(
        os.path.join(OUTPUT_DIR, "Laplacian_Frequency", f"{name}_Laplace.png"),
        loc_laplace_tan_so(gray, D, c=-1.0),
    )

if __name__ == "__main__":
  main()