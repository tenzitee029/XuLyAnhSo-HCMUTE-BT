from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np

def doc_anh(img_path: Path) -> np.ndarray | None:
    data = np.fromfile(str(img_path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def luu_anh(img_path: Path, img: np.ndarray) -> None:
    ok, encoded = cv2.imencode(img_path.suffix, img)
    if ok:
        encoded.tofile(str(img_path))

def tien_xu_ly(gray: np.ndarray, ksize: tuple[int, int] = (7, 7), sigma: float = 1.8) -> np.ndarray:
    return cv2.GaussianBlur(gray, ksize, sigmaX=sigma)

def trich_bien_sobel(blurred: np.ndarray, ksize: int = 3) -> np.ndarray:
    grad_x = cv2.Sobel(blurred, cv2.CV_64F, dx=1, dy=0, ksize=ksize)
    grad_y = cv2.Sobel(blurred, cv2.CV_64F, dx=0, dy=1, ksize=ksize)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return cv2.convertScaleAbs(magnitude)

def trich_bien_laplacian(blurred: np.ndarray, ksize: int = 3) -> np.ndarray:
    laplacian = cv2.Laplacian(blurred, cv2.CV_64F, ksize=ksize)
    return cv2.convertScaleAbs(laplacian)


def trich_bien_canny(blurred: np.ndarray) -> tuple[np.ndarray, float, float]:
    otsu_thresh, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    high_thresh = max(25.0, 0.30 * float(otsu_thresh))
    low_thresh = max(8.0, 0.35 * high_thresh)
    edges = cv2.Canny(blurred, low_thresh, high_thresh, L2gradient=True)
    return edges, low_thresh, high_thresh


def tao_mask_tu_bien(edges: np.ndarray) -> np.ndarray:
    # Kích thước kernel tỷ lệ theo kích thước ảnh để nối tốt các đoạn biên bị đứt
    k = max(19, (min(edges.shape) // 25) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=3)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(edges, dtype=np.uint8)
    if contours:
        # Bài toán xét 1 vật thể chính nên chọn đường bao có diện tích lớn nhất
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest_contour], contourIdx=-1, color=255, thickness=cv2.FILLED)
    # Làm mịn nhẹ đường biên của mask bằng Opening
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small_kernel, iterations=1)
    return mask

def ve_contour_len_anh(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = img_bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(2, min(img_bgr.shape[:2]) // 200)
    cv2.drawContours(result, contours, contourIdx=-1, color=(0, 255, 0), thickness=thickness)
    return result

def luu_bang_so_sanh(
    ten_anh: str,
    img_bgr: np.ndarray,
    blurred: np.ndarray,
    sobel: np.ndarray,
    laplacian: np.ndarray,
    canny: np.ndarray,
    mask: np.ndarray,
    contour_img: np.ndarray,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(f"Bài 1 - Phân vùng theo biên: {ten_anh}", fontsize=14, fontweight="bold")

    danh_sach_hinh = [
        ("1. Ảnh gốc", cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), None),
        ("2. Gaussian Blur", blurred, "gray"),
        ("3. Biên Sobel", sobel, "gray"),
        ("4. Biên Laplacian", laplacian, "gray"),
        ("5. Biên Canny (chọn)", canny, "gray"),
        ("6. Mask vật thể", mask, "gray"),
        ("7. Contour trên ảnh gốc", cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB), None),
    ]

    for idx, (tieu_de, anh, cmap) in enumerate(danh_sach_hinh):
        ax = axes[idx // 4, idx % 4]
        ax.imshow(anh, cmap=cmap)
        ax.set_title(tieu_de, fontsize=11)
        ax.axis("off")
    # Ẩn ô thứ 8 không dùng đến
    axes[1, 3].axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / f"{ten_anh}_ket_qua.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def xu_ly_thu_muc(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in extensions)
    if not image_paths:
        print(f"Không tìm thấy ảnh nào trong {input_dir}")
        return
    print(f"Đang xử lý {len(image_paths)} ảnh cho Bài 1...")
    for img_path in image_paths:
        img_bgr = doc_anh(img_path)
        if img_bgr is None:
            print(f"  [Bỏ qua] Không đọc được file: {img_path.name}")
            continue
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = tien_xu_ly(gray)
        sobel = trich_bien_sobel(blurred)
        laplacian = trich_bien_laplacian(blurred)
        canny, low_t, high_t = trich_bien_canny(blurred)
        mask = tao_mask_tu_bien(canny)
        contour_img = ve_contour_len_anh(img_bgr, mask)
        ten_anh = img_path.stem
        luu_anh(output_dir / f"{ten_anh}_mask.png", mask)
        luu_anh(output_dir / f"{ten_anh}_contour.png", contour_img)
        luu_bang_so_sanh(
            ten_anh, img_bgr, blurred, sobel, laplacian, canny, mask, contour_img, output_dir
        )
        print(f"  - {img_path.name}: Canny thresholds = ({low_t:.1f}, {high_t:.1f}) -> Đã lưu kết quả.")

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    xu_ly_thu_muc(base_dir / "input" / "bt1", base_dir / "output" / "bt1")
