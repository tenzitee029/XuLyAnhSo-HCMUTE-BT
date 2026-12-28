from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np

def doc_anh_xam(img_path: Path) -> np.ndarray | None:
    data = np.fromfile(str(img_path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

def tien_xu_ly(gray: np.ndarray, ksize: tuple[int, int] = (5, 5), sigma: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, ksize, sigmaX=sigma)
    normalized = cv2.normalize(blurred, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)

def phan_nguong_otsu(img_gray: np.ndarray) -> tuple[float, np.ndarray]:
    nguong, mask = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(nguong), mask

def phan_nguong_isodata(
    img_gray: np.ndarray, delta_t: float = 0.5, max_iter: int = 100
) -> tuple[float, np.ndarray, int]:
    t_hien_tai = float(np.mean(img_gray))
    so_vong_lap = 0
    for _ in range(max_iter):
        so_vong_lap += 1
        nhom_1 = img_gray[img_gray <= t_hien_tai]
        nhom_2 = img_gray[img_gray > t_hien_tai]
        if nhom_1.size == 0 or nhom_2.size == 0:
            break
        mu_1 = float(np.mean(nhom_1))
        mu_2 = float(np.mean(nhom_2))
        t_moi = 0.5 * (mu_1 + mu_2)
        if abs(t_moi - t_hien_tai) < delta_t:
            t_hien_tai = t_moi
            break
        t_hien_tai = t_moi
    mask = np.where(img_gray > t_hien_tai, 255, 0).astype(np.uint8)
    return t_hien_tai, mask, so_vong_lap

def danh_gia_vung_phan_tach(mask: np.ndarray) -> tuple[float, int]:
    ty_le_fg = 100.0 * float(np.count_nonzero(mask)) / float(mask.size)
    num_labels, _ = cv2.connectedComponents(mask)
    so_vung_lien_thong = max(0, num_labels - 1)  # Trừ nhãn 0 (nền)
    return ty_le_fg, so_vung_lien_thong

def luu_figure_3_hinh(
    ten_anh: str,
    gray_goc: np.ndarray,
    t_otsu: float,
    mask_otsu: np.ndarray,
    t_iso: float,
    mask_iso: np.ndarray,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Bài 2 - Phân vùng bằng ngưỡng tự động: {ten_anh}", fontsize=14, fontweight="bold")

    cac_hinh = [
        ("Ảnh gốc (để đối chiếu)", gray_goc),
        (f"Otsu (T = {t_otsu:.2f})", mask_otsu),
        (f"IsoData (T = {t_iso:.2f})", mask_iso),
    ]

    for ax, (tieu_de, anh) in zip(axes, cac_hinh):
        ax.imshow(anh, cmap="gray")
        ax.set_title(tieu_de, fontsize=12)
        ax.axis("off")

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

    dong_bao_cao = [
        "SO SÁNH KẾT QUẢ PHÂN VÙNG OTSU VÀ ISODATA",
        "=" * 78,
        f"{'Ảnh':<10} | {'T_Otsu':>7} | {'FG_Otsu(%)':>10} | {'Vùng_Otsu':>9} | {'T_IsoData':>9} | {'FG_Iso(%)':>9} | {'Vùng_Iso':>8} | {'Iter':>4}",
        "-" * 78,
    ]

    print(f"Đang xử lý {len(image_paths)} ảnh cho Bài 2...")
    for img_path in image_paths:
        gray_goc = doc_anh_xam(img_path)
        if gray_goc is None:
            print(f"  [Bỏ qua] Không đọc được file: {img_path.name}")
            continue

        preprocessed = tien_xu_ly(gray_goc)
        t_otsu, mask_otsu = phan_nguong_otsu(preprocessed)
        t_iso, mask_iso, so_vong_lap = phan_nguong_isodata(preprocessed)

        fg_otsu, vung_otsu = danh_gia_vung_phan_tach(mask_otsu)
        fg_iso, vung_iso = danh_gia_vung_phan_tach(mask_iso)

        ten_anh = img_path.stem
        luu_figure_3_hinh(ten_anh, gray_goc, t_otsu, mask_otsu, t_iso, mask_iso, output_dir)

        dong = (
            f"{ten_anh:<10} | {t_otsu:>7.2f} | {fg_otsu:>10.2f} | {vung_otsu:>9d} | "
            f"{t_iso:>9.2f} | {fg_iso:>9.2f} | {vung_iso:>8d} | {so_vong_lap:>4d}"
        )
        dong_bao_cao.append(dong)

    noi_dung = "\n".join(dong_bao_cao)
    (output_dir / "so_sanh.txt").write_text(noi_dung, encoding="utf-8")
    print(noi_dung)

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    xu_ly_thu_muc(base_dir / "input" / "bt2", base_dir / "output" / "bt2")
