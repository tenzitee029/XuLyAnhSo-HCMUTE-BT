import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flags)

def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1]
    success, buf = cv2.imencode(ext, img)
    if success:
        buf.tofile(path)
    return success

def giai_bai_1(
    input_path=os.path.join(BASE_DIR, "images", "bt1_input.jpg"),
    output_dir=os.path.join(BASE_DIR, "output", "bt1"),
):
    os.makedirs(output_dir, exist_ok=True)
    img = imread_unicode(input_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Lỗi: Không tìm thấy ảnh tại '{input_path}'")
        return
    _, img_binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    # 1. Khử nhiễu trắng nhỏ bằng phép OPENING (Co -> Giãn)
    kernel_noise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    img_denoised = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN, kernel_noise)
    # 2. Tách các vật thể sáng đang dính nhau bằng Erosion đa tỉ lệ + Tái tạo hình thái (thuần hình thái học)
    erode_small = cv2.erode(img_denoised, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    erode_large = cv2.erode(img_denoised, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (85, 85)))
    marker = erode_large.copy()
    kernel_rec = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    while True:
        next_marker = cv2.bitwise_and(cv2.dilate(marker, kernel_rec), img_denoised)
        if np.array_equal(next_marker, marker):
            break
        marker = next_marker
    small_only = cv2.subtract(erode_small, marker)
    img_separated = cv2.bitwise_or(erode_large, small_only)
    # 4. Vẽ đường bao (Contour)
    contours, _ = cv2.findContours(img_separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_contours = cv2.cvtColor(img_separated, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(img_contours, contours, -1, (0, 0, 255), 3)

    imwrite_unicode(os.path.join(output_dir, "1_khu_nhieu_opening.png"), img_denoised)
    imwrite_unicode(os.path.join(output_dir, "2_tach_vat_the_erosion.png"), img_separated)
    imwrite_unicode(os.path.join(output_dir, "3_duong_bao_contour.png"), img_contours)
    print(f"Phát hiện {len(contours)} vật thể.")


def giai_bai_2(
    input_path=os.path.join(BASE_DIR, "images", "bt2_input.jpg"),
    output_dir=os.path.join(BASE_DIR, "output", "bt2"),
):
    os.makedirs(output_dir, exist_ok=True)
    img = imread_unicode(input_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Lỗi: Không tìm thấy ảnh tại '{input_path}'")
        return
    _, img_binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    # 1. Lấp đầy lỗ đen bằng phương pháp Flood Fill từ biên (góc 0,0)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    img_closed = cv2.morphologyEx(img_binary, cv2.MORPH_CLOSE, kernel_close)
    img_floodfill = img_closed.copy()
    h, w = img_closed.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(img_floodfill, mask, (0, 0), 255)
    img_floodfill_inv = cv2.bitwise_not(img_floodfill)
    img_filled = img_closed | img_floodfill_inv
    # 2. Tìm đường bao ngoài cùng
    contours, _ = cv2.findContours(img_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_boundary = cv2.cvtColor(img_filled, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(img_boundary, contours, -1, (0, 255, 0), 3)

    imwrite_unicode(os.path.join(output_dir, "1_da_lap_day_lo.png"), img_filled)
    imwrite_unicode(os.path.join(output_dir, "2_duong_bao_ngoai_cung.png"), img_boundary)
    print("Hoàn thành Bài 2.")


def giai_bai_3(
    input_path=os.path.join(BASE_DIR, "images", "bt3_input.jpg"),
    output_dir=os.path.join(BASE_DIR, "output", "bt3"),
):
    os.makedirs(output_dir, exist_ok=True)
    img = imread_unicode(input_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Lỗi: Không tìm thấy ảnh tại '{input_path}'")
        return
    _, img_binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    # 1. Sửa các nét bị đứt bằng phép CLOSING
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    img_clean = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN, kernel_clean)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    img_repaired = cv2.morphologyEx(img_clean, cv2.MORPH_CLOSE, kernel_close)
    # 2. Làm mảnh/thu hẹp phần chữ dính
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    img_separated = cv2.erode(img_repaired, kernel_erode, iterations=1)
    # 3. Tìm đường bao của từng ký tự
    contours, _ = cv2.findContours(img_separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_result = cv2.cvtColor(img_separated, cv2.COLOR_GRAY2BGR)
    count = 0   
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 15 and h > 25:
            cv2.rectangle(img_result, (x, y), (x + w, y + h), (255, 0, 0), 2)
            count += 1

    imwrite_unicode(os.path.join(output_dir, "1_sua_net_dut_closing.png"), img_repaired)
    imwrite_unicode(os.path.join(output_dir, "2_lam_manh_erosion.png"), img_separated)
    imwrite_unicode(os.path.join(output_dir, "3_phan_vung_ky_tu.png"), img_result)
    print(f"Phân vùng được {count} ký tự.")


if __name__ == "__main__":
    giai_bai_1()
    giai_bai_2()
    giai_bai_3()
