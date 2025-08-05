#!/usr/bin/env python3
"""
jpg2npy.py
----------
Đọc ảnh (jpg/png/…) -> chuyển thành NumPy ndarray -> lưu file .npy

Cài đặt (một lần):
    pip install opencv-python numpy

Sử dụng:
    python jpg2npy.py input.jpg output.npy
    # Nếu không truyền output.npy, script tự tạo cùng tên (input.npy)
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def jpg_to_npy(jpg_path, npy_path) -> Path:
    jpg_path = Path(jpg_path).expanduser().resolve()

    # Tự động sinh tên file .npy nếu chưa chỉ định
    if npy_path is None:
        npy_path = jpg_path.with_suffix(".npy")
    else:
        npy_path = Path(npy_path).expanduser().resolve()

    # Đọc ảnh (BGR uint8) – dùng cv2.IMREAD_COLOR hoặc GRAYSCALE tùy bạn
    img = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {jpg_path}")

    # Lưu mảng NumPy
    np.save(npy_path, img.astype(np.uint8))
    return npy_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cách dùng: python jpg2npy.py input.jpg [output.npy]")

    input_img = sys.argv[1]
    output_npy = sys.argv[2] if len(sys.argv) > 2 else None

    saved = jpg_to_npy(input_img, output_npy)
    print(f"✅  Đã lưu ảnh dưới dạng NumPy: {saved}")
