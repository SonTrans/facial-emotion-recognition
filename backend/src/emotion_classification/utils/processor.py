# ==============================================================================
# processor.py - Các hàm tiền xử lý ảnh khuôn mặt
# Vị trí: backend/src/emotion_classification/utils/processor.py
#
# Chức năng:
#   1. crop_faces()    : Cắt từng khuôn mặt ra từ ảnh gốc dựa theo bounding box
#   2. preprocess_face(): Chuẩn hóa một khuôn mặt để đưa vào model cảm xúc
# ==============================================================================

from __future__ import annotations

import numpy as np
import cv2
from typing import List, Tuple

# Kích thước ảnh đầu vào chuẩn của custom emotion model.
# Thay đổi giá trị này theo đúng kích thước model của bạn.
# Ví dụ: EfficientNet-B0 / ResNet dùng (224, 224); FER2013 dùng (48, 48)
INPUT_SIZE: Tuple[int, int] = (96, 96)  # (width, height) — khớp với input size khi train

# Kiểu chuẩn hóa pixel:
#   "imagenet"  -> mean/std theo ImageNet (phổ biến với ResNet, EfficientNet, ViT)
#   "zero_one"  -> /255.0, đưa về [0, 1]
#   "minus_one" -> /127.5 - 1.0, đưa về [-1, 1] (MobileNet, Inception)
NORMALIZE_MODE: str = "imagenet"

# Giá trị mean và std của ImageNet (kênh RGB)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_faces(
    image: np.ndarray,
    bboxes: List[Tuple[int, int, int, int]],
    padding_ratio: float = 0.10,
) -> List[np.ndarray]:
    """
    Cắt (crop) các khuôn mặt từ ảnh gốc dựa trên danh sách bounding box.

    Args:
        image         : Ảnh gốc dạng numpy array, kênh BGR (đọc bằng OpenCV).
        bboxes        : Danh sách bounding box dạng [(x1, y1, x2, y2), ...].
                        x1,y1 là góc trên-trái; x2,y2 là góc dưới-phải.
        padding_ratio : Tỉ lệ padding mở rộng ra bốn phía để lấy thêm ngữ cảnh.
                        Giá trị 0.10 nghĩa là mở rộng thêm 10% chiều rộng/cao.

    Returns:
        Danh sách các ảnh khuôn mặt (numpy array BGR), có thể rỗng nếu không có bbox.
    """
    cropped_faces: List[np.ndarray] = []
    img_h, img_w = image.shape[:2]  # Lấy kích thước ảnh gốc

    for (x1, y1, x2, y2) in bboxes:
        # Tính padding thêm vào theo tỉ lệ
        box_w = x2 - x1
        box_h = y2 - y1
        pad_x = int(box_w * padding_ratio)
        pad_y = int(box_h * padding_ratio)

        # Áp dụng padding, đảm bảo không vượt biên ảnh
        x1_pad = max(0, x1 - pad_x)
        y1_pad = max(0, y1 - pad_y)
        x2_pad = min(img_w, x2 + pad_x)
        y2_pad = min(img_h, y2 + pad_y)

        # Kiểm tra vùng cắt hợp lệ (tránh crop ảnh rỗng)
        if x2_pad <= x1_pad or y2_pad <= y1_pad:
            continue

        face_crop = image[y1_pad:y2_pad, x1_pad:x2_pad]
        cropped_faces.append(face_crop)

    return cropped_faces


def preprocess_face(
    face_bgr: np.ndarray,
    input_size: Tuple[int, int] = INPUT_SIZE,
    normalize_mode: str = NORMALIZE_MODE,
) -> np.ndarray:
    """
    Tiền xử lý một khuôn mặt đã được crop để đưa vào emotion model.

    Pipeline:
        BGR -> RGB -> resize về INPUT_SIZE -> float32 -> normalize

    Args:
        face_bgr       : Ảnh khuôn mặt BGR (numpy array từ crop_faces()).
        input_size     : Kích thước (width, height) đầu vào của model.
        normalize_mode : Cách chuẩn hóa pixel ("imagenet", "zero_one", "minus_one").

    Returns:
        numpy array shape (C, H, W) float32, sẵn sàng đưa vào PyTorch model.
        Nếu dùng framework khác (TF/Keras), điều chỉnh phần transpose ở cuối.
    """
    # Bước 1: Chuyển BGR (OpenCV) -> RGB (PyTorch/Pillow chuẩn)
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

    # Bước 2: Resize về kích thước chuẩn đầu vào
    # cv2.INTER_AREA tốt hơn khi thu nhỏ; INTER_LINEAR khi phóng to
    face_resized = cv2.resize(face_rgb, input_size, interpolation=cv2.INTER_AREA)

    # Bước 3: Chuyển sang float32 và đưa về [0, 1]
    face_float = face_resized.astype(np.float32) / 255.0  # Shape: (H, W, C)

    # Bước 4: Chuẩn hóa pixel theo mode đã chọn
    if normalize_mode == "imagenet":
        # Chuẩn hóa theo mean/std của ImageNet (phổ biến nhất)
        face_float = (face_float - _IMAGENET_MEAN) / _IMAGENET_STD
    elif normalize_mode == "zero_one":
        # Đã chia /255, giữ nguyên trong [0, 1]
        pass
    elif normalize_mode == "minus_one":
        # Đưa về [-1, 1]
        face_float = face_float * 2.0 - 1.0
    else:
        raise ValueError(f"normalize_mode không hợp lệ: '{normalize_mode}'. "
                         f"Chọn 'imagenet', 'zero_one', hoặc 'minus_one'.")

    # Bước 5: Chuyển từ (H, W, C) -> (C, H, W) theo định dạng PyTorch
    # Nếu dùng TensorFlow/Keras: bỏ dòng transpose, giữ (H, W, C)
    face_chw = np.transpose(face_float, (2, 0, 1))  # Shape: (3, H, W)

    return face_chw  # dtype: float32, range phụ thuộc normalize_mode


def batch_preprocess_faces(
    face_list: List[np.ndarray],
    input_size: Tuple[int, int] = INPUT_SIZE,
    normalize_mode: str = NORMALIZE_MODE,
) -> np.ndarray:
    """
    Tiền xử lý NHIỀU khuôn mặt và gom thành một batch numpy array.

    Args:
        face_list      : Danh sách ảnh khuôn mặt BGR (từ crop_faces()).
        input_size     : Kích thước đầu vào của model.
        normalize_mode : Cách chuẩn hóa pixel.

    Returns:
        numpy array shape (N, C, H, W) float32, N = số khuôn mặt.
        Dùng trực tiếp với torch.from_numpy() để tạo tensor.
    """
    if not face_list:
        # Trả về tensor rỗng nếu không có khuôn mặt nào
        return np.empty((0, 3, input_size[1], input_size[0]), dtype=np.float32)

    processed = [preprocess_face(f, input_size, normalize_mode) for f in face_list]
    return np.stack(processed, axis=0)  # Shape: (N, C, H, W)
