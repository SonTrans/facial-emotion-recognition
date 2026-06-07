# ==============================================================================
# yolo_detector.py - Module phát hiện khuôn mặt bằng YOLOv8
# Vị trí: backend/src/emotion_classification/models/yolo_detector.py
#
# Chức năng:
#   - Load model yolov8n-face.pt (face detection chuyên biệt)
#   - Phát hiện các khuôn mặt trong ảnh, trả về tọa độ bounding box
#
# Lưu ý tối ưu GPU 4GB VRAM:
#   - Dùng half-precision (FP16) trên GPU để tiết kiệm VRAM
#   - Model yolov8n (nano) rất nhẹ, phù hợp GPU nhỏ
# ==============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Logger riêng cho module này
logger = logging.getLogger(__name__)

# Kiểu dữ liệu bounding box: (x1, y1, x2, y2) tọa độ pixel tuyệt đối
BBox = Tuple[int, int, int, int]


class FaceDetector:
    """
    Class bọc model YOLOv8 để phát hiện khuôn mặt trong ảnh tĩnh.

    Attributes:
        model_path  : Đường dẫn tới file trọng số yolov8n-face.pt
        conf_thresh : Ngưỡng confidence tối thiểu để chấp nhận một detection
        iou_thresh  : Ngưỡng IoU cho Non-Maximum Suppression (NMS)
        device      : Thiết bị chạy model ("cuda", "cpu")
        _model      : Đối tượng YOLO đã được load (lazy loading)
    """

    def __init__(
        self,
        model_path: str | Path,
        conf_thresh: float = 0.45,
        iou_thresh: float  = 0.45,
        device: str | None = None,
    ) -> None:
        """
        Khởi tạo FaceDetector.

        Args:
            model_path  : Đường dẫn tới file .pt của YOLOv8 face model.
            conf_thresh : Ngưỡng confidence [0, 1]. Giảm xuống nếu miss detection nhiều.
            iou_thresh  : Ngưỡng IoU [0, 1] cho NMS. Tăng lên nếu bị lọc quá nhiều.
            device      : "cuda", "cpu", hoặc None (tự động chọn).
        """
        self.model_path  = Path(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh  = iou_thresh

        # Tự động chọn GPU nếu có, fallback về CPU
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Chưa load model ngay (lazy loading) - tiết kiệm tài nguyên khi import
        self._model: YOLO | None = None

        logger.info(
            f"[FaceDetector] Khởi tạo: model={self.model_path.name}, "
            f"device={self.device}, conf={conf_thresh}, iou={iou_thresh}"
        )

    def load(self) -> None:
        """
        Load trọng số YOLOv8 vào bộ nhớ.
        Gọi hàm này một lần duy nhất khi khởi động server (startup event).

        Tối ưu GPU 4GB:
            - Nếu device là CUDA, model tự động dùng FP16 (half-precision).
            - YOLOv8n-face có < 4M params, chiếm rất ít VRAM (< 200MB).
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số YOLOv8: {self.model_path}\n"
                f"Hãy tải về từ: https://github.com/akanametov/yolov8-face "
                f"và đặt vào thư mục weights/"
            )

        logger.info(f"[FaceDetector] Đang load model từ: {self.model_path} ...")
        self._model = YOLO(str(self.model_path))

        # Chuyển model sang device (GPU/CPU)
        self._model.to(self.device)

        # Lưu ý: KHÔNG gọi .half() thủ công ở đây vì Ultralytics cần
        # fuse Conv+BN layers trước (xảy ra trong lần predict() đầu tiên).
        # Thay vào đó, truyền half=True vào predict() để Ultralytics tự xử lý đúng thứ tự.
        logger.info(
            f"[FaceDetector] Load model thành công! "
            f"FP16={'bật' if self.device == 'cuda' else 'tắt (CPU)'}"
        )

        logger.info("[FaceDetector] Load model thành công!")

    def detect_faces(
        self,
        image: np.ndarray,
        max_det: int = 20,
    ) -> List[BBox]:
        """
        Phát hiện khuôn mặt trong một ảnh.

        Args:
            image   : Ảnh đầu vào dạng numpy array BGR (từ cv2.imread hoặc tương đương).
            max_det : Số khuôn mặt tối đa cần phát hiện trong một ảnh.

        Returns:
            Danh sách bounding box [(x1, y1, x2, y2), ...].
            Tọa độ là pixel tuyệt đối (int), góc trên-trái và góc dưới-phải.
            Trả về list rỗng [] nếu không phát hiện được khuôn mặt nào.

        Raises:
            RuntimeError: Nếu model chưa được load (chưa gọi load()).
        """
        # Kiểm tra model đã được load chưa
        if self._model is None:
            raise RuntimeError(
                "[FaceDetector] Model chưa được load. "
                "Hãy gọi detector.load() trước khi gọi detect_faces()."
            )

        # Kiểm tra ảnh đầu vào hợp lệ
        if image is None or image.size == 0:
            logger.warning("[FaceDetector] Ảnh đầu vào rỗng hoặc None, bỏ qua.")
            return []

        # Chạy inference bằng YOLOv8
        # verbose=False: tắt log của ultralytics để tránh spam console
        results = self._model.predict(
            source   = image,
            conf     = self.conf_thresh,
            iou      = self.iou_thresh,
            max_det  = max_det,
            device   = self.device,
            half     = False,   # Tắt FP16: RTX 3050 Laptop gặp CUDNN_STATUS_NOT_SUPPORTED
            verbose  = False,
        )

        bboxes: List[BBox] = []

        # Xử lý kết quả từ YOLO (có thể nhiều ảnh nếu batch, ta chỉ dùng 1)
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                # Không phát hiện được khuôn mặt nào
                continue

            # Lấy tọa độ bounding box dạng xyxy (góc trên-trái, góc dưới-phải)
            # result.boxes.xyxy: tensor shape (N, 4) - float
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()  # Chuyển về numpy

            for box in boxes_xyxy:
                x1, y1, x2, y2 = box
                # Chuyển sang int và clip để không vượt biên ảnh
                img_h, img_w = image.shape[:2]
                x1 = max(0, int(x1))
                y1 = max(0, int(y1))
                x2 = min(img_w, int(x2))
                y2 = min(img_h, int(y2))
                bboxes.append((x1, y1, x2, y2))

        logger.debug(f"[FaceDetector] Phát hiện {len(bboxes)} khuôn mặt.")
        return bboxes

    def detect_with_confidence(
        self,
        image: np.ndarray,
        max_det: int = 20,
    ) -> List[Tuple[BBox, float]]:
        """
        Phát hiện khuôn mặt kèm theo điểm confidence của detector.

        Args:
            image   : Ảnh BGR numpy array.
            max_det : Số khuôn mặt tối đa.

        Returns:
            Danh sách [(bbox, conf_score), ...] trong đó:
                bbox       = (x1, y1, x2, y2)
                conf_score = float [0, 1], độ tin cậy của face detection
        """
        if self._model is None:
            raise RuntimeError("[FaceDetector] Model chưa được load.")

        if image is None or image.size == 0:
            return []

        results = self._model.predict(
            source  = image,
            conf    = self.conf_thresh,
            iou     = self.iou_thresh,
            max_det = max_det,
            device  = self.device,
            half    = False,   # Tắt FP16: RTX 3050 Laptop gặp CUDNN_STATUS_NOT_SUPPORTED
            verbose = False,
        )

        detections: List[Tuple[BBox, float]] = []
        img_h, img_w = image.shape[:2]

        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue

            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confs      = result.boxes.conf.cpu().numpy()  # Confidence scores

            for box, conf in zip(boxes_xyxy, confs):
                x1 = max(0, int(box[0]))
                y1 = max(0, int(box[1]))
                x2 = min(img_w, int(box[2]))
                y2 = min(img_h, int(box[3]))
                detections.append(((x1, y1, x2, y2), float(conf)))

        return detections

    @property
    def is_loaded(self) -> bool:
        """Kiểm tra model đã được load chưa."""
        return self._model is not None
