# ==============================================================================
# emotion_predictor.py - Module phân loại cảm xúc khuôn mặt
# Vị trí: backend/src/emotion_classification/models/emotion_predictor.py
#
# Chức năng:
#   - Load custom PyTorch model (.pt) phân loại 7 cảm xúc
#   - Dự đoán cảm xúc từ ảnh khuôn mặt đã được tiền xử lý (từ processor.py)
#
# Tối ưu GPU 4GB VRAM:
#   - Dùng torch.inference_mode() thay vì no_grad() (nhanh hơn ~10%)
#   - Hỗ trợ FP16 inference để tiết kiệm VRAM
#   - Giải phóng cache CUDA sau khi load xong
# ==============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

# Logger riêng cho module này
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------- #
#  Danh sách 7 nhãn cảm xúc (theo thứ tự class index trong model)             #
#  Thứ tự này phải KHỚP với thứ tự labels khi train custom model của bạn.     #
#  Chỉnh sửa danh sách này nếu model của bạn dùng thứ tự khác.               #
# ---------------------------------------------------------------------------- #
EMOTION_LABELS: List[str] = [
    "Angry",     # 0 - Tức giận
    "Disgust",   # 1 - Ghê tởm
    "Fear",      # 2 - Sợ hãi
    "Happy",     # 3 - Vui vẻ
    "Neutral",   # 4 - Bình thường
    "Sad",       # 5 - Buồn bã
    "Surprise",  # 6 - Ngạc nhiên
]

# Emoji tương ứng với từng cảm xúc (dùng cho frontend hiển thị)
EMOTION_EMOJI: Dict[str, str] = {
    "Angry":    "😠",
    "Disgust":  "🤢",
    "Fear":     "😨",
    "Happy":    "😊",
    "Neutral":  "😐",
    "Sad":      "😢",
    "Surprise": "😲",
}

# Kiểu trả về của predict_emotion
EmotionResult = Tuple[str, float, Dict[str, float]]
#   str            : Nhãn cảm xúc dự đoán (ví dụ "Happy")
#   float          : Confidence của nhãn đó [0.0, 1.0]
#   Dict[str,float]: Phân phối xác suất đầy đủ cho tất cả 7 nhãn


class EmotionPredictor:
    """
    Class load và chạy inference cho custom emotion classification model.

    Hỗ trợ 2 loại file model:
        1. .pt (TorchScript)  : torch.jit.load()         — khuyến nghị
        2. .pt (state_dict)   : Cần khai báo architecture — xem load() bên dưới
        3. .h5(Keras/TF)      : Cần cài tensorflow, dùng tf.keras.models.load_model()

    Attributes:
        model_path   : Đường dẫn tới file trọng số emotion model
        labels       : Danh sách tên cảm xúc theo thứ tự class index
        device       : Thiết bị chạy inference ("cuda" / "cpu")
        use_fp16     : Có dùng half-precision (FP16) không
        _model       : Đối tượng model đã được load
    """

    def __init__(
        self,
        model_path: str | Path,
        labels: List[str]    = EMOTION_LABELS,
        device: str | None   = None,
        use_fp16: bool       = True,
    ) -> None:
        """
        Khởi tạo EmotionPredictor.

        Args:
            model_path : Đường dẫn tới file .pt của custom emotion model.
            labels     : Danh sách nhãn cảm xúc theo đúng thứ tự class index.
            device     : "cuda", "cpu", hoặc None (tự động chọn).
            use_fp16   : True để dùng FP16 trên GPU (tiết kiệm VRAM ~50%).
                         Tự động tắt nếu device là CPU (CPU không hỗ trợ FP16).
        """
        self.model_path  = Path(model_path)
        self.labels      = labels
        self.num_classes = len(labels)

        # Tự động chọn GPU nếu có
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # FP16 chỉ hỗ trợ trên CUDA
        self.use_fp16 = use_fp16 and (self.device == "cuda")

        # Chưa load model (lazy)
        self._model: nn.Module | None = None

        logger.info(
            f"[EmotionPredictor] Khởi tạo: model={self.model_path.name}, "
            f"device={self.device}, fp16={self.use_fp16}, classes={self.num_classes}"
        )

    def load(self) -> None:
        """
        Load trọng số custom emotion model vào bộ nhớ.
        Gọi một lần duy nhất lúc server khởi động.

        Chiến lược load (theo thứ tự ưu tiên):
            1. Thử load TorchScript model (torch.jit.load) — không cần khai báo arch
            2. Fallback: load state_dict (yêu cầu định nghĩa architecture trong load_model.py)

        Tối ưu bộ nhớ GPU 4GB:
            - map_location đưa trực tiếp weights về đúng device, không qua CPU (tiết kiệm RAM)
            - FP16 giảm VRAM gần 50% so với FP32
            - torch.cuda.empty_cache() sau load để giải phóng fragment memory
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file model cảm xúc: {self.model_path}\n"
                f"Hãy đặt file .pt vào: backend/src/emotion_classification/models/weights/"
            )

        logger.info(f"[EmotionPredictor] Đang load model từ: {self.model_path} ...")

        # --- Chiến lược 1: TorchScript model (torch.jit.load) ---
        # Loại model này đã bao gồm kiến trúc, không cần khai báo class
        try:
            self._model = torch.jit.load(
                str(self.model_path),
                map_location=self.device,  # Load thẳng vào device đích
            )
            self._model.eval()
            logger.info("[EmotionPredictor] Load thành công dạng TorchScript.")

        except Exception as torchscript_err:
            # --- Chiến lược 2: Full-model save hoặc state_dict ---
            logger.warning(
                f"[EmotionPredictor] TorchScript load thất bại: {torchscript_err}\n"
                f"Thử load dạng full-model / state_dict..."
            )
            try:
                from src.emotion_classification.models.load_model import (
                    Block, Resnet, Resnet18, build_emotion_model,
                )

                # Inject class vào __main__ để torch.load tìm thấy khi unpickle
                # (cần thiết vì model được lưu với torch.save(model, path)
                #  và class được định nghĩa trong __main__ lúc train)
                import __main__
                __main__.Resnet = Resnet
                __main__.Block  = Block

                loaded = torch.load(
                    str(self.model_path),
                    map_location=self.device,
                    weights_only=False,   # Cần False vì file chứa full model object
                )

                if isinstance(loaded, torch.nn.Module):
                    # Trường hợp torch.save(model, path) — dùng luôn
                    self._model = loaded
                    self._model.to(self.device)
                    self._model.eval()
                    logger.info("[EmotionPredictor] Load thành công dạng full-model.")
                elif isinstance(loaded, dict):
                    # Trường hợp torch.save(model.state_dict(), path)
                    self._model = build_emotion_model(num_classes=self.num_classes)
                    self._model.load_state_dict(loaded, strict=False)
                    self._model.to(self.device)
                    self._model.eval()
                    logger.info("[EmotionPredictor] Load thành công dạng state_dict.")
                else:
                    raise RuntimeError(
                        f"[EmotionPredictor] Định dạng file không nhận dạng được: {type(loaded)}"
                    )

                # --- Rebuild model sạch: bỏ qua các key thừa như aug.* ---
                # Model gốc lưu cả self.aug (augmentation lúc train) trong state_dict.
                # Fresh model không có aug → dùng strict=False để bỏ qua key thừa.
                try:
                    from src.emotion_classification.models.load_model import build_emotion_model
                    saved_state = self._model.state_dict()
                    fresh_model = build_emotion_model(num_classes=self.num_classes)
                    missing, unexpected = fresh_model.load_state_dict(saved_state, strict=False)
                    if unexpected:
                        logger.warning(
                            f"[EmotionPredictor] Bỏ qua {len(unexpected)} key thừa "
                            f"(aug.*...): {unexpected[:3]}"
                        )
                    if missing:
                        logger.warning(f"[EmotionPredictor] Thiếu key: {missing[:3]}")
                    fresh_model.to(self.device)
                    fresh_model.eval()
                    self._model = fresh_model
                    logger.info("[EmotionPredictor] Rebuild model thành công (không có aug).")
                except Exception as rebuild_err:
                    logger.warning(f"[EmotionPredictor] Bỏ qua rebuild: {rebuild_err}")

                # Tắt FP16: model gốc FP32, dùng FP16 gây lỗi BatchNorm1d dtype mismatch
                self.use_fp16 = False

            except Exception as load_err:
                raise RuntimeError(
                    f"[EmotionPredictor] Không thể load model:\n"
                    f"  TorchScript error : {torchscript_err}\n"
                    f"  Full-model error  : {load_err}"
                ) from load_err

        # Chuyển sang FP16 để tiết kiệm VRAM (chỉ trên GPU)
        if self.use_fp16:
            self._model.half()
            logger.info("[EmotionPredictor] Đã bật FP16 (half-precision) trên GPU.")

        # Giải phóng fragment memory sau khi load
        if self.device == "cuda":
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated() / 1024**2
            logger.info(f"[EmotionPredictor] VRAM đang dùng: {allocated:.1f} MB")

        logger.info("[EmotionPredictor] Load model thành công!")

    @torch.inference_mode()
    def predict_emotion(self, face_chw: np.ndarray) -> EmotionResult:
        """
        Dự đoán cảm xúc từ một khuôn mặt đã tiền xử lý.

        Args:
            face_chw : numpy array shape (C, H, W) float32 — đầu ra của processor.preprocess_face().
                       Không cần unsqueeze (hàm này tự thêm batch dimension).

        Returns:
            Tuple gồm:
                label       : Tên cảm xúc dự đoán (str), ví dụ "Happy"
                confidence  : Xác suất cao nhất (float) [0.0, 1.0]
                all_scores  : Dict {emotion_name: probability} cho tất cả 7 nhãn

        Raises:
            RuntimeError: Nếu model chưa load.
            ValueError  : Nếu shape đầu vào không hợp lệ.
        """
        if self._model is None:
            raise RuntimeError(
                "[EmotionPredictor] Model chưa được load. "
                "Gọi predictor.load() trước khi dự đoán."
            )

        # Kiểm tra shape đầu vào
        if face_chw.ndim != 3:
            raise ValueError(
                f"[EmotionPredictor] Mong đợi array 3D (C, H, W), "
                f"nhận được shape: {face_chw.shape}"
            )

        # Chuyển numpy array -> PyTorch tensor và thêm batch dimension
        # face_chw: (C, H, W) -> tensor shape: (1, C, H, W)
        tensor = torch.from_numpy(face_chw).unsqueeze(0).to(self.device)

        # Chuyển sang FP16 nếu model dùng FP16
        if self.use_fp16:
            tensor = tensor.half()

        # Chạy inference
        logits = self._model(tensor)  # Output shape: (1, num_classes)

        # Áp dụng Softmax để lấy xác suất (logits -> probabilities)
        probs = torch.softmax(logits, dim=1)  # Shape: (1, 7)
        probs_np = probs.squeeze(0).cpu().float().numpy()  # Shape: (7,)

        # Lấy class có xác suất cao nhất
        class_idx  = int(np.argmax(probs_np))
        confidence = float(probs_np[class_idx])
        label      = self.labels[class_idx]

        # Tạo dict phân phối xác suất đầy đủ
        all_scores: Dict[str, float] = {
            self.labels[i]: float(probs_np[i])
            for i in range(self.num_classes)
        }

        logger.debug(
            f"[EmotionPredictor] Dự đoán: {label} ({confidence:.2%}) | "
            f"Scores: { {k: f'{v:.3f}' for k, v in all_scores.items()} }"
        )

        return label, confidence, all_scores

    @torch.inference_mode()
    def predict_batch(
        self, faces_batch: np.ndarray
    ) -> List[EmotionResult]:
        """
        Dự đoán cảm xúc cho NHIỀU khuôn mặt cùng lúc (batch inference).
        Hiệu quả hơn so với gọi predict_emotion() nhiều lần.

        Args:
            faces_batch : numpy array shape (N, C, H, W) float32
                          — đầu ra của processor.batch_preprocess_faces().
                          N = số khuôn mặt cần xử lý.

        Returns:
            Danh sách N phần tử, mỗi phần tử là EmotionResult (label, conf, all_scores).
        """
        if self._model is None:
            raise RuntimeError("[EmotionPredictor] Model chưa được load.")

        if faces_batch.shape[0] == 0:
            # Không có khuôn mặt nào để xử lý
            return []

        # Chuyển batch sang tensor
        tensor = torch.from_numpy(faces_batch).to(self.device)
        if self.use_fp16:
            tensor = tensor.half()

        # Batch inference — nhanh hơn nhiều so với xử lý từng ảnh
        logits = self._model(tensor)        # Shape: (N, num_classes)
        probs  = torch.softmax(logits, dim=1)  # Shape: (N, num_classes)
        probs_np = probs.cpu().float().numpy()  # Chuyển về numpy

        results: List[EmotionResult] = []
        for i in range(probs_np.shape[0]):
            class_idx  = int(np.argmax(probs_np[i]))
            confidence = float(probs_np[i, class_idx])
            label      = self.labels[class_idx]
            all_scores = {self.labels[j]: float(probs_np[i, j]) for j in range(self.num_classes)}
            results.append((label, confidence, all_scores))

        return results

    @property
    def is_loaded(self) -> bool:
        """Kiểm tra model đã được load chưa."""
        return self._model is not None
