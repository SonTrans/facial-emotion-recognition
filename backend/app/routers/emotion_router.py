# ==============================================================================
# emotion_router.py - Router xử lý API nhận diện cảm xúc
# Vị trí: backend/app/routers/emotion_router.py
#
# Chức năng:
#   - Định nghĩa endpoint POST /predict để nhận ảnh upload từ client
#   - Dùng FaceDetector (YOLOv8) để phát hiện khuôn mặt
#   - Dùng EmotionPredictor (custom PyTorch model) để phân loại cảm xúc
#   - Trả về kết quả dạng JSON theo schema PredictResponse
#
# Luồng xử lý:
#   Upload ảnh -> đọc bytes -> numpy array (BGR) -> FaceDetector
#   -> crop_faces -> preprocess_face -> EmotionPredictor -> PredictResponse
# ==============================================================================

import logging
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.emotion_schema import FaceEmotionResult, PredictResponse
from app.schemas.face_schema import BoundingBox

# Import các module từ tầng src
from src.emotion_classification.models.emotion_predictor import (
    EMOTION_EMOJI,
    EmotionPredictor,
)
from src.emotion_classification.models.yolo_detector import FaceDetector
from src.emotion_classification.utils.processor import (
    crop_faces,
    preprocess_face,
)

# Logger cho router này
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------- #
#  Đường dẫn tới file trọng số (weights)                                      #
#  Thư mục weights nằm trong src/emotion_classification/models/weights/       #
# ---------------------------------------------------------------------------- #
_BASE_DIR = Path(__file__).resolve().parent.parent.parent  # = backend/

# Đường dẫn tới weights của YOLO face detection
_YOLO_WEIGHTS = _BASE_DIR / "src" / "emotion_classification" / "models" / "weights" / "yolov8n-face-lindevs.pt"

# Đường dẫn tới weights của emotion classification model
_EMOTION_WEIGHTS = _BASE_DIR / "src" / "emotion_classification" / "models" / "weights" / "best_model.pth"

# ---------------------------------------------------------------------------- #
#  Khởi tạo sẵn FaceDetector và EmotionPredictor khi module được import       #
#  (load model một lần duy nhất lúc server start, tránh load lại mỗi request) #
# ---------------------------------------------------------------------------- #
logger.info("[emotion_router] Đang khởi tạo FaceDetector...")
_face_detector = FaceDetector(
    model_path=_YOLO_WEIGHTS,
    conf_thresh=0.30,   # Hạ xuống để phát hiện tốt hơn với ảnh nhỏ / góc nghiêng
    iou_thresh=0.45,    # Ngưỡng IoU cho NMS
)

logger.info("[emotion_router] Đang khởi tạo EmotionPredictor...")
_emotion_predictor = EmotionPredictor(
    model_path=_EMOTION_WEIGHTS,
    use_fp16=True,      # Dùng FP16 trên GPU để tiết kiệm VRAM
)

# Load trọng số vào bộ nhớ ngay khi khởi động
try:
    _face_detector.load()
    logger.info("[emotion_router] FaceDetector load thành công.")
except Exception as e:
    # Ghi cảnh báo nhưng không crash server — detector sẽ báo lỗi khi dùng
    logger.error(f"[emotion_router] Không thể load FaceDetector: {e}")

try:
    _emotion_predictor.load()
    logger.info("[emotion_router] EmotionPredictor load thành công.")
except Exception as e:
    logger.error(f"[emotion_router] Không thể load EmotionPredictor: {e}")

# ---------------------------------------------------------------------------- #
#  Khởi tạo APIRouter — sẽ được include vào app trong main.py                 #
# ---------------------------------------------------------------------------- #
router = APIRouter(
    prefix="/api",       # Tất cả endpoint trong router này sẽ có tiền tố /api
    tags=["Emotion"],    # Nhóm hiển thị trong Swagger UI (/docs)
)


# ---------------------------------------------------------------------------- #
#  Endpoint POST /api/predict                                                  #
# ---------------------------------------------------------------------------- #
@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Nhận diện cảm xúc từ ảnh upload",
    description=(
        "Nhận một file ảnh (JPG, PNG), phát hiện khuôn mặt bằng YOLOv8, "
        "sau đó phân loại cảm xúc từng khuôn mặt bằng custom PyTorch model. "
        "Trả về danh sách kết quả bao gồm bounding box, nhãn cảm xúc, và độ tin cậy."
    ),
)
async def predict_emotion(
    file: UploadFile = File(..., description="File ảnh cần phân tích (JPG/PNG/WEBP)")
) -> PredictResponse:
    """
    Endpoint chính để nhận diện cảm xúc khuôn mặt.

    Luồng xử lý:
        1. Đọc file bytes từ UploadFile
        2. Decode sang numpy array BGR (OpenCV format)
        3. Phát hiện khuôn mặt bằng FaceDetector (YOLOv8)
        4. Nếu không có mặt -> trả về message phù hợp
        5. Crop từng khuôn mặt, tiền xử lý, và dự đoán cảm xúc
        6. Gom kết quả theo schema PredictResponse và trả về JSON

    Args:
        file: File ảnh upload từ client (multipart/form-data).

    Returns:
        PredictResponse: JSON chứa danh sách kết quả nhận diện cảm xúc.
    """
    try:
        # ------------------------------------------------------------------ #
        # Bước 1: Đọc nội dung file ảnh từ UploadFile                        #
        # ------------------------------------------------------------------ #
        image_bytes = await file.read()

        if not image_bytes:
            # File rỗng — trả lỗi 400 Bad Request
            raise HTTPException(
                status_code=400,
                detail="File ảnh rỗng. Vui lòng upload file ảnh hợp lệ."
            )

        # ------------------------------------------------------------------ #
        # Bước 2: Decode bytes -> numpy array BGR (giống cv2.imread)          #
        # ------------------------------------------------------------------ #
        # np.frombuffer: tạo array 1D từ bytes
        # cv2.imdecode: decode dữ liệu ảnh thành array (H, W, C) BGR
        np_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

        if image_bgr is None:
            # Decode thất bại — file không phải ảnh hợp lệ
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Không thể đọc file ảnh '{file.filename}'. "
                    "Vui lòng upload file ảnh JPG, PNG, hoặc WEBP."
                )
            )

        logger.info(
            f"[predict] Nhận ảnh '{file.filename}', "
            f"kích thước: {image_bgr.shape[1]}x{image_bgr.shape[0]} px"
        )

        # ------------------------------------------------------------------ #
        # Bước 3: Phát hiện khuôn mặt bằng FaceDetector (YOLOv8)             #
        # Trả về danh sách bounding box [(x1, y1, x2, y2), ...]              #
        # ------------------------------------------------------------------ #
        bboxes = _face_detector.detect_faces(image_bgr)

        # ------------------------------------------------------------------ #
        # Bước 4: Nếu không phát hiện được khuôn mặt nào -> báo message     #
        # ------------------------------------------------------------------ #
        if not bboxes:
            logger.info("[predict] Không phát hiện khuôn mặt trong ảnh.")
            return PredictResponse(
                success=True,
                message="Không phát hiện khuôn mặt nào trong ảnh.",
                total_faces=0,
                results=None,
            )

        logger.info(f"[predict] Phát hiện {len(bboxes)} khuôn mặt.")

        # ------------------------------------------------------------------ #
        # Bước 5: Crop và tiền xử lý từng khuôn mặt                          #
        # crop_faces() cắt khuôn mặt với padding 10% mỗi phía               #
        # ------------------------------------------------------------------ #
        cropped_faces = crop_faces(image_bgr, bboxes, padding_ratio=0.10)

        # ------------------------------------------------------------------ #
        # Bước 6: Dự đoán cảm xúc và gom kết quả                             #
        # ------------------------------------------------------------------ #
        face_results = []

        for idx, (bbox_tuple, face_crop) in enumerate(zip(bboxes, cropped_faces)):
            x1, y1, x2, y2 = bbox_tuple

            # Tiền xử lý: BGR -> RGB -> resize -> normalize -> (C, H, W)
            face_preprocessed = preprocess_face(face_crop)

            # Dự đoán cảm xúc -> trả về (label, confidence, all_scores)
            emotion_label, confidence, all_scores = _emotion_predictor.predict_emotion(
                face_preprocessed
            )

            # Lấy emoji tương ứng cảm xúc (mặc định "❓" nếu không tìm thấy)
            emoji = EMOTION_EMOJI.get(emotion_label, "❓")

            # Tạo object kết quả theo schema
            face_result = FaceEmotionResult(
                face_index=idx + 1,                       # Đánh số từ 1
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                emotion=emotion_label,
                emotion_emoji=emoji,
                confidence=round(confidence, 4),          # Làm tròn 4 chữ số
                all_scores={k: round(v, 4) for k, v in all_scores.items()},
            )
            face_results.append(face_result)

            logger.debug(
                f"[predict] Khuôn mặt {idx + 1}: {emotion_label} "
                f"({confidence:.2%}) | bbox=({x1},{y1},{x2},{y2})"
            )

        # ------------------------------------------------------------------ #
        # Bước 7: Trả về kết quả JSON theo schema PredictResponse             #
        # ------------------------------------------------------------------ #
        return PredictResponse(
            success=True,
            message=f"Phát hiện và phân tích thành công {len(face_results)} khuôn mặt.",
            total_faces=len(face_results),
            results=face_results,
        )

    except HTTPException:
        # Re-raise HTTPException để FastAPI tự xử lý (không bọc lại)
        raise

    except Exception as e:
        # Bắt tất cả các lỗi không mong đợi (lỗi model, lỗi xử lý ảnh, v.v.)
        logger.error(f"[predict] Lỗi không xác định: {e}", exc_info=True)
        return PredictResponse(
            success=False,
            message=f"Đã xảy ra lỗi trong quá trình xử lý: {str(e)}",
            total_faces=0,
            results=None,
        )


# ---------------------------------------------------------------------------- #
#  Endpoint GET /api/health — kiểm tra trạng thái server và model             #
# ---------------------------------------------------------------------------- #
@router.get(
    "/health",
    summary="Kiểm tra trạng thái server",
    tags=["Health"],
)
def health_check():
    """
    Endpoint đơn giản để kiểm tra server có hoạt động không
    và các model đã được load chưa.
    """
    return {
        "status": "ok",
        "face_detector_loaded": _face_detector.is_loaded,
        "emotion_predictor_loaded": _emotion_predictor.is_loaded,
    }
