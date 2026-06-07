# ==============================================================================
# emotion_schema.py - Pydantic schema cho kết quả nhận diện cảm xúc
# Vị trí: backend/app/schemas/emotion_schema.py
#
# Chức năng:
#   - Định nghĩa cấu trúc JSON trả về của API /predict
#   - Bao gồm thông tin bounding box, nhãn cảm xúc, độ tin cậy, và emoji
# ==============================================================================

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.face_schema import BoundingBox


class FaceEmotionResult(BaseModel):
    """
    Kết quả nhận diện cảm xúc cho MỘT khuôn mặt trong ảnh.

    Mỗi khuôn mặt phát hiện được sẽ tương ứng với một object này,
    bao gồm đầy đủ vị trí (bbox), cảm xúc dự đoán, và điểm tin cậy.
    """

    # Thứ tự khuôn mặt trong ảnh (bắt đầu từ 1)
    face_index: int = Field(..., description="Số thứ tự khuôn mặt (bắt đầu từ 1)")

    # Tọa độ bounding box của khuôn mặt
    bbox: BoundingBox = Field(..., description="Tọa độ bounding box (x1, y1, x2, y2)")

    # Nhãn cảm xúc dự đoán, ví dụ: "Happy", "Sad", "Angry"
    emotion: str = Field(..., description="Nhãn cảm xúc dự đoán")

    # Emoji tương ứng với cảm xúc (dùng cho UI frontend)
    emotion_emoji: str = Field(..., description="Emoji tương ứng cảm xúc")

    # Độ tin cậy của dự đoán (giá trị từ 0.0 đến 1.0)
    confidence: float = Field(..., ge=0.0, le=1.0, description="Độ tin cậy [0.0, 1.0]")

    # Phân phối xác suất đầy đủ của tất cả 7 nhãn cảm xúc
    all_scores: Dict[str, float] = Field(
        ...,
        description="Xác suất dự đoán cho tất cả 7 cảm xúc"
    )


class PredictResponse(BaseModel):
    """
    Response Model của API endpoint POST /predict.

    Trả về toàn bộ kết quả xử lý ảnh bao gồm:
    - Số khuôn mặt tìm được
    - Danh sách kết quả cảm xúc cho từng khuôn mặt
    - Thông báo trạng thái

    Ví dụ JSON khi thành công:
    {
        "success": true,
        "message": "Phát hiện 2 khuôn mặt.",
        "total_faces": 2,
        "results": [
            {
                "face_index": 1,
                "bbox": {"x1": 100, "y1": 50, "x2": 250, "y2": 200},
                "emotion": "Happy",
                "emotion_emoji": "😊",
                "confidence": 0.94,
                "all_scores": {"Happy": 0.94, "Sad": 0.02, ...}
            },
            ...
        ]
    }
    """

    # Trạng thái xử lý: True = thành công, False = có lỗi
    success: bool = Field(..., description="True nếu xử lý thành công")

    # Thông báo mô tả ngắn gọn kết quả
    message: str = Field(..., description="Thông báo kết quả hoặc lỗi")

    # Tổng số khuôn mặt phát hiện được (0 nếu không tìm thấy)
    total_faces: int = Field(default=0, description="Tổng số khuôn mặt tìm thấy")

    # Danh sách kết quả — None nếu không có mặt hoặc có lỗi
    results: Optional[List[FaceEmotionResult]] = Field(
        default=None,
        description="Danh sách kết quả từng khuôn mặt"
    )
