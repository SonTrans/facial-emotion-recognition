# ==============================================================================
# face_schema.py - Pydantic schema cho dữ liệu khuôn mặt
# Vị trí: backend/app/schemas/face_schema.py
#
# Chức năng:
#   - Định nghĩa cấu trúc dữ liệu bounding box của khuôn mặt
#   - Dùng làm Response Model và kiểu dữ liệu trung gian trong router
# ==============================================================================

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """
    Tọa độ bounding box của một khuôn mặt được phát hiện.

    Dùng định dạng (x1, y1, x2, y2) — góc trên-trái và góc dưới-phải,
    khớp với output của FaceDetector (yolo_detector.py).
    """

    x1: int = Field(..., description="Tọa độ X góc trên-trái (pixel)")
    y1: int = Field(..., description="Tọa độ Y góc trên-trái (pixel)")
    x2: int = Field(..., description="Tọa độ X góc dưới-phải (pixel)")
    y2: int = Field(..., description="Tọa độ Y góc dưới-phải (pixel)")

    # Thuộc tính tính toán giúp frontend dễ vẽ bounding box trên canvas
    @property
    def width(self) -> int:
        """Chiều rộng của bounding box (pixel)."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Chiều cao của bounding box (pixel)."""
        return self.y2 - self.y1

    model_config = {
        # Cho phép serialize property (dùng trong Python, không xuất ra JSON tự động)
        "from_attributes": True,
    }
