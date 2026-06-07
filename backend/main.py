# ==============================================================================
# main.py - Điểm khởi động chính của Backend FastAPI
# Vị trí: backend/main.py
#
# Chức năng:
#   - Khởi tạo ứng dụng FastAPI với metadata (title, version, docs URL)
#   - Thêm CORS Middleware để frontend có thể gọi API
#   - Include emotion_router vào app
#
# Cách chạy:
#   cd backend
#   python server.py        # Chạy qua uvicorn script
#   # hoặc
#   uvicorn main:app --reload --host 0.0.0.0 --port 8000
# ==============================================================================

import logging

from fastapi import FastAPI

# Import hàm cấu hình CORS từ middleware
from app.middleware.cors import add_cors_middleware

# Import router xử lý emotion
from app.routers.emotion_router import router as emotion_router

# ---------------------------------------------------------------------------- #
#  Cấu hình logging cơ bản                                                    #
#  Format: [thời gian] [cấp độ] [tên module] - nội dung log                  #
# ---------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------- #
#  Khởi tạo ứng dụng FastAPI                                                  #
# ---------------------------------------------------------------------------- #
app = FastAPI(
    title="Facial Emotion Recognition API",
    description=(
        "API nhận diện cảm xúc khuôn mặt từ ảnh tĩnh.\n\n"
        "Sử dụng YOLOv8 để phát hiện khuôn mặt và "
        "custom PyTorch model để phân loại 7 cảm xúc:\n"
        "Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise."
    ),
    version="1.0.0",
    # Swagger UI chạy tại /docs
    docs_url="/docs",
    # ReDoc UI chạy tại /redoc
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------- #
#  Thêm CORS Middleware                                                        #
#  Phải thêm TRƯỚC khi include router để middleware áp dụng cho mọi endpoint  #
# ---------------------------------------------------------------------------- #
add_cors_middleware(app)
logger.info("[main] Đã thêm CORS Middleware.")

# ---------------------------------------------------------------------------- #
#  Include emotion router vào app                                              #
#  Tất cả endpoint trong router sẽ có tiền tố /api (khai báo trong router)    #
#  Ví dụ: POST /api/predict, GET /api/health                                  #
# ---------------------------------------------------------------------------- #
app.include_router(emotion_router)
logger.info("[main] Đã include emotion_router.")


# ---------------------------------------------------------------------------- #
#  Endpoint root — kiểm tra API đang chạy                                     #
# ---------------------------------------------------------------------------- #
@app.get("/", tags=["Root"])
def read_root():
    """
    Endpoint gốc để kiểm tra server đang hoạt động.
    Truy cập http://localhost:8000/ để xem thông tin API.
    """
    return {
        "message": "Facial Emotion Recognition API đang chạy!",
        "version": "1.0.0",
        "docs": "http://localhost:8000/docs",
        "endpoints": {
            "predict": "POST /api/predict",
            "health":  "GET  /api/health",
        },
    }
