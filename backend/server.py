# ==============================================================================
# server.py - Script khởi động uvicorn server
# Vị trí: backend/server.py
#
# Chức năng:
#   - Khởi chạy FastAPI app (định nghĩa trong main.py) bằng uvicorn
#   - Có thể gọi trực tiếp: python server.py
#
# Thông số:
#   host  = "0.0.0.0"  -> Lắng nghe từ mọi network interface
#                          (truy cập từ cùng mạng LAN qua IP máy)
#   port  = 8000        -> Cổng mặc định
#   reload= True        -> Tự động reload khi code thay đổi (chỉ dùng khi dev)
#
# Cách chạy:
#   cd backend
#   python server.py
#
# Sau khi chạy, truy cập:
#   API:     http://localhost:8000
#   Swagger: http://localhost:8000/docs
#   ReDoc:   http://localhost:8000/redoc
# ==============================================================================

import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("  Facial Emotion Recognition API - Backend Server")
    print("=" * 60)
    print("  Đang khởi động server tại: http://0.0.0.0:8000")
    print("  Swagger UI:                http://localhost:8000/docs")
    print("  API predict endpoint:      POST http://localhost:8000/api/predict")
    print("  Nhấn Ctrl+C để dừng server")
    print("=" * 60)

    uvicorn.run(
        # "main:app" nghĩa là: file main.py, object tên là app
        "main:app",

        # Lắng nghe từ tất cả interface (0.0.0.0 cho phép truy cập từ LAN)
        # Nếu chỉ muốn localhost, đổi thành "127.0.0.1"
        host="0.0.0.0",

        # Cổng chạy API
        port=8000,

        # Tự động reload khi code thay đổi — CHỈ dùng trong môi trường development
        # Đặt reload=False khi deploy production để tránh tốn tài nguyên
        reload=True,

        # Cấp độ log của uvicorn
        # "info"    : Hiển thị request/response
        # "warning" : Chỉ hiện cảnh báo
        # "debug"   : Chi tiết nhất (dùng khi debug)
        log_level="info",
    )
