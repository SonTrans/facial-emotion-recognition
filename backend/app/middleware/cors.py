# ==============================================================================
# cors.py - Cấu hình CORS Middleware cho FastAPI
# Vị trí: backend/app/middleware/cors.py
#
# Chức năng:
#   - Cho phép Frontend (chạy trên Live Server port 5500, hoặc mở file tĩnh
#     qua file://) gọi API Backend mà không bị trình duyệt chặn (CORS error).
#
# Giải thích CORS:
#   - CORS (Cross-Origin Resource Sharing) là cơ chế bảo mật của trình duyệt.
#   - Khi Frontend (port 5500) gọi Backend (port 8000), origin khác nhau
#     => trình duyệt chặn request nếu Backend không cho phép.
#   - Middleware này cấu hình header cho phép các origin được liệt kê.
# ==============================================================================

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


def add_cors_middleware(app: FastAPI) -> None:
    """
    Thêm CORS Middleware vào ứng dụng FastAPI.

    Danh sách origin được phép:
        - http://localhost:5500  : VS Code Live Server (port mặc định)
        - http://127.0.0.1:5500 : Live Server dùng 127.0.0.1 thay vì localhost
        - http://localhost:3000  : Nếu frontend dùng React/Vite dev server
        - http://127.0.0.1:3000 : Tương tự trên
        - null                  : Cho phép mở file HTML tĩnh trực tiếp (file://)
                                  Trình duyệt gửi Origin: null khi mở file://

    Args:
        app: Đối tượng FastAPI cần thêm middleware vào.
    """

    # Danh sách các origin được phép gọi API
    # Thêm bất kỳ origin nào cần thiết vào đây
    allowed_origins = [
        "http://localhost:5500",    # VS Code Live Server
        "http://127.0.0.1:5500",   # Live Server qua IP
        "http://localhost:3000",    # python -m http.server 3000
        "http://127.0.0.1:3000",   # Tương tự trên
        "http://0.0.0.0:3000",     # Khi trình duyệt truy cập qua 0.0.0.0:3000
        "http://localhost:8080",    # Một số dev server khác
        "http://127.0.0.1:8080",
        "null",                     # Cho phép file:// (Origin: null)
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],            # Cho phép tất cả các origin trong môi trường dev
        allow_credentials=True,         # Cho phép gửi cookie/auth headers nếu cần
        allow_methods=["*"],            # Cho phép tất cả HTTP method (GET, POST, OPTIONS...)
        allow_headers=["*"],            # Cho phép tất cả request headers
    )
