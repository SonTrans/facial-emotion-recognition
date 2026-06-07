// ============================================================
// script.js — Logic xử lý frontend
// Vị trí: frontend/js/script.js
//
// Chức năng:
//   1. Xử lý sự kiện chọn/kéo thả file ảnh
//   2. Hiển thị preview ảnh lên màn hình
//   3. Gọi API POST /api/predict (FastAPI backend)
//   4. Nhận JSON, vẽ bounding box và nhãn cảm xúc đè lên ảnh
//   5. Hiển thị bảng tóm tắt kết quả
// ============================================================

// ============================================================
// PHẦN 1: Cấu hình
// ============================================================

/**
 * URL của API backend FastAPI.
 * Đổi thành đúng host:port nếu backend chạy ở máy khác.
 */
const API_URL = "http://localhost:8000/api/predict";

// ============================================================
// PHẦN 2: Lấy tham chiếu tới các phần tử DOM
// ============================================================

/** Input file ẩn */
const fileInput       = document.getElementById("file-input");

/** Label / khu vực kéo thả */
const dropzone        = document.getElementById("dropzone");

/** Hiển thị tên file đã chọn */
const fileInfoBox     = document.getElementById("file-info");
const fileNameSpan    = document.getElementById("file-name");

/** Nút phân tích */
const btnAnalyze      = document.getElementById("btn-analyze");
const btnText         = btnAnalyze.querySelector(".btn-text");
const btnSpinner      = btnAnalyze.querySelector(".btn-spinner");

/** Thanh trạng thái */
const statusBar       = document.getElementById("status-bar");
const statusContent   = document.getElementById("status-content");

/** Khu vực hiển thị ảnh */
const imageWrapper    = document.getElementById("image-wrapper");
const imagePlaceholder= document.getElementById("image-placeholder");
const previewImg      = document.getElementById("preview-img");
const previewNote     = document.getElementById("preview-note");

/** Khu vực tóm tắt kết quả */
const emotionSummary  = document.getElementById("emotion-summary");
const summaryGrid     = document.getElementById("summary-grid");

// ============================================================
// PHẦN 3: Biến trạng thái
// ============================================================

/** File ảnh hiện tại người dùng đã chọn */
let currentFile = null;

// ============================================================
// PHẦN 4: Xử lý sự kiện chọn file
// ============================================================

/**
 * Khi người dùng chọn file qua input file.
 * Gọi handleFileSelected() với file đầu tiên trong danh sách.
 */
fileInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) {
    handleFileSelected(file);
  }
});

/**
 * Khi người dùng nhấn Enter/Space trên dropzone (keyboard a11y).
 */
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

// ---- Kéo thả (Drag & Drop) ----

/** Ngăn trình duyệt mở file khi thả */
["dragenter", "dragover", "dragleave", "drop"].forEach((evName) => {
  dropzone.addEventListener(evName, (e) => {
    e.preventDefault();
    e.stopPropagation();
  });
});

/** Thêm class highlight khi kéo vào vùng dropzone */
["dragenter", "dragover"].forEach((evName) => {
  dropzone.addEventListener(evName, () => {
    dropzone.classList.add("drag-over");
  });
});

/** Xóa class highlight khi kéo ra */
["dragleave", "drop"].forEach((evName) => {
  dropzone.addEventListener(evName, () => {
    dropzone.classList.remove("drag-over");
  });
});

/** Xử lý khi thả file vào dropzone */
dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (file && file.type.startsWith("image/")) {
    handleFileSelected(file);
  } else if (file) {
    showStatus("warning", "⚠️ Chỉ hỗ trợ file ảnh (JPG, PNG, WEBP). Vui lòng chọn lại.");
  }
});

// ============================================================
// PHẦN 5: Hàm xử lý file được chọn
// ============================================================

/**
 * Xử lý khi người dùng chọn hoặc thả một file ảnh hợp lệ.
 * - Lưu file vào biến currentFile
 * - Hiển thị tên file
 * - Render preview ảnh
 * - Xóa kết quả cũ
 * - Kích hoạt nút phân tích
 *
 * @param {File} file - File ảnh được chọn
 */
function handleFileSelected(file) {
  currentFile = file;

  // Hiển thị tên file đã chọn
  fileNameSpan.textContent = file.name;
  fileInfoBox.removeAttribute("hidden");

  // Render ảnh preview ngay lập tức (không cần chờ API)
  renderImagePreview(file);

  // Xóa kết quả và bounding box cũ từ lần phân tích trước
  clearPreviousResults();

  // Ẩn status bar cũ
  statusBar.setAttribute("hidden", "");

  // Kích hoạt nút phân tích
  btnAnalyze.disabled = false;
}

/**
 * Đọc file ảnh bằng FileReader và hiển thị preview.
 * Ảnh được đưa vào thẻ <img> bên trong .image-wrapper.
 *
 * @param {File} file - File ảnh cần preview
 */
function renderImagePreview(file) {
  const reader = new FileReader();

  reader.onload = (event) => {
    // Ẩn placeholder, hiện ảnh
    imagePlaceholder.setAttribute("hidden", "");
    previewImg.src = event.target.result;
    previewImg.removeAttribute("hidden");
  };

  // Đọc file dưới dạng Data URL (base64)
  reader.readAsDataURL(file);
}

// ============================================================
// PHẦN 6: Xử lý sự kiện nút Phân tích
// ============================================================

btnAnalyze.addEventListener("click", async () => {
  if (!currentFile) return;

  try {
    // Vào trạng thái loading
    setLoadingState(true);
    showStatus("loading", "⏳ Đang gửi ảnh và phân tích cảm xúc, vui lòng chờ...");

    // Xóa bounding box cũ trước khi hiển thị kết quả mới
    clearPreviousResults();

    // Gọi API Backend
    const responseData = await callPredictAPI(currentFile);

    // Xử lý kết quả trả về
    handleAPIResponse(responseData);

  } catch (error) {
    // Bắt lỗi kết nối hoặc lỗi không xác định
    console.error("[script.js] Lỗi khi gọi API:", error);
    showStatus(
      "error",
      `❌ Không thể kết nối tới server. 
      Hãy đảm bảo backend đang chạy tại: ${API_URL.replace("/api/predict","")}
      <br/><small>Chi tiết: ${error.message}</small>`
    );
  } finally {
    // Dù thành công hay lỗi, đều tắt trạng thái loading
    setLoadingState(false);
  }
});

// ============================================================
// PHẦN 7: Gọi API backend
// ============================================================

/**
 * Gửi ảnh tới API backend và nhận kết quả JSON.
 *
 * Dùng FormData để gửi file dạng multipart/form-data,
 * khớp với tham số `file: UploadFile` của FastAPI endpoint.
 *
 * @param {File} imageFile - File ảnh cần phân tích
 * @returns {Promise<Object>} - Dữ liệu JSON từ API (PredictResponse schema)
 * @throws {Error} - Nếu request thất bại hoặc server trả về lỗi HTTP
 */
async function callPredictAPI(imageFile) {
  // Tạo FormData và gắn file ảnh vào trường "file"
  // Tên trường "file" phải khớp với tham số của FastAPI endpoint
  const formData = new FormData();
  formData.append("file", imageFile);

  // Gửi request POST tới backend
  const response = await fetch(API_URL, {
    method: "POST",
    body: formData,
    // Không set Content-Type thủ công — browser tự thêm boundary cho multipart
  });

  // Kiểm tra HTTP status
  if (!response.ok) {
    // Server trả lỗi HTTP (4xx, 5xx)
    let errorMsg = `Lỗi HTTP ${response.status}: ${response.statusText}`;
    try {
      const errBody = await response.json();
      errorMsg = errBody.detail || errBody.message || errorMsg;
    } catch (_) {
      // Không parse được JSON, dùng message mặc định
    }
    throw new Error(errorMsg);
  }

  // Parse và trả về JSON
  return await response.json();
}

// ============================================================
// PHẦN 8: Xử lý response từ API
// ============================================================

/**
 * Xử lý dữ liệu JSON trả về từ API và cập nhật giao diện.
 *
 * @param {Object} data - Đối tượng JSON theo schema PredictResponse:
 *   {
 *     success: boolean,
 *     message: string,
 *     total_faces: number,
 *     results: Array<FaceEmotionResult> | null
 *   }
 */
function handleAPIResponse(data) {
  // Trường hợp API báo lỗi logic (success = false)
  if (!data.success) {
    showStatus("error", `❌ ${data.message}`);
    return;
  }

  // Không tìm thấy khuôn mặt nào
  if (!data.results || data.results.length === 0) {
    showStatus("warning", `⚠️ ${data.message}`);
    return;
  }

  // ---- Thành công: có ít nhất 1 khuôn mặt ----

  // Hiển thị thông báo thành công
  showStatus(
    "success",
    `✅ ${data.message} (${data.total_faces} khuôn mặt)`
  );

  // Vẽ bounding box lên ảnh
  drawBoundingBoxes(data.results);

  // Hiển thị bảng tóm tắt
  renderEmotionSummary(data.results);

  // Hiện ghi chú bên dưới ảnh
  previewNote.removeAttribute("hidden");
}

// ============================================================
// PHẦN 9: Vẽ Bounding Box lên ảnh
// ============================================================

/**
 * Vẽ các bounding box và nhãn cảm xúc đè lên ảnh preview.
 *
 * NGUYÊN LÝ TÍNH TỌA ĐỘ:
 * -------------------------
 * API trả về tọa độ pixel trong không gian ảnh GỐC (original image).
 * Nhưng ảnh được render trên trình duyệt có thể bị co/giãn theo CSS.
 * Vì vậy cần tính tỉ lệ scale để chuyển từ tọa độ gốc sang tọa độ hiển thị.
 *
 *   scaleX = displayWidth  / naturalWidth   (chiều ngang)
 *   scaleY = displayHeight / naturalHeight  (chiều dọc)
 *
 *   displayX1 = x1 * scaleX
 *   displayY1 = y1 * scaleY
 *   displayW  = (x2 - x1) * scaleX
 *   displayH  = (y2 - y1) * scaleY
 *
 * @param {Array} results - Mảng FaceEmotionResult từ API
 */
function drawBoundingBoxes(results) {
  // Lấy kích thước ảnh đang hiển thị trên trình duyệt
  const displayWidth  = previewImg.offsetWidth;
  const displayHeight = previewImg.offsetHeight;

  // Lấy kích thước ảnh gốc (natural size)
  const naturalWidth  = previewImg.naturalWidth;
  const naturalHeight = previewImg.naturalHeight;

  // Tính tỉ lệ scale giữa kích thước gốc và kích thước hiển thị
  const scaleX = displayWidth  / naturalWidth;
  const scaleY = displayHeight / naturalHeight;

  // Tạo và chèn bounding box cho từng khuôn mặt
  results.forEach((face, index) => {
    const { x1, y1, x2, y2 } = face.bbox;

    // Chuyển đổi tọa độ gốc -> tọa độ hiển thị
    const dispX = x1 * scaleX;
    const dispY = y1 * scaleY;
    const dispW = (x2 - x1) * scaleX;
    const dispH = (y2 - y1) * scaleY;

    // Tạo div bounding box
    const bboxDiv = document.createElement("div");
    bboxDiv.className = "bbox glow";
    bboxDiv.dataset.emotion = face.emotion; // Dùng CSS attribute selector để tô màu

    // Đặt vị trí và kích thước bằng inline style
    bboxDiv.style.left   = `${dispX}px`;
    bboxDiv.style.top    = `${dispY}px`;
    bboxDiv.style.width  = `${dispW}px`;
    bboxDiv.style.height = `${dispH}px`;

    // Delay animation để từng bbox xuất hiện lần lượt (staggered)
    bboxDiv.style.animationDelay = `${index * 0.12}s`;

    // Tạo nhãn cảm xúc đặt bên trên bbox
    const labelDiv = document.createElement("div");
    labelDiv.className = "bbox-label";

    // Nội dung nhãn: "😊 Happy · 94.3%"
    const confPct = (face.confidence * 100).toFixed(1);
    labelDiv.textContent = `${face.emotion_emoji} ${face.emotion} · ${confPct}%`;

    // Nếu bbox ở đầu ảnh (y1 quá nhỏ), dịch nhãn xuống dưới
    if (dispY < 36) {
      labelDiv.classList.add("label-below");
    }

    // Ghép nhãn vào bbox rồi chèn bbox vào image-wrapper
    bboxDiv.appendChild(labelDiv);
    imageWrapper.appendChild(bboxDiv);
  });
}

// ============================================================
// PHẦN 10: Hiển thị bảng tóm tắt cảm xúc
// ============================================================

/**
 * Render danh sách emotion card tóm tắt kết quả.
 * Mỗi card hiển thị: emoji, tên cảm xúc, thanh confidence.
 *
 * @param {Array} results - Mảng FaceEmotionResult từ API
 */
function renderEmotionSummary(results) {
  // Xóa nội dung cũ
  summaryGrid.innerHTML = "";

  results.forEach((face) => {
    const confPct = (face.confidence * 100).toFixed(1);

    // Tạo card
    const card = document.createElement("div");
    card.className = "emotion-card";
    card.innerHTML = `
      <div class="emotion-card-emoji" role="img" aria-label="${face.emotion}">
        ${face.emotion_emoji}
      </div>
      <div class="emotion-card-info">
        <div class="emotion-card-label">
          ${face.emotion}
          <span class="emotion-card-face">Khuôn mặt #${face.face_index}</span>
        </div>
        <div class="confidence-bar-wrapper" title="Độ tin cậy: ${confPct}%">
          <div class="confidence-bar-fill" style="width: ${confPct}%;"></div>
        </div>
      </div>
      <div class="confidence-pct">${confPct}%</div>
    `;

    summaryGrid.appendChild(card);
  });

  // Hiện khu vực tóm tắt
  emotionSummary.removeAttribute("hidden");
}

// ============================================================
// PHẦN 11: Các hàm hỗ trợ (Utility functions)
// ============================================================

/**
 * Bật / tắt trạng thái loading của nút Phân tích.
 *
 * @param {boolean} isLoading - true = đang loading, false = xong
 */
function setLoadingState(isLoading) {
  btnAnalyze.disabled = isLoading;

  if (isLoading) {
    // Ẩn text nút, hiện spinner
    btnText.setAttribute("hidden", "");
    btnSpinner.removeAttribute("hidden");
  } else {
    // Ẩn spinner, hiện text nút
    btnSpinner.setAttribute("hidden", "");
    btnText.removeAttribute("hidden");
  }
}

/**
 * Hiển thị thông báo trạng thái trong status bar.
 *
 * @param {"loading"|"success"|"warning"|"error"} type - Kiểu thông báo
 * @param {string} htmlMessage - Nội dung HTML cần hiển thị
 */
function showStatus(type, htmlMessage) {
  // Xóa tất cả class cũ (loading, success, warning, error)
  statusBar.className = "status-bar";

  // Thêm class tương ứng loại thông báo
  statusBar.classList.add(type);

  // Cập nhật nội dung
  statusContent.innerHTML = htmlMessage;

  // Hiện status bar
  statusBar.removeAttribute("hidden");
}

/**
 * Xóa tất cả bounding box cũ và ẩn bảng tóm tắt.
 * Gọi trước mỗi lần phân tích mới.
 */
function clearPreviousResults() {
  // Xóa tất cả thẻ div.bbox trong image-wrapper
  const oldBboxes = imageWrapper.querySelectorAll(".bbox");
  oldBboxes.forEach((el) => el.remove());

  // Ẩn và xóa bảng tóm tắt
  emotionSummary.setAttribute("hidden", "");
  summaryGrid.innerHTML = "";

  // Ẩn ghi chú
  previewNote.setAttribute("hidden", "");
}

// ============================================================
// PHẦN 12: Xử lý thay đổi kích thước cửa sổ
// ============================================================

/**
 * Khi người dùng thay đổi kích thước cửa sổ, bounding box cần
 * được tính lại vị trí vì ảnh bị scale lại theo responsive CSS.
 *
 * Giải pháp: Nếu đang có kết quả, yêu cầu người dùng phân tích lại.
 * (Giải pháp đơn giản — có thể nâng cấp thành recalculate tự động)
 */
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    const existingBboxes = imageWrapper.querySelectorAll(".bbox");
    if (existingBboxes.length > 0) {
      // Hiển thị thông báo nhắc phân tích lại
      showStatus(
        "warning",
        "⚠️ Kích thước màn hình thay đổi. Nhấn <b>Phân tích</b> lại để cập nhật bounding box."
      );
    }
  }, 400);
});

// ============================================================
// PHẦN 13: Khởi tạo ban đầu
// ============================================================

// Kiểm tra backend có đang chạy không khi trang load xong
// (gọi endpoint /api/health của FastAPI)
(async function checkBackendHealth() {
  try {
    const healthUrl = API_URL.replace("/api/predict", "/api/health");
    const response  = await fetch(healthUrl, { method: "GET" });

    if (response.ok) {
      const data = await response.json();
      // Chỉ log ra console, không hiển thị trên giao diện để tránh rối
      console.info(
        "[script.js] Backend đang hoạt động:",
        `FaceDetector=${data.face_detector_loaded}`,
        `EmotionPredictor=${data.emotion_predictor_loaded}`
      );

      if (!data.face_detector_loaded || !data.emotion_predictor_loaded) {
        showStatus(
          "warning",
          "⚠️ Backend đang chạy nhưng một số model chưa load xong. "
          + "Hãy kiểm tra file weights (.pt) và log của server."
        );
      }
    }
  } catch (_) {
    // Backend chưa chạy hoặc không kết nối được — không hiện lỗi ngay,
    // chờ người dùng nhấn Phân tích mới báo lỗi cụ thể
    console.warn("[script.js] Không thể kết nối backend health check.");
  }
})();
