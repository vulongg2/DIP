# MTMCT-Vision

**Hệ thống theo dõi liên camera và tái định danh đối tượng trong môi trường trong nhà nhiều khu vực (Indoor Multi-Target Multi-Camera Tracking).**

MTMCT-Vision kết hợp mạng phát hiện đối tượng **YOLOv8n**, bộ theo dõi cục bộ **BoT-SORT** độc lập cho từng camera, bộ trích xuất đặc trưng lai **Hybrid ReID (1.264 chiều)** gồm `CustomReIDNet` (MobileNetV3-Small + BNNeck + Metric Learning), `yolo26n-reid.onnx` và đặc trưng xử lý ảnh số **DIP (CIE LAB CLAHE + 3-Strip Root-HSV)**, cùng đồ thị không gian - thời gian **NetworkX Topology**, gán tối ưu 1–1 **Hungarian (`match_batch`)** và cơ chế **Occlusion-Aware EMA Freeze (`_is_box_occluded`)**.

---

## Tính năng chính

- **Nguồn dữ liệu linh hoạt:** Hỗ trợ Webcam USB, tệp video ngoại tuyến, luồng **RTSP / HTTP IP Camera** bất đồng bộ với cơ chế **UDP → TCP failover (3 giây)** (`ThreadedCameraStream`) và chế độ **Virtual Multi-Camera Split** (chia 1 webcam thành 3 vùng).
- **Phát hiện & Bám vết cục bộ độc lập:** Mỗi camera chạy một thực thể `YOLOv8n` + `BoT-SORT` riêng biệt (`half=False`, tắt Optical Flow GMC cho camera cố định), kết hợp Edge Sliver Guard và `track_hits >= 3`.
- **Hybrid ReID (1.264D) chống ID Switching ngoài tập Train:** Kết hợp có trọng số `0.45 * CustomReIDNet (512D)` + `0.45 * ONNX ReID (512D)` + `0.35 * DIP Spatial 3-Strip Root-HSV (240D)` chuẩn hóa L2 tại ngưỡng mặc định `0.45`.
- **Giải quyết Tied Person & Bảo vệ Gallery:** Ghép cặp tối ưu toàn cục 1–1 trong cùng khung hình bằng thuật toán **Hungarian (`match_batch`)**, loại trừ không gian (`Spatial Mutual Exclusion`), ràng buộc đường đi **NetworkX Topology**, tự hiệu chỉnh ở frame 5 và 10, và đóng băng cập nhật EMA (`_is_box_occluded`) khi hai hộp chồng lấn (`IoU > 0.15` hoặc `overlap > 0.25`).
- **Hiển thị trực quan & Bản đồ 2D:** Giao diện theo dõi trực tiếp đa camera kèm bản đồ mặt bằng 2D Floor Plan và quỹ đạo di chuyển theo thời gian thực (`scripts/run_multi_cam.py`).

---

## Yêu cầu hệ thống & Cài đặt

- **Hệ điều hành:** Windows 10 / Windows 11 x64 (hoặc Linux).
- **Python:** Python `3.10` hoặc `3.11` (chọn `Add python.exe to PATH`).
- **GPU (khuyên dùng):** NVIDIA GPU hỗ trợ CUDA (đã kiểm thử trên NVIDIA T600 Laptop GPU); vẫn chạy được trên CPU.

### Cài đặt thư viện từ `requirements.txt`

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt toàn bộ thư viện phụ thuộc
pip install -r requirements.txt

# (Tùy chọn nếu cần PyTorch bản CUDA 12.1 thay cho CPU mặc định):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## Hướng dẫn chạy & Kiểm thử

Có thể chạy trực tiếp bằng các tệp `.bat` ở thư mục gốc (`Run Live Cam.bat`, `Run Multi Cam Demo.bat`, `Train Custom ReID.bat`) hoặc qua dòng lệnh:

### 1. Kiểm thử đơn vị (Unit Tests)
```powershell
python -m unittest discover tests -v
```
Kết quả hiện tại: **11/11 tests PASS** (`test_pipeline.py`: 5, `test_reid.py`: 3, `test_topology.py`: 3).

### 2. Chạy Đánh giá Định lượng (Benchmark)
```powershell
python scripts/evaluate_benchmark.py
```

### 3. Giám sát 1 Camera & Thu thập dữ liệu crop
```powershell
python scripts/run_live_cam.py --source 0
```
- Phím tắt: `c` (lưu crop vào `outputs/crops/`), `m` (lật gương), `r` (reset Gallery), `s` (chụp ảnh), `q` (thoát).

### 4. Giám sát Đa Camera & Bản đồ 2D
```powershell
# Chế độ giả lập 3 vùng từ 1 webcam:
python scripts/run_multi_cam.py --virtual-split

# Chế độ 3 camera thực tế (USB + 2 RTSP), mặc định backend 'hybrid' ở ngưỡng 0.45:
python scripts/run_multi_cam.py --sources 0 rtsp://192.168.0.101 rtsp://192.168.0.102 --reid_backend hybrid
```
- Phím tắt: `1` / `2` / `3` (xoay góc Cam 90°), `v` (bật/tắt ghi hình MP4 vào `outputs/recordings/`), `r` (reset Gallery), `q` (thoát).

### 5. Huấn luyện lại CustomReIDNet
```powershell
python scripts/train_reid.py
```
- Hỗ trợ đóng băng backbone blocks `0–7` khi `num_classes < 10`, tăng cường `RandomErasing(p=0.4)` và chia Train/Val `80/20`. Trọng số được lưu tại `custom_reid_net.pth`.

---

## Tổ chức Dữ liệu (`outputs/`)

- `outputs/crops/1`, `outputs/crops/2`: Ảnh crop người quen dùng trong tập huấn luyện ban đầu (`33` và `15` ảnh).
- `outputs/crops/3` – `outputs/crops/8`: Ảnh crop **6 người mới hoàn toàn chưa xuất hiện khi train** (**Unseen IDs 3–8**, lần lượt `34, 35, 35, 35, 35, 45` ảnh), tổng cộng **`267` ảnh thực tế từ `8` người**.
- `outputs/recordings/`: Video demo MP4 ghi lại quá trình theo dõi 3 camera thực tế qua các đợt thử nghiệm.
- `outputs/debug_*`: Các ảnh/mẫu kiểm tra từng tình huống ánh sáng tối, đổi trang phục, quay góc, quay lại phòng; `outputs/live_tracks.csv` lưu log hành trình.

---

## Kết quả thực nghiệm (đo trên NVIDIA T600 Laptop)

### 1. Hiệu năng phần cứng
| Mô-đun | Độ trễ trung bình | Thông lượng |
| :--- | :---: | :---: |
| **YOLOv8n (Nano - 1 luồng)** | `10.74 ms` | `93.1 FPS` |
| **YOLOv8s (Small - 1 luồng)** | `18.06 ms` | `55.4 FPS` |
| **ReID (`onnx` backend, 512D)** | `2.37 ms / crop` | `422.1 crop/s` |
| **ReID (`custom` backend, 512D)** | `5.01 ms / crop` | `199.6 crop/s` |
| **ReID (`hybrid` backend, 1.264D)** | `8.63 ms / crop` | `115.9 crop/s` |
| **NetworkX Topology Query** | `0.0076 ms / query` | `> 131.000 query/s` |

### 2. Phân tách Dữ liệu Đã Train (`ID 1, 2`) vs Ngoài Dataset (`Unseen IDs 3–8`, 267 ảnh)
| Backend | Ngưỡng | Same-ID (TB) | Unseen-Diff (TB) | Margin | TAR | FMR (Unseen) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `custom` (2-ID cũ) | `0.25` | `0.691` | `0.331` | `0.360` | `98.6%` | `70.3%` |
| `custom` | `0.50` | `0.691` | `0.331` | `0.360` | `87.6%` | `18.2%` |
| `onnx` | `0.45` | `0.596` | `0.351` | `0.245` | `85.7%` | `9.9%` |
| **`hybrid` (Đề xuất)** | **`0.45`** | **`0.699`** | **`0.402`** | **`0.298`** | **`97.1%`** | **`30.5%`** |

### 3. Chuỗi MTMCT 3 Camera + Tied Person (Chồng lấn 45%)
| Phương án | IDF1 | ID Switches | Số ID (`GT = 3`) | EMA Freeze (`OccFrz`) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (No ReID / Local ID) | `31.0%` | `7` | `10` | `0` |
| Custom 2-ID + Greedy (`th=0.25`) | `79.3%` | `1` | `3` | `0` |
| ONNX + Topology + Hungarian (`th=0.45`) | `93.1%` | `1` | `3` | `12` |
| **Hybrid + Topology + Hung + OccEMA (`th=0.45`)** | **`100.0%`** | **`0`** | **`3`** | **`12`** |

---

## Cấu trúc dự án

```text
BTL_DIP_GitHub/
├── requirements.txt            # Thư viện Python cần thiết (torch, ultralytics, opencv, networkx, ...)
├── requirements-runtime.txt    # Danh sách thư viện runtime rút gọn cho script Windows
├── Run Live Cam.bat            # Chạy giám sát 1 camera
├── Run Multi Cam Demo.bat      # Chạy giám sát 3 camera + bản đồ 2D
├── Train Custom ReID.bat       # Huấn luyện lại CustomReIDNet
├── configs/                    # tracker.yaml (BoT-SORT) & topology_indoor.json
├── models/                     # Trọng số yolov8n.pt, yolov8s.pt, yolo26n-reid.onnx, custom_reid_net.pth
├── src/                        # Mã nguồn chính (detection, tracking, reid, topology, association, visualization)
├── scripts/                    # run_live_cam.py, run_multi_cam.py, evaluate_benchmark.py, train_reid.py
├── tests/                      # Unit tests (test_pipeline.py, test_reid.py, test_topology.py)
└── tools/                      # Script mô phỏng trực quan phục vụ trình bày
```

---

## Ghi công

Dự án phục vụ học tập và nghiên cứu học phần Xử Lý Ảnh Số (DIP — Mã đề tài `CVFP26BCPPRJC008`).
