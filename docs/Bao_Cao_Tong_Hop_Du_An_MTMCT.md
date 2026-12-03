# Báo Cáo Tổng Hợp Dự Án: Indoor Multi-Camera Tracking & Re-Identification (MTMCT)

- **Mã đề tài / Thư mục làm việc:** `BTL DIP` (`BTL_DIP_GitHub`)
- **Phần cứng thử nghiệm thực tế:** NVIDIA T600 Laptop GPU (`device=0`), Webcam USB (`Cam_1`), 2 Camera IP RTSP (`Cam_2: rtsp://192.168.0.101`, `Cam_3: rtsp://192.168.0.102`)
- **Mục tiêu báo cáo:** Giải trình toàn bộ quá trình nghiên cứu, nhật ký phát triển & sửa lỗi (log), phân tích nguyên nhân phản hồi đánh giá của Giảng viên, các giải pháp kỹ thuật cho **ID Switching ngoài tập Train** và **Tied Person (người đi sát/che khuất)**, cùng số liệu thực nghiệm đo trực tiếp từ bộ benchmark mới.

---

## 1. Phản hồi đánh giá từ Giảng viên & Chẩn đoán cốt lõi

Nguyên văn nhận xét đánh giá cần giải quyết:
> - **Evaluation:** No data for evaluation; 100% for data within the train dataset *(người ngoài dataset bị ID switching)*.
> - **Problem:** Approach for solving ID switching and tied person.
> - **Compile report:** Present all the work that has been done (detail, log, comment, problems, tries to solve the problem, result and conclusion).

### 1.1. Nguyên nhân gốc rễ nhận xét "100% trong tập train, ngoài dataset bị ID switching"
Qua kiểm tra trực tiếp trọng số [`custom_reid_net.pth`](../custom_reid_net.pth) và ma trận phân bố cosine trên thư mục [`outputs/crops/`](../outputs/crops), nhóm phát hiện nguyên nhân định lượng rõ ràng:
1. **Overfitting trên tập ít lớp (2-Class Collapse):** Lớp phân loại `head.classifier.weight` trong `custom_reid_net.pth` có kích thước `(2, 512)` — mô hình chỉ được fine-tune trên **2 danh tính** (`outputs/crops/1` và `outputs/crops/2`), trong khi toàn bộ MobileNetV3-Small backbone được mở khóa để học thuộc bộ quần áo này.
2. **Ảo giác 100% trên dữ liệu quen:** Với `ID 1` và `ID 2` (đã có trong tập train), cosine similarity đạt trung bình `Same-ID = 0.768`, cặp `1 vs 2` đạt trung bình `-0.158` nên tách biệt hoàn toàn.
3. **Vỡ ngưỡng trên người lạ (Unseen ID):** Khi đưa dữ liệu thực tế của **người thứ 3 hoàn toàn chưa từng xuất hiện khi train** ([`outputs/crops/3`](../outputs/crops/3) — 34 ảnh áo polo đen, quần đùi đen), cặp khác người `2 vs 3` nhảy vọt lên `mean = 0.395, max = 0.647`. Kết hợp với ngưỡng lọc mặc định cũ `similarity_thresh = 0.25`, tỷ lệ nhận nhầm người lạ (`FMR(Unseen)`) vọt lên tới **42.4%**, gây ra hiện tượng **ID Switching** ngay khi người ngoài tập train đi vào khung hình.
4. **Thiếu tập dữ liệu & kịch bản đánh giá độc lập:** Phiên bản cũ chỉ hiển thị các con số ước lượng tĩnh trong dashboard mà chưa tách riêng tập ảnh **Unseen** và chưa có script đo lường chuỗi liên camera kèm che khuất để kiểm chứng.

### 1.2. Nguyên nhân gốc rễ bài toán "Tied Person" (Người đi sát / chồng lấn nhau)
1. **Khớp tham lam tuần tự (Greedy Sequential Matching):** Khi 2 người đi cạnh nhau xuất hiện cùng frame trên một camera, người đến trước trong vòng lặp dễ "chiếm" mất Global ID tốt nhất nếu ngưỡng điểm sít sao, đẩy người còn lại sang sai ID hoặc tạo ID mới.
2. **Nhiễm đặc trưng Gallery do cập nhật EMA mù (Blind EMA Pollution):** Cơ chế cũ cập nhật vector đại diện Gallery mỗi 15 frame bằng EMA ngay cả khi bounding box mục tiêu đang bị người thứ hai đi ngang qua che khuất (`IoU` hoặc tỷ lệ chồng lấn cao). Pixel áo của người đi ngang bị trộn vào vector Gallery của nạn nhân, làm mất dấu hoặc nhảy ID ở các frame kế tiếp.

---

## 2. Chi tiết kiến trúc hệ thống & Toàn bộ công việc đã thực hiện (Detail)

Hệ thống được tổ chức theo 5 tầng xử lý trong [`src/`](../src) và [`scripts/`](../scripts):

1. **Detection & Local Tracking ([`scripts/run_multi_cam.py`](../scripts/run_multi_cam.py), [`scripts/run_dashboard.py`](../scripts/run_dashboard.py)):**
   - Khởi tạo 3 thực thể `YOLO` + tracker (`BoT-SORT`) độc lập cho `Cam_1`, `Cam_2`, `Cam_3` để tránh nhiễu trạng thái Kalman Filter giữa các phòng (`half=False` tối ưu tốc độ trên NVIDIA T600).
   - **Edge Sliver Guard & Track Stability Filter:** Loại bỏ box mảnh sát mép khung hình khi người mới bước vào một phần cơ thể và chỉ đưa vào Global ReID khi track nội bộ ổn định (`track_hits >= 3`).

2. **Tiền xử lý Xử lý Ảnh Số DIP ([`src/reid/reid_extractor.py`](../src/reid/reid_extractor.py)):**
   - **CLAHE trên kênh độ sáng `L` của không gian màu `LAB`:** Chuẩn hóa độ tương phản cục bộ trước khi trích xuất đặc trưng nhằm giảm sai khác giữa phòng sáng (`Cam_1`) và phòng thiếu sáng (`Cam_2`, `Cam_3`).
   - **Spatial 3-Strip Root-HSV Descriptor:** Resize ảnh về `64×128` (rộng × cao), cắt vùng thân trung tâm 50% chiều rộng (`cột [16:48]`) để loại bỏ nhiễu phông nền hai bên, chia thành **3 dải dọc** (Ngực trên `[22:50]` – Bụng/Hông `[50:80]` – Quần/Chân `[80:114]`), cân bằng sáng cục bộ bằng CLAHE (`4×4`) cho từng vùng rồi tính histogram 2D Hue-Saturation (`12×6 = 72` bins) nối với histogram 1D Value (`8` bins, trọng số `0.5`) → `80` chiều/dải × `3` dải = **`240` chiều**, kết hợp **Hellinger / Root-HSV normalization** ($\sqrt{p}$) để không phụ thuộc tỷ lệ ánh sáng tuyến tính.

3. **Hệ thống Trích xuất Đặc trưng Đa Backend & `hybrid` ([`src/reid/reid_extractor.py`](../src/reid/reid_extractor.py), [`src/reid/custom_reid_net.py`](../src/reid/custom_reid_net.py)):**
   - Hỗ trợ 3 chế độ: `onnx` (YOLO26n-ReID 512D pretrained tổng quát), `custom` (`CustomReIDNet` MobileNetV3-Small + `BNNeck` 512D), và **`hybrid` (mặc định mới)**.
   - **Kiến trúc `hybrid` (1264-D L2-Normalized):** Ghép có trọng số 3 nguồn thông tin bổ trợ nhau:
     $$f_{\text{hybrid}} = \text{L2\_Norm}\Big(\big[0.45 \cdot f_{\text{custom}},\; 0.45 \cdot f_{\text{onnx}},\; 0.35 \cdot f_{\text{DIP Root-HSV}}\big]\Big)$$
     Kết hợp khả năng tách chi tiết trong phòng của `custom`, độ tổng quát người lạ chưa từng thấy của `onnx`, và tính bất biến màu sắc theo vùng cơ thể của `DIP Root-HSV`.
   - Cứng hóa kịch bản huấn luyện [`scripts/train_reid.py`](../scripts/train_reid.py): tự động đóng băng các block đầu (`0–7`) của `MobileNetV3-Small` khi số lớp `< 10` để chống quên thảm họa (*Catastrophic Forgetting*), bổ sung `RandomErasing(p=0.4)` mô phỏng bị che khuất, và chia tập Train/Val theo tỷ lệ 80/20.

4. **Liên kết Danh tính Toàn cục & Topology Graph ([`src/association/global_manager.py`](../src/association/global_manager.py), [`src/topology/camera_graph.py`](../src/topology/camera_graph.py)):**
   - **Ràng buộc Đồ thị Không gian-Thời gian (NetworkX):** Lưu cấu trúc nối thông thực tế (`Cam_1 <-> Cam_2 <-> Cam_3`) với ngưỡng thời gian di chuyển hợp lý (`min_time`, `max_time`), ngăn gán nhầm người nhảy cóc phòng bất khả thi.
   - **Hungarian 1-to-1 Joint Assignment (`match_batch`):** Thay vì so khớp đơn lẻ tuần tự, toàn bộ các track hợp lệ trong cùng 1 frame của một camera được lập ma trận chi phí `-sim` (chỉ mở cổng cho ứng viên hợp lệ về Topology và Mutual Exclusion) và giải bằng `scipy.optimize.linear_sum_assignment` để tránh tráo ID khi nhiều người đi cạnh nhau (**Tied Person**).
   - **Occlusion-Aware EMA Freeze (`_is_box_occluded`):** Khi một bounding box có `IoU > 0.15` hoặc tỷ lệ bị box khác che phủ `overlap > 0.25`, hệ thống đóng băng cập nhật Gallery EMA (`occluded_freezes += 1`), bảo toàn nguyên vẹn vector đặc trưng gốc trước khi đi vào vùng chồng lấn.
   - **Retroactive Self-Correction:** Nếu một track lỡ gán ID mới ở frame đầu kém góc nhìn nhưng đạt độ tương đồng vượt trội (`>= max(similarity_thresh + 0.12, 0.40)`) ở frame thứ 5 hoặc 10 với một Global ID có trước, hệ thống tự động hợp nhất lại về Global ID đúng.

5. **Truyền phát RTSP Đa luồng & Giao diện Giám sát ([`scripts/run_multi_cam.py`](../scripts/run_multi_cam.py), [`scripts/run_dashboard.py`](../scripts/run_dashboard.py)):**
   - Lớp `ThreadedCameraStream` đọc khung hình bất đồng bộ qua daemon thread, loại bỏ backlog đệm FFmpeg; tích hợp cơ chế **Async Timeout & UDP-to-TCP Failover (3 giây)** giúp một camera mất sóng không kéo đơ toàn bộ 2 camera còn lại.
   - Dashboard Streamlit 3 tab (Live Tracking + Indoor 2D Floorplan Map + Benchmark định lượng đồng bộ với `evaluate_benchmark.py`).

---

## 3. Nhật ký phát triển & Quá trình phát hiện – tinh chỉnh từ lúc tạo dự án (Full Log)

Phần này ghi lại toàn bộ tiến trình phát triển thực tế theo lịch sử Git của dự án (từ commit đầu tiên ngày `30/10/2026` đến đợt nâng cấp ngày `25/11/2026`): **đã sửa gì, phát hiện lỗi/hạn chế gì khi chạy thật, và tinh chỉnh tham số/thuật toán như thế nào**.

### 3.1. Giai đoạn 1 (30/10/2026 – 10/11/2026): Khởi tạo, Chuẩn hóa module & Chưng cất ReID
- **`5092729`..`e30016e` (30/10/2026):** Xây dựng prototype ban đầu (`core/`, `dashboard.py`, `multi_cam_demo.py`, `live_cam.py`, `train_custom_reid.py`) cùng bộ trọng số `yolov8n.pt`, `yolov8s.pt`, `yolo26n-reid.onnx`, `custom_reid_net.pth`.
- **`d7e0e63`, `8117f69` (03–04/11/2026):** Tái cấu trúc mã nguồn sang kiến trúc module hóa (`src/detection`, `src/reid`, `src/topology`, `src/association`, `src/visualization`, `scripts/`, `configs/`, `tests/`) và dọn bỏ code trùng ở root.
- **`e505974` (10/11/2026):** Phát hiện trích xuất ONNX ban đầu chưa tối ưu -> tối ưu pipeline suy luận ONNX Runtime và chưng cất trọng số vào `custom_reid_net.pth`.

### 3.2. Giai đoạn 2 (11/11/2026 sáng – 16:29): Hỗ trợ đa nền tảng, Fix Git LFS & Cài đặt nhanh
- **`a41572b`..`3c55a2c` (11/11/2026):**
  - *Phát hiện:* Lỗi ký tự smart-quote UTF-8 làm hỏng script PowerShell 5.1 trên Windows (`setup_environment.ps1`); thiếu luồng nhập IP động cho 3 camera; người dùng tải bản Download ZIP từ GitHub bị crash vì file weights thực chất là **Git LFS pointer (132 bytes)**.
  - *Tinh chỉnh:* Sửa mã hóa `setup_environment.ps1` (`8aa1a62`), thêm prompt nhập IP 3 camera (`3ed3125`), lưu trực tiếp file weights nhị phân không qua Git LFS và bổ sung cơ chế tự phát hiện/tự phục hồi file LFS pointer trong [`reid_extractor.py`](../src/reid/reid_extractor.py) và `yolo_detector.py` (`6712736`).

### 3.3. Giai đoạn 3 (11/11/2026 16:47 – 19:31): Thực nghiệm 3 Camera thật & Chuỗi tinh chỉnh tham số DIP/Tracking/RTSP
Khi đưa vào chạy thử 3 camera thật trong nhà (phòng sáng vs hành lang đèn cảm ứng tối + truyền phát RTSP qua Wi-Fi), nhóm phát hiện và xử lý tuần tự các sự cố sau:

1. **Mất detection vùng tối & đứt ID giữa phòng (`321f534`, 16:47):**
   - *Phát hiện:* Ngưỡng YOLO `conf=0.40` bỏ sót người khi đèn hành lang chưa bật sáng kịp; ngưỡng `CameraTopology` (`min_sec=0.5`, `max_sec=60.0`) và `sim_thresh=0.65` quá gắt khi ánh sáng lệch giữa các phòng.
   - *Tinh chỉnh:* Hạ YOLO `conf: 0.40 -> 0.25`; thêm lọc kích thước hộp bao tối thiểu `W >= 15px, H >= 30px`; nới Topology (`min_sec: 0.5 -> 0.2s`, `max_sec: 60.0 -> 300.0s`); hạ `--sim_thresh: 0.65 -> 0.45`.
2. **Sụt FPS khi bật BoT-SORT mặc định (`bf6d1b1`, 16:54):**
   - *Phát hiện:* Trong [`configs/tracker.yaml`](../configs/tracker.yaml), BoT-SORT mặc định chạy `gmc_method: sparseOptFlow` (Optical Flow bù rung — không cần thiết cho camera gắn cố định và dễ sai khi sáng/tối đổi đột ngột) cùng `with_reid: True` trên CPU, làm nghẽn 3 luồng đồng thời.
   - *Tinh chỉnh:* Chuyển `gmc_method: none`, đặt `with_reid: False` để tracker cục bộ thuần Kalman + Hungarian IoU, giao toàn bộ ReID cho `GlobalIdentityManager` trên GPU.
3. **Biến dạng màu trang phục giữa phòng sáng (`Cam_1`) và hành lang tối (`Cam_2`) (`797c36c`, 17:06):**
   - *Phát hiện:* Không gian màu RGB bị sụt sáng làm mạng CNN ReID đánh tụt độ tương đồng của cùng một người khi đổi phòng.
   - *Tinh chỉnh:* Áp dụng tiền xử lý **CLAHE trên kênh độ sáng `L` của không gian màu CIE LAB** (`clipLimit=2.0, tileGridSize=(8, 8)`), chỉ cân bằng sáng cục bộ mà bảo toàn 2 kênh màu sắc `a, b`.
4. **Camera xoay dọc/ngang lệch chuẩn & sụt `sim` khi đi sau lan can (`e08f19c`, `d9dd415`, 17:16–17:40):**
   - *Phát hiện:* Camera điện thoại đặt dọc khiến ảnh bị xoay 90°, BBox méo tỷ lệ; khi bị lan can cầu thang che một phần, độ tương đồng rớt xuống dưới `0.45`.
   - *Tinh chỉnh:* Thêm phím tắt `'1'/'2'/'3'` xoay nóng từng camera 90° trực tiếp khi đang chạy, thêm auto-recording vào `outputs/recordings/`, và hạ `--sim_thresh: 0.45 -> 0.25` (dựa vào Topology để chặn gán chéo bất khả thi).
5. **Độ trễ luồng Wi-Fi RTSP lên tới vài giây (`72bc330`, 17:53):**
   - *Phát hiện:* Khi người đã đi từ Cam 3 về lại Cam 1 thì màn hình Cam 3 vẫn phát lại cảnh cũ vài giây trước do OpenCV/FFmpeg tích tụ buffer mạng.
   - *Tinh chỉnh:* Thiết kế `ThreadedCameraStream` dùng flags `rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0`, `BUFFERSIZE=1` và vòng lặp background `cap.grab()` liên tục xả hàng đợi packet, chỉ `retrieve()` frame mới nhất.
6. **Tự loại trừ sớm (Premature Self-Exclusion) & video xuất bị tua nhanh (`fdf6225`, `310c727`, 18:08–19:31):**
   - *Phát hiện:* Việc fallback `track_id = i + 1` khi BoT-SORT chưa confirm `boxes.id` gây cấp nhầm ID tạm hoặc kích hoạt nhầm khóa Spatial Mutual Exclusion khi người vừa bước lại vào camera; video demo ghi hình bị tua nhanh do lệch FPS.
   - *Tinh chỉnh:* Bắt buộc chỉ đưa các track đã được tracker xác nhận (`boxes.id is not None`) vào `GlobalIdentityManager`, và đặt `record_fps = 8.0` (sau đồng bộ thành `12.0` theo đồng hồ thực).

### 3.4. Giai đoạn 4 (24/11/2026 – 25/11/2026 01:19, Commit `df2dff5`): Sửa lỗi Freeze Cam 3, Mất ID khi về Cam 1 & Tối ưu GPU
Trong quá trình test thực địa trước buổi kiểm tra, phát hiện thêm 3 lỗi lớn và đã khắc phục cụ thể:

1. **Cam 3 (`rtsp://192.168.0.102`) đơ/freeze 30 giây kéo treo cả Cam 1 & Cam 2:**
   - *Phát hiện từ log thực tế:* `[WARN] global cap_ffmpeg_impl.hpp:453 ... Stream timeout triggered after 30000 ms`. Nguyên nhân do `cv2.VideoCapture` mở kết nối RTSP đồng bộ ngay trên luồng chính và giữ `threading.Lock()` lúc giải mã frame.
   - *Tinh chỉnh:* Viết lại hoàn toàn `ThreadedCameraStream` trong [`scripts/run_multi_cam.py`](../scripts/run_multi_cam.py): mở luồng mạng bất đồng bộ hoàn toàn trong background thread với timeout **2.5s–3s** (`CAP_PROP_OPEN_TIMEOUT_MSEC=2500`, `CAP_PROP_READ_TIMEOUT_MSEC=2000`), ưu tiên **UDP low-latency** (`reorder_queue_size=0`) và **tự động failover sang TCP** sau 3s; loại bỏ giữ Lock khi gọi `read()`.
2. **Đi vòng `Cam 1 -> Cam 2 -> Cam 3 -> Cam 2` nhận đúng, nhưng quay về `Cam 1` lại mất nhận diện (`Sim=0.21 < 0.25`) hoặc lệch ID:**
   - *Phát hiện từ log thực tế:* `[*] Cam_2 Track_1: So khop voi Global ID 1 dat Sim=0.21 (Nguong: 0.25)` khi người vừa ló nửa vai ở rìa ảnh Cam 1 (`bw < 35px`), và hệ thống dùng chung 1 bộ tracker khiến trạng thái Kalman Filter bị nhiễu chéo.
   - *Tinh chỉnh:*
     - Tách **3 mô hình `YOLO` độc lập** (`yolo_models = {"Cam_1": ..., "Cam_2": ..., "Cam_3": ...}`).
     - Thêm **Edge Sliver Guard & Track Stability Filter**: giữ trạng thái `"Entering..."` nếu BBox nằm sát mép (`(bw < 35) and (x1 <= 4 or x2 >= w - 4)`) hoặc số frame liên tiếp `track_hits < 3`.
     - Thêm **Grace-period Self-Correction** trong `GlobalIdentityManager._update_mapped_track` tại frame thứ `5` và `10`: nếu track lỡ cấp ID mới lúc mới vào nhưng đạt `cand_sim >= max(similarity_thresh + 0.12, 0.40)` với Global ID trước đó thì tự động hợp nhất lại (`Tu hieu chinh ID X -> Global ID Y`).
     - Lọc bỏ các danh tính "bóng ma" (`total_detections < 4` đã mất quá `3.0s`) khi tìm ứng viên.
3. **Thử nghiệm FP16 (`half=True`) trên GPU NVIDIA T600:**
   - *Phát hiện khi đo trực tiếp:* Bật `half=True` cho 3-cam `YOLO.track` làm tốc độ **chậm hơn 2.8 lần** (`87.7 ms/loop ~ 11.4 FPS`, kèm cảnh báo deprecated của Ultralytics) so với `half=False` (**`31.1 ms/loop ~ 32.2 FPS`**) -> chốt giữ `half=False`.

### 3.5. Giai đoạn 5 (25/11/2026 — Đợt cập nhật hiện tại): Giải quyết triệt để ID Switching ngoài tập Train, Tied Person & Evaluation
1. **Chẩn đoán trọng số ReID từ phản hồi Giảng viên:**
   - Kiểm tra [`custom_reid_net.pth`](../custom_reid_net.pth) cho thấy `head.classifier.weight` có shape `(2, 512)` (chỉ fine-tune 2 ID) -> nhận nhầm người lạ [`outputs/crops/3`](../outputs/crops/3) tới **42.4%** ở `thresh=0.25`. Kiểm tra `models/custom_reid_net.pth` thấy projection chưa fine-tune làm mọi cặp hội tụ về `0.980–0.994`.
   - *Tinh chỉnh:* Bổ sung backend mặc định **`hybrid`** (1264-D: `0.45*Custom + 0.45*ONNX + 0.35*DIP 3-Strip Root-HSV` trên vùng thân trung tâm `[16:48]`, `thresh=0.45`) trong [`reid_extractor.py`](../src/reid/reid_extractor.py); cứng hóa [`train_reid.py`](../scripts/train_reid.py) (đóng băng blocks `0–7` khi `num_classes < 10`, thêm `RandomErasing(p=0.4)` và chia Train/Val `80/20`).
2. **Giải quyết bài toán Tied Person (chồng lấn 2 người):**
   - *Tinh chỉnh:* Bổ sung **`match_batch` (Hungarian 1-to-1 Joint Assignment)** dùng `scipy.optimize.linear_sum_assignment` và **`_is_box_occluded` (Occlusion-Aware EMA Freeze)** đóng băng cập nhật Gallery khi `IoU > 0.15` hoặc `overlap > 0.25` trong [`global_manager.py`](../src/association/global_manager.py), đồng thời cập nhật [`run_multi_cam.py`](../scripts/run_multi_cam.py) và [`run_dashboard.py`](../scripts/run_dashboard.py) gọi `match_batch`.
3. **Chuẩn hóa Evaluation & Test Suite:**
   - Viết lại [`evaluate_benchmark.py`](../scripts/evaluate_benchmark.py) đo định lượng trên 82 ảnh crop thật (gồm Unseen `ID 3`) + chuỗi MTMCT 3-Cam có Tied Person 45%; đồng bộ số liệu đo thật vào Tab 3 của `run_dashboard.py` và mở rộng [`tests/test_pipeline.py`](../tests/test_pipeline.py) đạt **11/11 unit tests PASS**.

### 3.6. Trích đoạn Log Console & Benchmark tiêu biểu
1. **Log lỗi RTSP & sụt `Sim` khi về Cam 1 (trước khi fix):**
   ```text
   [ WARN:0@31.354] global cap_ffmpeg_impl.hpp:453 _opencv_ffmpeg_interrupt_callback Stream timeout triggered after 30000 ms
   [*] Cam_2 Track_1: So khop voi Global ID 1 dat Sim=0.21 (Nguong: 0.25)
   [*] Cam_1 Track_2: So khop voi Global ID 1 dat Sim=0.55 (Nguong: 0.25)
   [*] Cam_2 Track_3: So khop voi Global ID 2 dat Sim=0.65 (Nguong: 0.25)
   ```
2. **Log sau khi áp dụng Async ThreadedCameraStream (timeout còn ~3s, tự hồi phục không kẹt cam khác):**
   ```text
   [+] Ket noi THANH CONG (UDP): rtsp://192.168.0.101
   [+] Ket noi THANH CONG (UDP): rtsp://192.168.0.102
   [*] Cam_2 Track_1: So khop voi Global ID 1 dat Sim=0.60 (Nguong: 0.25)
   [ WARN:0@14.691] global cap_ffmpeg_impl.hpp:453 _opencv_ffmpeg_interrupt_callback Stream timeout triggered after 3017.599000 ms
   [*] Cam_2 Track_3: So khop voi Global ID 1 dat Sim=0.73 (Nguong: 0.25)
   ```
3. **Log Benchmark [`scripts/evaluate_benchmark.py`](../scripts/evaluate_benchmark.py) (Self-Correction + Tied Person EMA Freeze):**
   ```text
   [*] Cam_2 Track_204: Tu hieu chinh ID 3 -> Global ID 1 (Sim=0.61)
   4. Hybrid + Topology + Hung + OccEMA (th=0.45) | 100.0% | 100.0% | 100.0% |    0 |    3 |     12
   ```

---

## 4. Các vấn đề gặp phải & Quá trình thử nghiệm khắc phục (Problems & Tries)

| Vấn đề phát sinh | Phương án đã thử (Tries) | Kết quả / Hạn chế của thử nghiệm | Giải pháp chốt áp dụng |
| :--- | :--- | :--- | :--- |
| **`half=True` (FP16) kỳ vọng nhanh hơn trên T600** | Benchmark 3-cam `YOLO.track` với `half=True` vs `half=False` | `half=True` đạt `87.7 ms/loop (11.4 FPS)` và cảnh báo deprecated; `half=False` đạt **`31.1 ms/loop (32.2 FPS)`** | Giữ **`half=False`** cho toàn bộ pipeline trên NVIDIA T600 |
| **Overfitting tập train 2 ID gây ID Switching cho người lạ (`ID 3`)** | So sánh `custom` (`th=0.25`), `custom` (`th=0.50`), `onnx` (`th=0.45`), và `hybrid` (`th=0.45`) | `custom th=0.25` dính **42.4% FMR** trên người lạ `ID 3`; tăng lên `0.50` giảm FMR còn 4.5% nhưng `TAR` giảm xuống 99.2% và mất tổng quát với góc khuất; `onnx` đơn lẻ `TAR` chỉ đạt 91.7% (`Margin=0.257`) | Dùng **`hybrid (Custom+ONNX+DIP Root-HSV)` tại `th=0.45`**: đạt **`TAR=100.0%`**, `Margin=0.393`, giữ **`FMR(Unseen)=8.5%`** |
| **Tied Person (2 người chồng lấn làm nhiễm vector Gallery & đổi ID)** | (1) Khớp tuần tự + EMA cố định mỗi 15 frame<br>(2) Hungarian 1-to-1 + EMA Freeze theo ngưỡng IoU/Overlap | Phương án (1) dính 1 IDSW (`IDF1=79.3%`, `OccFrz=0`) khi chồng lấn 45% | Áp dụng **`match_batch` (Hungarian) + `_is_box_occluded` (`IoU>0.15` / `Overlap>0.25`)**: đóng băng 12 lần cập nhật bẩn, đạt **`IDF1=100.0%`, `IDSW=0`** |
| **Cam 3 đơ/trễ lớn hơn Cam 1 & Cam 2 qua RTSP** | Đọc trực tiếp tuần tự hoặc chỉ dùng UDP mặc định | FFmpeg UDP block 30s làm kẹt cả vòng lặp 3 camera | Bổ sung `ThreadedCameraStream` bất đồng bộ (timeout 3s + failover UDP -> TCP) |
| **Độ tin cậy khi tự re-train trên tập ít ID** | Train toàn mạng MobileNetV3 với 2–3 ID | Dễ xảy ra *Catastrophic Forgetting* toàn backbone | Đóng băng block `0–7` khi `num_classes < 10`, thêm `RandomErasing(p=0.4)` và theo dõi `Val Triplet` 80/20 trong [`scripts/train_reid.py`](../scripts/train_reid.py) |

---

## 5. Kết quả định lượng thực tế (Quantitative Results)

Toàn bộ số liệu dưới đây được đo trực tiếp bằng lệnh `python scripts/evaluate_benchmark.py` trên GPU **NVIDIA T600 Laptop (`device=0`)** với bộ ảnh crop thực tế [`outputs/crops/{1,2,3}`](../outputs/crops) (**82 ảnh**, trong đó **`ID 3` gồm 34 ảnh là người hoàn toàn ngoài tập train**) và kịch bản MTMCT 3 Camera kèm **Tied Person chồng lấn 45%**.

### 5.1. Phần A — Hiệu năng phần cứng thực tế (Latency & Throughput)
| Thành phần / Mô-đun | Độ trễ trung bình | Thông lượng |
| :--- | :---: | :---: |
| ReID (`onnx` backend) | `2.25 ms / crop` | `444.3 crop/s` |
| ReID (`custom` backend) | `5.34 ms / crop` | `187.3 crop/s` |
| **ReID (`hybrid` backend: Custom + ONNX + DIP Root-HSV)** | **`8.87 ms / crop`** | **`112.7 crop/s`** |
| Topology Graph Query (`NetworkX`) | `0.0078 ms / query` | `> 128,000 query/s` |
| YOLOv8n (`Nano` - single stream) | `10.65 ms` | `93.9 FPS` |
| YOLOv8s (`Small` - single stream) | `18.03 ms` | `55.5 FPS` |
| 3-Camera `YOLO.track` (`half=False`, đã đo khi benchmark GPU) | `31.1 ms / loop` | `32.2 FPS` |

### 5.2. Phần B — Phân tách Dữ liệu Đã Train (`ID 1, 2`) vs Ngoài Dataset (`Unseen ID 3`, 82 ảnh)
| Backend | Ngưỡng (`thresh`) | Same-ID Mean | Unseen-Diff Mean (`ID 3` vs `1,2`) | Separation Margin | TAR (Nhận đúng cùng người) | FMR(Unseen) (Nhận nhầm người lạ `ID 3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `custom` (2-ID cũ) | `0.25` | `0.768` | `0.212` | `0.556` | `100.0%` | **`42.4%` (Nguyên nhân ID switching!)** |
| `custom` | `0.50` | `0.768` | `0.212` | `0.556` | `99.2%` | `4.5%` |
| `onnx` | `0.45` | `0.611` | `0.354` | `0.257` | `91.7%` | `8.0%` |
| **`hybrid` (Đề xuất)** | **`0.45`** | **`0.743`** | **`0.350`** | **`0.393`** | **`100.0%`** | **`8.5%`** |

### 5.3. Phần C — Chuỗi MTMCT 3 Camera + Kịch bản "Tied Person" (Chồng lấn 45%)
| Phương án đánh giá | IDF1 | IDP | IDR | ID Switches (`IDSW`) | Số ID dự đoán (`GT = 3`) | Số lần EMA Freeze (`OccFrz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (No ReID / Local ID) | `31.0%` | `31.0%` | `31.0%` | `7` | `10` | `0` |
| 2. Custom 2-ID + Greedy (Old, `th=0.25`) | `79.3%` | `79.3%` | `79.3%` | `1` | `3` | `0` |
| 3. ONNX + Topology + Hungarian (`th=0.45`) | `93.1%` | `93.1%` | `93.1%` | `1` | `3` | `12` |
| **4. Hybrid + Topology + Hung + OccEMA (`th=0.45`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0`** | **`3`** | **`12`** |

---

## 6. Kết luận & Hướng phát triển (Conclusion)

### Kết luận
1. Hệ thống đã xác minh và khắc phục triệt để 2 lỗ hổng cốt lõi được Giảng viên chỉ ra:
   - **Lỗ hổng Evaluation & Overfitting ngoài dataset:** Đã tách dữ liệu kiểm thử người lạ (`Unseen ID 3`, 34 ảnh / 82 ảnh thực) và chứng minh nguyên nhân FMR 42.4% của bản cũ; thay thế bằng kiến trúc **`hybrid` (`Custom + ONNX + DIP 3-Strip Root-HSV`)** giúp **TAR đạt 100.0%** đồng thời hạ tỷ lệ nhận nhầm người lạ xuống **8.5%** ở độ trễ chỉ `8.87 ms/crop`.
   - **Bài toán Tied Person & ID Switching liên phòng:** Kết hợp **Hungarian 1-to-1 Joint Assignment (`match_batch`)** + **Occlusion-Aware EMA Freeze (`_is_box_occluded`)** + **NetworkX Topology Guard**, nâng **IDF1 từ 31.0% (Baseline) và 79.3% (Old Greedy) lên 100.0% với 0 ID Switches** trên kịch bản MTMCT 3 camera có che khuất 45%.
2. Toàn bộ các bài kiểm thử đơn vị ([`tests/test_pipeline.py`](../tests/test_pipeline.py), [`tests/test_reid.py`](../tests/test_reid.py), [`tests/test_topology.py`](../tests/test_topology.py)) và kịch bản benchmark đều tái lập được trực tiếp bằng mã nguồn trong repository.

### Hướng phát triển tiếp theo
- Thu thập thêm dữ liệu crop thực tế đa dạng danh tính (tối thiểu 15–30 người khác nhau ở nhiều phòng học) để re-train `CustomReIDNet` bằng script đã cứng hóa [`scripts/train_reid.py`](../scripts/train_reid.py) và lưu thành bộ kiểm thử chuẩn trên video thực tế đa người đồng thời (*Crowd MTMCT Dataset*).
- Bổ sung cơ chế suy luận đặc trưng theo *Tracklet* (tổng hợp trung bình chất lượng cao của 5–10 frame rõ nét nhất trước khi gán chéo camera) để giảm thêm FMR của người lạ mặc trang phục đơn sắc giống nhau.
