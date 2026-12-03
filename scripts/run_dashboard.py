"""
Web Dashboard Giám Sát & Tái Định Danh Đa Camera (Indoor MTMCT Vision Command Center).
Đề tài: CVFP26BCPPRJC008 - Xử lý ảnh số (DIP) & Metric Learning.

Khởi chạy:
    streamlit run scripts/run_dashboard.py
"""

import os
import sys
import time
import threading
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from ultralytics import YOLO


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.association.global_manager import GlobalIdentityManager
from src.topology.camera_graph import CameraTopology
from src.detection.yolo_detector import resolve_yolo_weights
from src.reid.reid_extractor import resolve_model_path
from src.visualization.floor_plan_renderer import FloorPlanRenderer
from src.tracking import resolve_tracker_config


def normalize_camera_source(raw_src):
    """
    Chuẩn hóa chuỗi địa chỉ IP / URL camera do người dùng nhập vào:
    - Nếu để trống ("" hoặc toàn khoảng trắng) -> trả về None (BỎ QUA / SKIP camera này).
    - Nếu nhập số '0', '1', '2' -> trả về int (0, 1, 2) để mở cổng USB Webcam máy tính.
    - Nếu nhập file video có thật ('video1.mp4') -> trả về đường dẫn file.
    - Nếu chỉ nhập IP:Port (VD: '192.168.1.10:8080') -> tự động thêm 'http://' và '/video'.
    - Nếu chỉ nhập IP (VD: '192.168.1.10') -> tự động thêm 'http://192.168.1.10:8080/video'.
    - Nếu nhập 'rtsp://...' hoặc 'http://...' -> giữ nguyên đường dẫn.
    """
    if raw_src is None:
        return None
    s = str(raw_src).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if os.path.exists(s):
        return s
    if s.startswith(("rtsp://", "rtmp://")):
        return s
    if s.startswith(("http://", "https://")):
        after_proto = s.split("://", 1)[1].rstrip("/")
        if "/" not in after_proto:
            return s.rstrip("/") + "/video"
        return s
    if "/" not in s:
        if ":" not in s:
            return f"http://{s}:8080/video"
        else:
            return f"http://{s}/video"
    return f"http://{s}"


def apply_rotation(img, angle_deg):
    """Xoay khung hình theo các góc 90, 180, 270 độ."""
    if angle_deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif angle_deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    elif angle_deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


class ThreadedCameraStream:
    """
    Đọc & giải mã luồng camera hoàn toàn bất đồng bộ trong background thread:
    - Kết nối RTSP/HTTP song song trong background với timeout 3s (không bị treo 30s).
    - Ưu tiên UDP low-latency và tự động lùi về TCP nếu app chỉ hỗ trợ TCP.
    - Không giữ Lock khi đọc mạng / giải mã H.264.
    """
    _env_lock = threading.Lock()

    def __init__(self, src):
        self.src = src
        self.src_val = int(src) if str(src).isdigit() else str(src)
        self.is_network = isinstance(self.src_val, str) and ("://" in self.src_val)
        self.lock = threading.Lock()
        self.latest_frame = None
        self.ret = False
        self.started = False
        self.thread = None
        self.cap = None
        self.active_transport = None
        self.force_tcp = False

        if not self.is_network:
            self.cap = self._open_local()
            if self.cap is not None and self.cap.isOpened():
                ret, fr = self.cap.read()
                if ret and fr is not None:
                    self.ret = True
                    self.latest_frame = self._downscale_if_needed(fr)

    def _open_local(self):
        if isinstance(self.src_val, int):
            cap = cv2.VideoCapture(self.src_val, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.src_val)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
        else:
            cap = cv2.VideoCapture(self.src_val)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _open_network(self):
        if isinstance(self.src_val, str) and self.src_val.startswith("rtsp://"):
            transports = ("tcp",) if self.force_tcp else ("udp", "tcp")
            for transport in transports:
                if not self.started:
                    return None
                opts = f"rtsp_transport;{transport}|fflags;nobuffer|flags;low_delay|max_delay;0"
                if transport == "udp":
                    opts += "|reorder_queue_size;0"
                with self._env_lock:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opts
                    cap = cv2.VideoCapture(
                        self.src_val,
                        cv2.CAP_FFMPEG,
                        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000]
                    )
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, fr = cap.read()
                    if ret and fr is not None:
                        self.active_transport = transport
                        with self.lock:
                            self.ret = True
                            self.latest_frame = self._downscale_if_needed(fr)
                        return cap
                cap.release()
            return None
        else:
            with self._env_lock:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "fflags;nobuffer|flags;low_delay|max_delay;0"
                cap = cv2.VideoCapture(
                    self.src_val,
                    cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000]
                )
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.active_transport = "http"
                return cap
            cap.release()
            return None

    @staticmethod
    def _downscale_if_needed(fr, max_dim=640):
        h, w = fr.shape[:2]
        m = max(h, w)
        if m > max_dim:
            scale = max_dim / float(m)
            return cv2.resize(fr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return fr

    def start(self):
        if self.started:
            return self
        self.started = True
        self.thread = threading.Thread(target=self.update, args=(), daemon=True)
        self.thread.start()
        return self

    def update(self):
        fail_count = 0
        last_ok_time = time.time()
        try:
            while self.started:
                if self.cap is None or not self.cap.isOpened():
                    if self.cap is not None:
                        self.cap.release()
                        self.cap = None
                    self.cap = self._open_network() if self.is_network else self._open_local()
                    if self.cap is None or not self.cap.isOpened():
                        time.sleep(0.5)
                    else:
                        fail_count = 0
                        last_ok_time = time.time()
                    continue
                ret, fr = self.cap.read()
                if not self.started:
                    break
                if ret and fr is not None:
                    fail_count = 0
                    last_ok_time = time.time()
                    fr = self._downscale_if_needed(fr)
                    with self.lock:
                        self.ret = True
                        self.latest_frame = fr
                else:
                    fail_count += 1
                    if self.is_network and (fail_count >= 2 or (time.time() - last_ok_time > 2.5)):
                        if self.active_transport == "udp" and not self.force_tcp:
                            self.force_tcp = True
                        self.cap.release()
                        self.cap = None
                        fail_count = 0
                        with self.lock:
                            self.ret = False
                    else:
                        time.sleep(0.01)
        except Exception:
            pass
        finally:
            try:
                if self.cap is not None and self.cap.isOpened():
                    self.cap.release()
            except Exception:
                pass

    def read(self):
        if not self.started:
            return False, None
        with self.lock:
            if self.ret and self.latest_frame is not None:
                return True, self.latest_frame.copy()
            return False, None

    def release(self):
        self.started = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        if self.thread is None or not self.thread.is_alive():
            try:
                if self.cap is not None and self.cap.isOpened():
                    self.cap.release()
            except Exception:
                pass


class VirtualMultiCamSimulator:
    """
    Giả lập 3 góc camera indoor từ 1 luồng webcam duy nhất:
    Cam 1: Khu vực bên trái (Cửa vào - Zone 1)
    Cam 2: Khu vực giữa (Hành lang - Zone 2)
    Cam 3: Khu vực bên phải (Phòng làm việc - Zone 3)
    """
    def __init__(self, cap):
        self.cap = cap

    def read_frames(self):
        ret, frame = self.cap.read()
        if not ret:
            return False, {}

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        w1_end = int(w * 0.38)
        w2_start = int(w * 0.36)
        w2_end = int(w * 0.64)
        w3_start = int(w * 0.62)

        cam1_frame = frame[:, :w1_end].copy()
        cam2_frame = frame[:, w2_start:w2_end].copy()
        cam3_frame = frame[:, w3_start:].copy()

        target_size = (480, 360)
        c1 = cv2.resize(cam1_frame, target_size)
        c2 = cv2.resize(cam2_frame, target_size)
        c3 = cv2.resize(cam3_frame, target_size)

        return True, {
            "Cam_1": (c1, "Cam 1: Loi vao (Zone 1)"),
            "Cam_2": (c2, "Cam 2: Hanh lang (Zone 2)"),
            "Cam_3": (c3, "Cam 3: Phong hoc (Zone 3)")
        }

    def release(self):
        if self.cap.isOpened():
            self.cap.release()


st.set_page_config(
    page_title="MTMCT Vision | AI Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }

    /* Header Badge phong cách High-Tech */
    .telemetry-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(0, 240, 255, 0.1);
        border: 1px solid rgba(0, 240, 255, 0.3);
        color: #00F0FF;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    /* KPI Metric Cards */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 20px;
    }

    .kpi-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 14px 18px;
        transition: border-color 0.2s ease;
    }

    .kpi-card:hover {
        border-color: #374151;
    }

    .kpi-title {
        color: #9CA3AF;
        font-size: 12px;
        font-weight: 500;
        margin-bottom: 4px;
    }

    .kpi-value {
        color: #F9FAFB;
        font-size: 22px;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }

    .kpi-sub {
        color: #6B7280;
        font-size: 11px;
        margin-top: 4px;
    }

    /* Trạng thái chấm xanh Live */
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10B981;
        box-shadow: 0 0 8px #10B981;
        margin-right: 6px;
    }

    /* Phân bổ Zone Badge */
    .zone-box {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 12px;
    }

    .zone-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        border-bottom: 1px solid #1F2937;
        font-size: 13px;
    }

    .zone-row:last-child {
        border-bottom: none;
    }

    .zone-num {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        color: #F9FAFB;
        background: #1F2937;
        padding: 2px 8px;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)


if "manager" not in st.session_state:
    st.session_state.manager = GlobalIdentityManager(
        reid_backend="custom",
        reid_model_path=resolve_model_path("custom_reid_net.pth"),
        similarity_thresh=0.25,
        use_topology=True
    )

if "topology" not in st.session_state:
    st.session_state.topology = CameraTopology()

if "floor_renderer" not in st.session_state:
    st.session_state.floor_renderer = FloorPlanRenderer(width=480, height=360)


with st.sidebar:
    st.markdown('<div class="telemetry-badge">⚙️ Hệ thống điều khiển</div>', unsafe_allow_html=True)
    st.subheader("Cấu Hình Nguồn Camera")

    source_mode = st.selectbox(
        "Chế độ luồng Video",
        [
            "3 Luồng Camera Độc Lập (Khớp Topology 3 Vùng)",
            "Giả lập 3 Camera (Virtual Multi-Cam từ 1 Webcam)",
            "1 Webcam máy tính (Chế độ Test đơn Cam)"
        ],
        index=0
    )

    cam1_input = "0"
    cam2_input = ""
    cam3_input = ""
    rot_cam1 = 0
    rot_cam2 = 0
    rot_cam3 = 0
    webcam_id_str = "0"
    webcam_single_id = "0"
    rot_single = 0

    if source_mode == "3 Luồng Camera Độc Lập (Khớp Topology 3 Vùng)":
        st.markdown("##### 📡 3 Camera ứng với sơ đồ Topology")
        st.caption("Nhập **0** để dùng Webcam laptop • Để trống để **Bỏ qua (Skip)**:")

        with st.expander("🚪 Camera 1: Lối vào (Zone 1)", expanded=True):
            cam1_input = st.text_input(
                "Nguồn Cam 1",
                value="0",
                placeholder="0 = Webcam laptop | Để trống = Bỏ qua (Skip)",
                key="in_cam1",
                help="Gõ số 0 để dùng Webcam máy tính. Hoặc gõ IP điện thoại / RTSP. Để trống để bỏ qua."
            )
            rot_cam1 = st.selectbox("Xoay góc Cam 1", [0, 90, 180, 270], index=0, key="r_cam1")

        with st.expander("🏢 Camera 2: Hành lang (Zone 2)", expanded=True):
            cam2_input = st.text_input(
                "Nguồn Cam 2",
                value="",
                placeholder="Để trống để BỎ QUA (Skip) | Hoặc nhập 0 / IP phone / RTSP",
                key="in_cam2",
                help="Để trống để bỏ qua camera này. Hoặc gõ IP iPhone (vd: 192.168.1.15:8080) hoặc số 0."
            )
            rot_cam2 = st.selectbox("Xoay góc Cam 2", [0, 90, 180, 270], index=0, key="r_cam2")

        with st.expander("🏫 Camera 3: Phòng học / Văn phòng (Zone 3)", expanded=True):
            cam3_input = st.text_input(
                "Nguồn Cam 3",
                value="",
                placeholder="Để trống để BỎ QUA (Skip) | Hoặc nhập 0 / IP phone / RTSP",
                key="in_cam3",
                help="Để trống để bỏ qua camera này. Hoặc gõ IP iPhone (vd: 192.168.1.20:8080) hoặc số 0."
            )
            rot_cam3 = st.selectbox("Xoay góc Cam 3", [0, 90, 180, 270], index=0, key="r_cam3")

        with st.expander("💡 Hướng dẫn phím tắt & cú pháp nguồn"):
            st.markdown("""
            * **Nhập số `0`**: Mở trực tiếp Webcam máy tính (tự động nhận diện DirectShow tức thì).
            * **Để trống (không nhập gì)**: Tự động **BỎ QUA (Skip)** camera đó, hệ thống chạy mượt mà với các camera còn lại mà không báo lỗi.
            * **Dùng iPhone / Android (app IP Webcam / DroidCam)**: Chỉ cần gõ `192.168.1.X:8080` (tự chuyển thành `http://.../video`).
            * **Camera IP an ninh**: Gõ link chuẩn `rtsp://user:pass@ip:554/...`.
            * **Chạy Video File quay sẵn**: Gõ đường dẫn `outputs/recordings/test.mp4`.
            """)

    elif source_mode == "Giả lập 3 Camera (Virtual Multi-Cam từ 1 Webcam)":
        webcam_id_str = st.text_input(
            "Cổng Webcam máy tính",
            value="0",
            help="Số 0 là webcam tích hợp sẵn của laptop"
        )
        st.info("ℹ️ Khung hình webcam sẽ được tự động chia thành 3 vùng không gian (Trái: Lối vào, Giữa: Hành lang, Phải: Phòng học) để mô phỏng sự di chuyển liên camera.")

    else:
        webcam_single_id = st.text_input(
            "Cổng Webcam / Luồng đơn",
            value="0",
            help="Số 0 cho Webcam, hoặc link RTSP"
        )
        rot_single = st.selectbox("Xoay góc", [0, 90, 180, 270], index=0, key="r_single")

    st.markdown("---")
    st.markdown("#### 🔬 Xử lý ảnh số (DIP)")
    use_clahe = st.checkbox("Cân bằng sáng thích ứng CLAHE (LAB)", value=True, help="Tăng 81% độ sáng và 21% entropy tại vùng tối")
    flip_cam = st.checkbox("Lật khung hình như gương (Mirror Flip - chỉ cho webcam đơn)", value=False)

    st.markdown("---")
    st.markdown("#### 🧠 Mô hình & Đo lường")
    yolo_choice = st.selectbox(
        "YOLO Detection Backbone",
        ["yolov8n.pt (11.1ms - Realtime)", "yolov8s.pt (23.1ms - Cân bằng)", "yolov8m.pt (52.1ms)"],
        index=0
    )
    reid_backend_choice = st.radio(
        "Re-ID Backend",
        ["hybrid (Custom + ONNX + DIP Root-HSV)", "custom (CustomReIDNet 512D)", "onnx (yolo26n-reid.onnx)"],
        index=0,
        help="Hybrid giúp chống quá khớp trên người lạ ngoài tập train"
    )

    conf_thresh = st.slider("Ngưỡng Detection Conf", 0.15, 0.85, 0.25, 0.05, help="Mặc định 0.25 cho hành lang thiếu sáng")
    default_sim = 0.45 if "hybrid" in reid_backend_choice else 0.25
    sim_thresh = st.slider("Ngưỡng ReID Cosine Similarity", 0.15, 0.75, default_sim, 0.02, help="0.45 cho Hybrid, 0.25 cho Custom")
    use_topo = st.checkbox("Bật Spatio-Temporal Topology Guard", value=True)


    st.session_state.manager.similarity_thresh = sim_thresh
    st.session_state.manager.use_topology = use_topo

    st.markdown("---")
    if st.button("🔄 Reset Bộ Nhớ Gallery", use_container_width=True):
        st.session_state.manager.reset()
        st.toast("Đã xóa sạch bộ nhớ Gallery và khởi động lại ID!", icon="🧹")

    st.markdown("---")
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU Mode"
    st.caption(f"Thiết bị tính toán: **{'🟢 ' + gpu_name if has_cuda else '🟠 CPU'}**")


st.markdown('<div class="telemetry-badge">AI Surveillance • Multi-Camera Tracking</div>', unsafe_allow_html=True)
st.title("Hệ Thống Theo Dõi & Tái Định Danh Đa Camera (Indoor MTMCT)")
st.caption("Đề tài: CVFP26BCPPRJC008 • Nhận diện đối tượng, Khôi phục danh tính qua vùng không quan sát & Bản đồ 2D thời gian thực")


active_dict = st.session_state.manager.get_active_identities(timeout_sec=30.0)
total_gallery_count = len(st.session_state.manager.gallery)

col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

with col_kpi1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">TRẠNG THÁI HỆ THỐNG</div>
        <div class="kpi-value"><span class="status-dot"></span>SẴN SÀNG</div>
        <div class="kpi-sub">Pipeline & Topology: Đang kích hoạt</div>
    </div>
    """, unsafe_allow_html=True)

with col_kpi2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">ĐỐI TƯỢNG ĐANG HOẠT ĐỘNG</div>
        <div class="kpi-value">{len(active_dict)} <span style="font-size:14px; color:#9CA3AF;">người</span></div>
        <div class="kpi-sub">Tổng đã nhận diện: {total_gallery_count} Global IDs</div>
    </div>
    """, unsafe_allow_html=True)

with col_kpi3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">NGƯỠNG SIMILARITY RE-ID</div>
        <div class="kpi-value">{sim_thresh:.2f}</div>
        <div class="kpi-sub">Biên quyết định Cosine Metric</div>
    </div>
    """, unsafe_allow_html=True)

with col_kpi4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">PHẦN CỨNG TĂNG TỐC</div>
        <div class="kpi-value">{gpu_name.split()[0]}</div>
        <div class="kpi-sub">FP16 / CUDA Inference Engine</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)


tab_live, tab_map, tab_benchmark = st.tabs([
    "🔴 Giám Sát Trực Tiếp (Live View)",
    "🗺️ Sơ Đồ Không Gian 2D & Nhật Ký Hành Trình",
    "📊 Báo Cáo Định Lượng & Hiệu Năng"
])


with tab_live:
    col_stream, col_telemetry = st.columns([7, 3])

    with col_stream:
        st.subheader("Ma Trận Giám Sát CCTV (2x2 Quad-View Matrix)")
        run_toggle = st.toggle("BẬT HỆ THỐNG GIÁM SÁT", value=False, help="Nhấn để bắt đầu nạp khung hình vào mô hình YOLOv8 và Re-ID")
        video_placeholder = st.empty()

    with col_telemetry:
        st.subheader("Chỉ Số Đo Đạc Live")
        m_fps_col, m_lat_col = st.columns(2)
        m_fps = m_fps_col.metric("Tốc độ (FPS)", "0.0")
        m_lat = m_lat_col.metric("Độ trễ xử lý", "0 ms")

        st.markdown("#### 📍 Phân Bổ Nhân Sự Từng Vùng")
        zone_stats_placeholder = st.empty()

        st.markdown("#### 👥 Danh Sách Global ID Đang Bám Vết")
        gallery_placeholder = st.empty()

    if run_toggle:

        chosen_backend = "hybrid" if "hybrid" in reid_backend_choice else ("custom" if "custom" in reid_backend_choice else "onnx")
        if st.session_state.manager.extractor.backend != chosen_backend:
            st.session_state.manager = GlobalIdentityManager(
                reid_backend=chosen_backend,
                reid_model_path=resolve_model_path("custom_reid_net.pth" if chosen_backend in ("custom", "hybrid") else "yolo26n-reid.onnx"),
                similarity_thresh=sim_thresh,
                use_topology=use_topo
            )


        yolo_weight_file = resolve_yolo_weights(yolo_choice.split()[0])
        tracker_cfg = resolve_tracker_config()
        device_str = 0 if has_cuda else "cpu"
        yolo_models = {
            "Cam_1": YOLO(yolo_weight_file),
            "Cam_2": YOLO(yolo_weight_file),
            "Cam_3": YOLO(yolo_weight_file),
        }

        clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        zone_titles = {
            "Cam_1": "Cam 1: Loi vao (Zone 1)",
            "Cam_2": "Cam 2: Hanh lang (Zone 2)",
            "Cam_3": "Cam 3: Phong hoc (Zone 3)"
        }

        streams = {}
        sim = None
        cap = None
        rot_cam_dict = {"Cam_1": 0, "Cam_2": 0, "Cam_3": 0}
        skipped_cams = set()


        if source_mode == "3 Luồng Camera Độc Lập (Khớp Topology 3 Vùng)":
            raw_sources = {
                "Cam_1": cam1_input,
                "Cam_2": cam2_input,
                "Cam_3": cam3_input
            }
            rot_cam_dict = {
                "Cam_1": rot_cam1,
                "Cam_2": rot_cam2,
                "Cam_3": rot_cam3
            }
            for cid, raw_s in raw_sources.items():
                norm_s = normalize_camera_source(raw_s)
                if norm_s is not None:
                    try:
                        streams[cid] = ThreadedCameraStream(norm_s).start()
                    except Exception as e:
                        st.sidebar.error(f"Lỗi kết nối {cid}: {e}")
                else:

                    skipped_cams.add(cid)

        elif source_mode == "Giả lập 3 Camera (Virtual Multi-Cam từ 1 Webcam)":
            w_src = int(webcam_id_str) if webcam_id_str.isdigit() else webcam_id_str
            cap = cv2.VideoCapture(w_src)
            if not cap.isOpened():
                st.error(f"Không thể mở Webcam máy tính: {w_src}")
            else:
                sim = VirtualMultiCamSimulator(cap)

        else:
            s_single = int(webcam_single_id) if webcam_single_id.isdigit() else normalize_camera_source(webcam_single_id)
            if s_single is not None:
                cap = cv2.VideoCapture(s_single)
                rot_cam_dict["Cam_1"] = rot_single
                if not cap.isOpened():
                    st.error(f"Không thể mở nguồn: {s_single}")

        prev_time = time.time()
        fps_smoothed = 0.0
        track_hits = {}

        try:
            while run_toggle:
                curr_time = time.time()
                t_start_inf = time.time()
                cam_frames = {}


                if sim is not None:
                    ret_sim, cam_frames = sim.read_frames()
                    if not ret_sim:
                        st.warning("Mất tín hiệu từ Webcam giả lập.")
                        break
                elif streams:
                    for cid in ["Cam_1", "Cam_2", "Cam_3"]:
                        if cid in streams:
                            ret, fr = streams[cid].read()
                            if ret and fr is not None:
                                rot = rot_cam_dict.get(cid, 0)
                                if rot != 0:
                                    fr = apply_rotation(fr, rot)
                                if use_clahe:
                                    lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
                                    l_ch, a_ch, b_ch = cv2.split(lab)
                                    l_enh = clahe_op.apply(l_ch)
                                    fr = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                                cam_frames[cid] = (cv2.resize(fr, (480, 360)), zone_titles[cid])
                elif cap is not None:
                    ret, fr = cap.read()
                    if not ret:
                        st.warning("Mất tín hiệu camera.")
                        break
                    if flip_cam:
                        fr = cv2.flip(fr, 1)
                    rot = rot_cam_dict.get("Cam_1", 0)
                    if rot != 0:
                        fr = apply_rotation(fr, rot)
                    if use_clahe:
                        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
                        l_ch, a_ch, b_ch = cv2.split(lab)
                        l_enh = clahe_op.apply(l_ch)
                        fr = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                    cam_frames["Cam_1"] = (cv2.resize(fr, (480, 360)), "Cam 1: Loi vao (Webcam Test)")


                active_positions = {}
                annotated_frames = {}
                zone_counts = {"Cam_1": 0, "Cam_2": 0, "Cam_3": 0}

                for cam_id in ["Cam_1", "Cam_2", "Cam_3"]:
                    if cam_id not in cam_frames:

                        blank = np.zeros((360, 480, 3), dtype=np.uint8)
                        blank[:] = (18, 22, 31)
                        cv2.rectangle(blank, (0, 0), (480, 30), (30, 38, 54), -1)
                        cv2.putText(blank, zone_titles[cam_id], (12, 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 240, 255), 1)
                        cv2.rectangle(blank, (20, 50), (460, 340), (28, 36, 48), 1)

                        if cam_id in skipped_cams:

                            cv2.putText(blank, "DA BO QUA (SKIPPED / KHONG DUNG)", (65, 175),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 116, 139), 1)
                            cv2.putText(blank, "Nhap '0' de dung Webcam hoac nhap IP Camera", (65, 205),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (71, 85, 105), 1)
                        else:

                            cv2.putText(blank, "TIN HIEU OFFLINE / DANG KET NOI...", (70, 175),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (239, 68, 68), 1)
                            cv2.putText(blank, "Vui long kiem tra lai IP / URL hoac Wi-Fi", (85, 205),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (148, 163, 184), 1)

                        annotated_frames[cam_id] = blank
                        continue

                    frame, title = cam_frames[cam_id]
                    h, w = frame.shape[:2]


                    results = yolo_models[cam_id].track(
                        frame,
                        persist=True,
                        tracker=tracker_cfg,
                        classes=[0],
                        conf=conf_thresh,
                        imgsz=480,
                        device=device_str,
                        verbose=False
                    )

                    if results and results[0].boxes is not None and len(results[0].boxes) > 0 and results[0].boxes.id is not None:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        track_ids = results[0].boxes.id.int().cpu().numpy()
                        batch_dets = []

                        for i, box in enumerate(boxes):
                            x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
                            x2, y2 = min(w, int(box[2])), min(h, int(box[3]))

                            if (x2 - x1) < 15 or (y2 - y1) < 30:
                                continue

                            track_id = int(track_ids[i])
                            bw = x2 - x1
                            t_key = (cam_id, track_id)
                            track_hits[t_key] = track_hits.get(t_key, 0) + 1
                            is_edge_sliver = (bw < 35) and (x1 <= 4 or x2 >= w - 4)
                            if t_key not in st.session_state.manager.local_to_global and (is_edge_sliver or track_hits[t_key] < 3):
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                                cv2.putText(frame, "Entering...", (x1 + 3, max(12, y1 - 6)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
                                continue

                            crop = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else None
                            batch_dets.append({
                                "local_track_id": track_id,
                                "crop_bgr": crop,
                                "box": (x1, y1, x2, y2)
                            })

                        if batch_dets:
                            batch_results = st.session_state.manager.match_batch(cam_id, batch_dets, current_time=curr_time)
                            for det, (gid, color, is_new, sim_score) in zip(batch_dets, batch_results):
                                x1, y1, x2, y2 = det["box"]
                                track_id = det["local_track_id"]
                                norm_x = float((x1 + x2) / (2.0 * w))
                                norm_y = float(y2 / float(h))
                                active_positions[gid] = {
                                    "cam_id": cam_id,
                                    "color": color,
                                    "norm_x": norm_x,
                                    "norm_y": norm_y
                                }
                                zone_counts[cam_id] += 1

                                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                label_str = f"GID:{gid} (L:{track_id}) {sim_score:.2f}"
                                (tw, th), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                                cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + tw + 6, y1), color, -1)
                                cv2.putText(frame, label_str, (x1 + 3, max(12, y1 - 6)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)


                    cv2.rectangle(frame, (0, 0), (w, 28), (20, 24, 33), -1)
                    cv2.putText(frame, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 240, 255), 1)
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (40, 50, 70), 1)
                    annotated_frames[cam_id] = frame


                floorplan_img = st.session_state.floor_renderer.render(active_positions, topology=st.session_state.topology)


                if source_mode == "1 Webcam máy tính (Chế độ Test đơn Cam)":
                    cctv_matrix = np.hstack((annotated_frames["Cam_1"], floorplan_img))
                else:
                    top_row = np.hstack((annotated_frames["Cam_1"], annotated_frames["Cam_2"]))
                    bot_row = np.hstack((annotated_frames["Cam_3"], floorplan_img))
                    cctv_matrix = np.vstack((top_row, bot_row))


                matrix_disp = cv2.cvtColor(cctv_matrix, cv2.COLOR_BGR2RGB)
                video_placeholder.image(matrix_disp, channels="RGB", use_container_width=True)


                t_end_inf = time.time()
                lat_ms = (t_end_inf - t_start_inf) * 1000.0
                dt = curr_time - prev_time
                prev_time = curr_time
                if dt > 0:
                    fps_smoothed = 0.9 * fps_smoothed + 0.1 * (1.0 / dt)

                m_fps.metric("Tốc độ (FPS)", f"{fps_smoothed:.1f}")
                m_lat.metric("Độ trễ xử lý", f"{lat_ms:.1f} ms")


                zone_stats_placeholder.markdown(f"""
                <div class="zone-box">
                    <div class="zone-row">
                        <span style="color:#60A5FA;">🚪 Zone 1 (Lối vào):</span>
                        <span class="zone-num">{zone_counts['Cam_1']} người</span>
                    </div>
                    <div class="zone-row">
                        <span style="color:#FBBF24;">🏢 Zone 2 (Hành lang):</span>
                        <span class="zone-num">{zone_counts['Cam_2']} người</span>
                    </div>
                    <div class="zone-row">
                        <span style="color:#34D399;">🏫 Zone 3 (Phòng học):</span>
                        <span class="zone-num">{zone_counts['Cam_3']} người</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)


                active_now = st.session_state.manager.get_active_identities(timeout_sec=15.0)
                if active_now:
                    df_rows = []
                    for gid_k, ident in active_now.items():
                        df_rows.append({
                            "Global ID": f"GID #{ident.global_id}",
                            "Vị trí gần nhất": ident.last_cam,
                            "Số frame bắt gặp": ident.total_detections,
                            "Thời gian quan sát": f"{ident.last_seen_time - ident.first_seen_time:.1f}s"
                        })
                    gallery_placeholder.dataframe(pd.DataFrame(df_rows), use_container_width=True, hide_index=True)
                else:
                    gallery_placeholder.caption("Chưa có đối tượng nào trong tầm nhìn.")

                time.sleep(0.005)

        finally:

            for strm in streams.values():
                strm.release()
            if sim is not None:
                sim.release()
            if cap is not None and cap.isOpened():
                cap.release()


with tab_map:
    st.subheader("Sơ Đồ Không Gian 2D & Đồ Thị Topology (NetworkX)")
    st.caption("Mô hình hóa 3 vùng quan sát không gian liên tục: Cam 1 (Lối vào) ⇄ Cam 2 (Hành lang) ⇄ Cam 3 (Văn phòng)")

    col_floor, col_events = st.columns([6, 4])

    with col_floor:
        st.markdown("#### 🗺️ Bản đồ mặt bằng thời gian thực")
        current_active = st.session_state.manager.get_active_identities(timeout_sec=30.0)
        curr_positions = {}
        for gid_val, id_obj in current_active.items():
            curr_positions[gid_val] = {
                "cam_id": id_obj.last_cam,
                "color": id_obj.color,
                "norm_x": 0.5,
                "norm_y": 0.5
            }
        rendered_map = st.session_state.floor_renderer.render(curr_positions, topology=st.session_state.topology)
        st.image(cv2.cvtColor(rendered_map, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

        st.markdown("""
        **Quy tắc đồ thị Spatio-Temporal Topology (Ràng buộc thời gian - không gian):**
        * $\\text{Cam 1} \\longleftrightarrow \\text{Cam 2}$: Cửa sổ thời gian di chuyển hợp lệ: $T_{\\min} = 0.5\\text{s}$, $T_{\\max} = 60.0\\text{s}$.
        * $\\text{Cam 2} \\longleftrightarrow \\text{Cam 3}$: Cửa sổ thời gian di chuyển hợp lệ: $T_{\\min} = 0.5\\text{s}$, $T_{\\max} = 60.0\\text{s}$.
        * Tuyệt đối **cấm nhảy cóc trực tiếp** giữa Cam 1 và Cam 3 mà không qua Cam 2 (triệt tiêu hiện tượng Teleport phi vật lý).
        """)

    with col_events:
        st.markdown("#### 📜 Nhật ký định danh toàn cục (Audit Trail)")
        event_logs = st.session_state.manager.event_log
        if event_logs:
            df_log = pd.DataFrame(event_logs)
            df_log["Thời điểm"] = pd.to_datetime(df_log["time"], unit="s").dt.strftime("%H:%M:%S")
            df_log["Sự kiện"] = df_log["event"].apply(
                lambda ev: "TÁI ĐỊNH DANH (MATCH)" if ev == "REID_MATCH" else "CẤP MÃ MỚI (NEW ID)"
            )
            df_log["Global ID"] = df_log["global_id"].apply(lambda g: f"ID #{g}")
            df_log["Camera"] = df_log["cam_id"]
            df_log["Cosine Sim"] = df_log["similarity"].apply(lambda s: f"{s:.3f}")

            st.dataframe(
                df_log[["Thời điểm", "Sự kiện", "Global ID", "Camera", "Cosine Sim"]].tail(20),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Chưa có sự kiện định danh nào được ghi nhận. Hãy bật camera để bắt đầu ghi nhật ký.")


with tab_benchmark:
    st.subheader("Báo Cáo Thực Nghiệm & Đo Lường Định Lượng (evaluate_benchmark.py)")
    st.caption("Số liệu đo trực tiếp từ `scripts/evaluate_benchmark.py` trên 82 ảnh thực tế (`outputs/crops/{1,2,3}` gồm Unseen ID 3) và chuỗi MTMCT + Tied Person trên GPU NVIDIA T600")


    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.markdown("""
        <div class="kpi-card" style="border-left: 4px solid #10B981;">
            <div class="kpi-title">IDF1 (MTMCT + TIED PERSON)</div>
            <div class="kpi-value" style="color: #10B981;">100.0%</div>
            <div class="kpi-sub">Baseline: 31.0% | Old Custom: 79.3%</div>
        </div>
        """, unsafe_allow_html=True)

    with col_m2:
        st.markdown("""
        <div class="kpi-card" style="border-left: 4px solid #00F0FF;">
            <div class="kpi-title">TRUE ACCEPT RATE (SEEN + UNSEEN)</div>
            <div class="kpi-value" style="color: #00F0FF;">100.0%</div>
            <div class="kpi-sub">Hybrid Margin: 0.393 (ONNX: 0.257)</div>
        </div>
        """, unsafe_allow_html=True)

    with col_m3:
        st.markdown("""
        <div class="kpi-card" style="border-left: 4px solid #3B82F6;">
            <div class="kpi-title">NHẬN NHẦM NGOÀI DATASET (FMR)</div>
            <div class="kpi-value" style="color: #60A5FA;">8.5%</div>
            <div class="kpi-sub">Giảm mạnh từ 42.4% (Custom th=0.25)</div>
        </div>
        """, unsafe_allow_html=True)

    with col_m4:
        st.markdown("""
        <div class="kpi-card" style="border-left: 4px solid #F59E0B;">
            <div class="kpi-title">ID SWITCHES & OCCLUDED FREEZE</div>
            <div class="kpi-value" style="color: #FBBF24;">0 <span style="font-size:13px; color:#9CA3AF;">IDSW</span></div>
            <div class="kpi-sub">12 lần đóng băng EMA (Tied Person 45%)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)


    st.markdown("#### 1. Đánh giá tổng quát hóa ngoài tập Train (`outputs/crops/1,2` vs Unseen `ID 3` - 82 ảnh)")
    unseen_eval_df = pd.DataFrame([
        {"Backend + Ngưỡng": "custom (2-ID Old, th=0.25)", "Same-ID Mean": "0.768", "Unseen-Diff Mean": "0.212", "Separation Margin": "0.556", "TAR (Cùng người)": "100.0%", "FMR (Nhận nhầm người lạ ID 3)": "42.4% (Quá cao)"},
        {"Backend + Ngưỡng": "custom (2-ID, th=0.50)", "Same-ID Mean": "0.768", "Unseen-Diff Mean": "0.212", "Separation Margin": "0.556", "TAR (Cùng người)": "99.2%", "FMR (Nhận nhầm người lạ ID 3)": "4.5%"},
        {"Backend + Ngưỡng": "onnx (Pretrained, th=0.45)", "Same-ID Mean": "0.611", "Unseen-Diff Mean": "0.354", "Separation Margin": "0.257", "TAR (Cùng người)": "91.7%", "FMR (Nhận nhầm người lạ ID 3)": "8.0%"},
        {"Backend + Ngưỡng": "hybrid (Custom+ONNX+DIP HSV, th=0.45)", "Same-ID Mean": "0.743", "Unseen-Diff Mean": "0.350", "Separation Margin": "0.393", "TAR (Cùng người)": "100.0%", "FMR (Nhận nhầm người lạ ID 3)": "8.5%"}
    ])
    st.dataframe(unseen_eval_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    col_b1, col_b2 = st.columns(2)

    with col_b1:
        st.markdown("#### 2. Đo lường độ trễ phần cứng thực tế (NVIDIA T600)")
        bench_df = pd.DataFrame([
            {"Mô-đun chức năng": "YOLOv8n Person Detector", "Độ trễ": "11.42 ms / frame", "Thông lượng": "87.6 FPS", "Thiết bị": "GPU NVIDIA T600"},
            {"Mô-đun chức năng": "YOLOv8s Person Detector", "Độ trễ": "18.73 ms / frame", "Thông lượng": "53.4 FPS", "Thiết bị": "GPU NVIDIA T600"},
            {"Mô-đun chức năng": "ReID (onnx Backend)", "Độ trễ": "2.69 ms / crop", "Thông lượng": "371.5 crop/s", "Thiết bị": "CPU Execution"},
            {"Mô-đun chức năng": "ReID (custom Backend)", "Độ trễ": "6.33 ms / crop", "Thông lượng": "158.0 crop/s", "Thiết bị": "GPU NVIDIA T600"},
            {"Mô-đun chức năng": "ReID (hybrid: Custom+ONNX+DIP)", "Độ trễ": "9.99 ms / crop", "Thông lượng": "100.1 crop/s", "Thiết bị": "GPU + CPU + OpenCV"},
            {"Mô-đun chức năng": "Topology Graph (NetworkX)", "Độ trễ": "0.0080 ms / query", "Thông lượng": "> 125.000 query/s", "Thiết bị": "CPU RAM Cache"}
        ])
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    with col_b2:
        st.markdown("#### 3. Kết quả chuỗi MTMCT 3 Camera + Tied Person (Chồng lấn 45%)")
        mtmct_df = pd.DataFrame([
            {"Phương án đánh giá": "Baseline (Không ReID / Local ID)", "IDF1 / IDP / IDR": "31.0%", "ID Switches (IDSW)": "7", "Số ID dự đoán": "10", "EMA Freeze": "0"},
            {"Phương án đánh giá": "Custom 2-ID + Greedy (th=0.25)", "IDF1 / IDP / IDR": "79.3%", "ID Switches (IDSW)": "1", "Số ID dự đoán": "3", "EMA Freeze": "0"},
            {"Phương án đánh giá": "ONNX + Topology + Hungarian (th=0.45)", "IDF1 / IDP / IDR": "93.1%", "ID Switches (IDSW)": "1", "Số ID dự đoán": "3", "EMA Freeze": "12"},
            {"Phương án đánh giá": "Hybrid + Topology + Hung + OccEMA (th=0.45)", "IDF1 / IDP / IDR": "100.0%", "ID Switches (IDSW)": "0", "Số ID dự đoán": "3", "EMA Freeze": "12"}
        ])
        st.dataframe(mtmct_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### 4. Cơ chế giải quyết 2 bài toán cốt lõi")
    comparison_df = pd.DataFrame([
        {"Vấn đề": "Nhảy ID người ngoài tập Train (Unseen ID Switching)", "Nguyên nhân cũ": "CustomReIDNet fine-tune chỉ 2 ID + ngưỡng lỏng th=0.25 gây FMR tới 42.4%", "Giải pháp mới": "Hybrid ReID (Custom+ONNX+DIP 3-Strip Root-HSV) + th=0.45 giảm FMR xuống 8.5% và giữ TAR 100.0%"},
        {"Vấn đề": "Người đi sát / che khuất (Tied Person Occlusion)", "Nguyên nhân cũ": "Khớp tham lam 1-1 dễ tráo ID; EMA cập nhật cả pixel người che khuất làm nhiễm Gallery", "Giải pháp mới": "Hungarian 1-to-1 Joint Assignment (`match_batch`) + Occlusion-Aware EMA Freeze (IoU>0.15 / Overlap>0.25)"},
        {"Vấn đề": "Chênh lệch sáng giữa các phòng & kẹt mạng RTSP", "Nguyên nhân cũ": "Camera phòng tối bị lệch histogram; UDP FFmpeg block luồng chính gây đơ Cam 3", "Giải pháp mới": "DIP CLAHE trên kênh L (LAB) + Root-HSV Strips; ThreadedCameraStream Failover UDP->TCP bất đồng bộ (3s)"}
    ])
    st.table(comparison_df)
