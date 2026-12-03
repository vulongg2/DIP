"""
Script Benchmark & Đánh Giá Định Lượng Thực Nghiệm (Quantitative Evaluation Suite).
Đánh giá khách quan cả 3 phương diện theo chuẩn học thuật MTMCT:
1. Tốc độ & Độ trễ từng mô-đun trên phần cứng GPU/CPU (Latency & FPS).
2. Độ phân tách đặc trưng trên danh tính ĐÃ THẤY (Seen) vs NGOÀI TẬP TRAIN (Unseen / Out-of-Dataset).
3. Chỉ số Tracking chuẩn MOT/MTMCT (IDF1, IDP, IDR, ID Switches) trên kịch bản đa camera
   và kịch bản 'Tied Person' (2 người đứng chồng lấn / che khuất nhau).
"""

import time
import os
import sys
import glob
import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.reid.reid_extractor import ReIDExtractor, resolve_model_path
from src.topology.camera_graph import CameraTopology
from src.association.global_manager import GlobalIdentityManager


def load_real_crop_dataset(root_dir="outputs/crops"):
    """Nạp dữ liệu ảnh crop thực tế theo thư mục ID (outputs/crops/<id>/*.jpg)."""
    dataset = {}
    if not os.path.exists(root_dir):
        return dataset
    for cls_name in sorted(os.listdir(root_dir)):
        cls_dir = os.path.join(root_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        paths = sorted(glob.glob(os.path.join(cls_dir, "*.jpg")))
        imgs = [cv2.imread(p) for p in paths]
        imgs = [im for im in imgs if im is not None and im.size > 0]
        if imgs:
            dataset[cls_name] = imgs
    return dataset


def evaluate_unseen_separation(dataset, backend, model_path, thresh):
    """Đo TAR (cùng người), FMR (nhầm khác người - đặc biệt người ngoài tập train) và Margin."""
    ext = ReIDExtractor(backend=backend, model_path=resolve_model_path(model_path))
    feats = {cid: [ext.extract_crop_feature(c) for c in imgs] for cid, imgs in dataset.items()}

    same_sims = []
    diff_seen_sims = []
    diff_unseen_sims = []

    keys = sorted(feats.keys())
    for a in keys:
        for i in range(len(feats[a])):
            for j in range(i + 1, len(feats[a])):
                same_sims.append(float(np.dot(feats[a][i], feats[a][j])))

    for idx_a in range(len(keys)):
        for idx_b in range(idx_a + 1, len(keys)):
            ka, kb = keys[idx_a], keys[idx_b]
            sims = [float(np.dot(fa, fb)) for fa in feats[ka] for fb in feats[kb]]
            if "3" in (ka, kb):
                diff_unseen_sims.extend(sims)
            else:
                diff_seen_sims.extend(sims)

    same_arr = np.array(same_sims)
    unseen_arr = np.array(diff_unseen_sims) if diff_unseen_sims else np.array([0.0])
    seen_diff_arr = np.array(diff_seen_sims) if diff_seen_sims else np.array([0.0])

    tar = float(np.mean(same_arr >= thresh)) * 100.0
    fmr_unseen = float(np.mean(unseen_arr >= thresh)) * 100.0
    fmr_seen = float(np.mean(seen_diff_arr >= thresh)) * 100.0
    margin_unseen = float(np.mean(same_arr) - np.mean(unseen_arr))

    return {
        "backend": backend,
        "thresh": thresh,
        "same_mean": float(np.mean(same_arr)),
        "seen_diff_mean": float(np.mean(seen_diff_arr)),
        "unseen_diff_mean": float(np.mean(unseen_arr)),
        "margin_unseen": margin_unseen,
        "tar": tar,
        "fmr_seen": fmr_seen,
        "fmr_unseen": fmr_unseen,
    }


def make_occluded_crop(bg_person, fg_person, alpha_area=0.45):
    """Tạo ảnh crop 'Tied Person' thực tế: ghép nửa thân người fg đè lên người bg."""
    h, w = bg_person.shape[:2]
    fg_resized = cv2.resize(fg_person, (w, h))
    occ = bg_person.copy()
    cut_x = int(w * (1.0 - alpha_area))
    occ[:, cut_x:] = fg_resized[:, cut_x:]
    return occ


def compute_idf1_metrics(gt_sequence, pred_sequence):
    """
    Tính chỉ số chuẩn IDF1, IDP, IDR, IDSW trên chuỗi (frame_idx, gt_id, pred_gid).
    Áp dụng thuật toán ghép cặp 1-1 tối ưu giữa tập GT IDs và tập Predicted GIDs.
    """
    from scipy.optimize import linear_sum_assignment

    gt_ids = sorted(set(x[1] for x in gt_sequence))
    pred_ids = sorted(set(x[2] for x in pred_sequence))
    gt_idx = {g: i for i, g in enumerate(gt_ids)}
    pred_idx = {p: j for j, p in enumerate(pred_ids)}

    match_counts = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
    for (_, g, _), (_, _, p) in zip(gt_sequence, pred_sequence):
        match_counts[gt_idx[g], pred_idx[p]] += 1

    r_ind, c_ind = linear_sum_assignment(-match_counts)
    idtp = int(sum(match_counts[r, c] for r, c in zip(r_ind, c_ind)))
    total_gt = len(gt_sequence)
    total_pred = len(pred_sequence)
    idp = idtp / max(1, total_pred)
    idr = idtp / max(1, total_gt)
    idf1 = (2.0 * idtp) / max(1, total_gt + total_pred)


    last_pred_for_gt = {}
    idsw = 0
    for _, g, p in pred_sequence_with_gt(gt_sequence, pred_sequence):
        if g in last_pred_for_gt and last_pred_for_gt[g] != p:
            idsw += 1
        last_pred_for_gt[g] = p

    return {
        "IDF1": idf1 * 100.0,
        "IDP": idp * 100.0,
        "IDR": idr * 100.0,
        "IDSW": idsw,
        "UniquePredIDs": len(pred_ids),
        "UniqueGTIDs": len(gt_ids),
    }


def pred_sequence_with_gt(gt_seq, pred_seq):
    for (f, g, _), (_, _, p) in zip(gt_seq, pred_seq):
        yield (f, g, p)


def run_mtmct_tied_person_eval(dataset):
    """
    Xây dựng kịch bản đánh giá MTMCT + 'Tied Person' từ ảnh thật (Person 1, Person 2, và Unseen Person 3):
    - Giai đoạn 1 (0-12s): Người 1 đi Cam_1 -> Cam_2 -> Cam_3.
    - Giai đoạn 2 (13-22s): Người lạ ngoài dataset (Person 3) đi Cam_1 -> Cam_2 và ĐỨNG CHỒNG LẤN ('Tied Person')
      cùng Người 1 tại Cam_2 (hộp bao chồng IoU > 0.30, ảnh crop bị che khuất 45%).
    - Giai đoạn 3 (23-35s): Hai người tách nhau ra; Người 2 đi vào Cam_1 -> Cam_2; Người 1 & Người 3 quay về Cam_1.
    """
    if not all(k in dataset and len(dataset[k]) >= 10 for k in ("1", "2", "3")):
        return []

    events = []

    t = 0.0

    for k in range(6):
        events.append((t, "Cam_1", [("1", 101, dataset["1"][k], (50, 40, 200, 320))]))
        t += 0.2
    t += 1.0
    for k in range(6, 12):
        events.append((t, "Cam_2", [("1", 201, dataset["1"][k], (120, 40, 260, 320))]))
        t += 0.2
    t += 1.0
    for k in range(12, 16):
        events.append((t, "Cam_3", [("1", 301, dataset["1"][k], (150, 40, 290, 320))]))
        t += 0.2


    t += 1.0
    for k in range(6):
        events.append((t, "Cam_1", [("3", 102, dataset["3"][k], (60, 40, 210, 320))]))
        t += 0.2
    t += 1.0

    for k in range(6):
        occ_crop_1 = make_occluded_crop(dataset["1"][16 + k], dataset["3"][6 + k], alpha_area=0.45)
        occ_crop_3 = make_occluded_crop(dataset["3"][6 + k], dataset["1"][16 + k], alpha_area=0.35)
        events.append((t, "Cam_2", [
            ("3", 202, occ_crop_3, (140, 40, 280, 320)),
            ("1", 203, occ_crop_1, (190, 40, 330, 320)),
        ]))
        t += 0.2


    t += 1.2
    for k in range(6):
        events.append((t, "Cam_1", [
            ("1", 103, dataset["1"][22 + k], (50, 40, 200, 320)),
            ("2", 104, dataset["2"][k], (280, 40, 420, 320)),
        ]))
        events.append((t, "Cam_3", [
            ("3", 302, dataset["3"][12 + k], (160, 40, 300, 320)),
        ]))
        t += 0.2
    t += 1.0
    for k in range(6, 12):
        events.append((t, "Cam_2", [
            ("2", 204, dataset["2"][k], (140, 40, 280, 320)),
        ]))
        t += 0.2

    configs = [
        ("1. Baseline (No ReID / Local ID)", "none", 1.1, False, False),
        ("2. Custom 2-ID + Greedy (Old, th=0.25)", "custom", 0.25, True, False),
        ("3. ONNX + Topology + Hungarian (th=0.45)", "onnx", 0.45, True, True),
        ("4. Hybrid + Topology + Hung + OccEMA (th=0.45)", "hybrid", 0.45, True, True),
    ]

    summary_rows = []
    for label, backend, thresh, use_topo, use_batch in configs:
        gt_seq = []
        pred_seq = []
        if backend == "none":

            seen_keys = {}
            nxt = 1
            for f_i, (ts, cam_id, dets) in enumerate(events):
                for gt_id, l_id, _, _ in dets:
                    k = (cam_id, l_id)
                    if k not in seen_keys:
                        seen_keys[k] = nxt
                        nxt += 1
                    gt_seq.append((f_i, gt_id, gt_id))
                    pred_seq.append((f_i, gt_id, seen_keys[k]))
            occl_freezes = 0
        else:
            mp = "custom_reid_net.pth" if backend in ("custom", "hybrid") else "yolo26n-reid.onnx"
            mgr = GlobalIdentityManager(
                reid_backend=backend,
                reid_model_path=resolve_model_path(mp),
                similarity_thresh=thresh,
                use_topology=use_topo,
            )
            for f_i, (ts, cam_id, dets) in enumerate(events):
                if use_batch:
                    batch_in = [{"local_track_id": l_id, "crop_bgr": crp, "box": bx} for _, l_id, crp, bx in dets]
                    res = mgr.match_batch(cam_id, batch_in, current_time=ts)
                    for (gt_id, _, _, _), (pgid, _, _, _) in zip(dets, res):
                        gt_seq.append((f_i, gt_id, gt_id))
                        pred_seq.append((f_i, gt_id, pgid))
                else:
                    for gt_id, l_id, crp, bx in dets:
                        pgid, _, _, _ = mgr.match_or_create(cam_id, l_id, crp, bx, current_time=ts)
                        gt_seq.append((f_i, gt_id, gt_id))
                        pred_seq.append((f_i, gt_id, pgid))
            occl_freezes = mgr.occluded_freezes

        metrics = compute_idf1_metrics(gt_seq, pred_seq)
        metrics["name"] = label
        metrics["OccFreezes"] = occl_freezes
        summary_rows.append(metrics)

    return summary_rows


def run_benchmark():
    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("=" * 75)
    print("CHƯƠNG TRÌNH ĐO LƯỜNG VÀ ĐÁNH GIÁ ĐỊNH LƯỢNG (BENCHMARK + MTMCT EVAL)")
    print(f"Thiết bị: {device_name} (device={device})")
    print("=" * 75)


    dummy_crop = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
    reid_latencies = {}
    for bk, mp in [("onnx", "yolo26n-reid.onnx"), ("custom", "custom_reid_net.pth"), ("hybrid", "custom_reid_net.pth")]:
        ext = ReIDExtractor(backend=bk, model_path=resolve_model_path(mp))
        times = []
        for _ in range(35):
            t0 = time.perf_counter()
            _ = ext.extract_crop_feature(dummy_crop)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)
        reid_latencies[bk] = float(np.mean(times[5:]))


    topology = CameraTopology()
    topo_times = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = topology.is_transition_valid("Cam_1", "Cam_2", 5.0)
        t1 = time.perf_counter()
        topo_times.append((t1 - t0) * 1000)
    avg_topo_ms = float(np.mean(topo_times))


    model_benchmarks = {}
    for m_label, m_file in [("YOLOv8n (Nano)", "yolov8n.pt"), ("YOLOv8s (Small)", "yolov8s.pt")]:
        resolved_w = resolve_model_path(m_file)
        if not os.path.exists(resolved_w):
            continue
        model = YOLO(resolved_w)
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        for _ in range(3):
            _ = model.predict(dummy_frame, device=device, verbose=False)
        times = []
        for _ in range(25):
            t0 = time.perf_counter()
            _ = model.predict(dummy_frame, device=device, verbose=False)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)
        avg_infer_ms = float(np.mean(times))
        model_benchmarks[m_label] = {"latency_ms": avg_infer_ms, "fps": 1000.0 / avg_infer_ms}

    print("\n" + "=" * 75)
    print("PHẦN A: KẾT QUẢ HIỆU NĂNG PHẦN CỨNG (LATENCY & FPS)")
    print("=" * 75)
    for bk, ms in reid_latencies.items():
        print(f" - ReID ({bk:<6}): {ms:6.2f} ms / crop ({1000.0/ms:6.1f} crop/s)")
    print(f" - Topology Graph (NetworkX): {avg_topo_ms:.4f} ms / query")
    for m_label, stats in model_benchmarks.items():
        print(f" - {m_label:<22}: {stats['latency_ms']:6.2f} ms ({stats['fps']:5.1f} FPS)")


    dataset = load_real_crop_dataset("outputs/crops")
    if dataset:
        print("\n" + "=" * 75)
        print("PHẦN B: ĐÁNH GIÁ PHÂN TÁCH DỮ LIỆU ĐÃ TRAIN VS NGOÀI DATASET (UNSEEN ID 3)")
        print(f"Tổng số ảnh crop thực tế: {sum(len(v) for v in dataset.values())} ảnh từ {len(dataset)} IDs {list(dataset.keys())}")
        print("=" * 75)
        sep_rows = [
            evaluate_unseen_separation(dataset, "custom", "custom_reid_net.pth", 0.25),
            evaluate_unseen_separation(dataset, "custom", "custom_reid_net.pth", 0.50),
            evaluate_unseen_separation(dataset, "onnx", "yolo26n-reid.onnx", 0.45),
            evaluate_unseen_separation(dataset, "hybrid", "custom_reid_net.pth", 0.45),
        ]
        print(f"{'Backend':<8} | {'Thresh':<6} | {'Same-ID':<7} | {'Unseen-Diff':<11} | {'Margin':<7} | {'TAR':<6} | {'FMR(Unseen)'}")
        print("-" * 75)
        for r in sep_rows:
            print(f"{r['backend']:<8} | {r['thresh']:<6.2f} | {r['same_mean']:<7.3f} | {r['unseen_diff_mean']:<11.3f} | {r['margin_unseen']:<7.3f} | {r['tar']:5.1f}% | {r['fmr_unseen']:6.1f}%")


        print("\n" + "=" * 75)
        print("PHẦN C: ĐÁNH GIÁ CHUỖI MTMCT 3 CAMERA + TIED PERSON (CHỒNG LẤN 45%)")
        print("=" * 75)
        mtmct_rows = run_mtmct_tied_person_eval(dataset)
        print(f"{'Phương án':<46} | {'IDF1':<6} | {'IDP':<6} | {'IDR':<6} | {'IDSW':<4} | {'IDs':<4} | {'OccFrz'}")
        print("-" * 92)
        for m in mtmct_rows:
            print(f"{m['name']:<46} | {m['IDF1']:5.1f}% | {m['IDP']:5.1f}% | {m['IDR']:5.1f}% | {m['IDSW']:<4d} | {m['UniquePredIDs']:<4d} | {m['OccFreezes']}")
    else:
        print("\n[!] Không tìm thấy thư mục outputs/crops để chạy đánh giá định lượng.")


if __name__ == "__main__":
    run_benchmark()
