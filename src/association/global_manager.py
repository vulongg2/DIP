\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\


import time
import numpy as np
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

try:
    from src.topology.camera_graph import CameraTopology
    from src.reid.reid_extractor import ReIDExtractor
except ImportError:
    from ..topology.camera_graph import CameraTopology
    from ..reid.reid_extractor import ReIDExtractor


class GlobalIdentity:
\
\

    def __init__(self, global_id, feature, initial_cam, timestamp, color=None, initial_local_id=None):
        self.global_id = global_id
        self.feature = feature
        self.last_cam = initial_cam
        self.last_local_id = initial_local_id
        self.last_seen_time = timestamp
        self.first_seen_time = timestamp
        self.total_detections = 1
        self.color = color or self._generate_color(global_id)


        self.trajectory = []

    def update_feature(self, new_feature, alpha=0.85):
\
\
\
\
\
\

        if new_feature is None:
            return
        updated = alpha * self.feature + (1.0 - alpha) * new_feature

        norm = np.linalg.norm(updated)
        if norm > 1e-8:
            self.feature = updated / norm

    def add_trajectory_point(self, cam_id, box, timestamp, local_track_id=None):

        x1, y1, x2, y2 = box
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        self.trajectory.append({
            "timestamp": timestamp,
            "cam_id": cam_id,
            "box": (x1, y1, x2, y2),
            "center": center,
        })
        self.last_cam = cam_id
        if local_track_id is not None:
            self.last_local_id = local_track_id
        self.last_seen_time = timestamp
        self.total_detections += 1

    @staticmethod
    def _generate_color(idx):

        colors = [
            (0, 255, 0),
            (255, 128, 0),
            (0, 200, 255),
            (255, 0, 128),
            (128, 0, 255),
            (0, 255, 255),
            (255, 255, 0),
            (0, 128, 255),
        ]
        return colors[(idx - 1) % len(colors)]


class GlobalIdentityManager:
\
\

    def __init__(self, reid_backend="custom", reid_model_path="custom_reid_net.pth", similarity_thresh=0.65, use_topology=True):

        self.extractor = ReIDExtractor(backend=reid_backend, model_path=reid_model_path)

        self.topology = CameraTopology() if use_topology else None

        self.similarity_thresh = similarity_thresh


        self.gallery = {}
        self.next_global_id = 1


        self.local_to_global = {}


        self.event_log = []

        self.occluded_freezes = 0

    def reset(self):

        self.gallery.clear()
        self.local_to_global.clear()
        self.event_log.clear()
        self.next_global_id = 1
        self.occluded_freezes = 0

    @staticmethod
    def _is_box_occluded(box, sibling_boxes, iou_thresh=0.15, overlap_thresh=0.25):
\
\
\
\

        if not sibling_boxes or box is None:
            return False
        ax1, ay1, ax2, ay2 = box
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        for sb in sibling_boxes:
            if sb is None or tuple(sb) == tuple(box):
                continue
            bx1, by1, bx2, by2 = sb
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = (ix2 - ix1) * (iy2 - iy1)
            area_b = max(1, (bx2 - bx1) * (by2 - by1))
            iou = inter / float(area_a + area_b - inter)
            overlap_self = inter / float(area_a)
            if iou > iou_thresh or overlap_self > overlap_thresh:
                return True
        return False

    def _is_candidate_eligible(self, gid, identity, cam_id, local_track_id, current_time):

        time_delta = current_time - identity.last_seen_time

        if identity.total_detections < 4 and time_delta > 3.0:
            return False

        if identity.last_cam == cam_id and time_delta < 1.5:
            if identity.last_local_id != local_track_id:
                return False

        if self.topology is not None:
            if not self.topology.is_transition_valid(identity.last_cam, cam_id, time_delta):
                return False
        return True

    def _find_best_candidate(self, feat, cam_id, local_track_id, current_time, exclude_gid=None):

        best_gid = None
        best_sim = -1.0
        if feat is None or len(self.gallery) == 0:
            return best_gid, best_sim

        for gid, identity in self.gallery.items():
            if exclude_gid is not None and gid == exclude_gid:
                continue
            if not self._is_candidate_eligible(gid, identity, cam_id, local_track_id, current_time):
                continue
            sim = self.extractor.cosine_similarity(feat, identity.feature)
            if sim > best_sim:
                best_sim = sim
                best_gid = gid

        return best_gid, best_sim

    def _assign_existing(self, gid, key, cam_id, local_track_id, feat, box, current_time, sim, is_occluded=False):
        identity = self.gallery[gid]
        if not is_occluded:
            identity.update_feature(feat, alpha=0.80)
        else:
            self.occluded_freezes += 1
        identity.add_trajectory_point(cam_id, box, current_time, local_track_id=local_track_id)
        self.local_to_global[key] = gid
        self.event_log.append({
            "time": current_time,
            "event": "REID_MATCH",
            "global_id": gid,
            "cam_id": cam_id,
            "local_track_id": local_track_id,
            "similarity": sim
        })
        return gid, identity.color, False, sim

    def _register_new(self, key, cam_id, local_track_id, feat, box, current_time, best_sim):
        gid = self.next_global_id
        self.next_global_id += 1
        if feat is None:
            dim = getattr(self.extractor, "feature_dim", 512)
            feat = np.random.randn(dim).astype(np.float32)
            feat /= np.linalg.norm(feat)

        new_identity = GlobalIdentity(
            global_id=gid,
            feature=feat,
            initial_cam=cam_id,
            timestamp=current_time,
            initial_local_id=local_track_id
        )
        new_identity.add_trajectory_point(cam_id, box, current_time, local_track_id=local_track_id)
        self.gallery[gid] = new_identity
        self.local_to_global[key] = gid
        self.event_log.append({
            "time": current_time,
            "event": "NEW_GLOBAL_ID",
            "global_id": gid,
            "cam_id": cam_id,
            "local_track_id": local_track_id,
            "similarity": best_sim
        })
        return gid, new_identity.color, True, best_sim

    def _update_mapped_track(self, key, cam_id, local_track_id, crop_bgr, box, current_time, is_occluded=False):
        gid = self.local_to_global[key]
        identity = self.gallery[gid]
        identity.add_trajectory_point(cam_id, box, current_time, local_track_id=local_track_id)

        if is_occluded:

            self.occluded_freezes += 1
            return gid, identity.color, False, 1.0


        if identity.total_detections in (5, 10) and len(self.gallery) > 1:
            feat_check = self.extractor.extract_crop_feature(crop_bgr)
            if feat_check is not None:
                cand_gid, cand_sim = self._find_best_candidate(
                    feat_check, cam_id, local_track_id, current_time, exclude_gid=gid
                )
                merge_thresh = max(self.similarity_thresh + 0.12, 0.40)
                if cand_gid is not None and cand_gid < gid and cand_sim >= merge_thresh:
                    target_ident = self.gallery[cand_gid]
                    target_ident.update_feature(feat_check, alpha=0.80)
                    target_ident.add_trajectory_point(cam_id, box, current_time, local_track_id=local_track_id)
                    self.local_to_global[key] = cand_gid
                    if gid not in self.local_to_global.values():
                        self.gallery.pop(gid, None)
                    self.event_log.append({
                        "time": current_time,
                        "event": "REID_MATCH",
                        "global_id": cand_gid,
                        "cam_id": cam_id,
                        "local_track_id": local_track_id,
                        "similarity": cand_sim
                    })
                    print(f"[*] {cam_id} Track_{local_track_id}: Tu hieu chinh ID {gid} -> Global ID {cand_gid} (Sim={cand_sim:.2f})")
                    return cand_gid, target_ident.color, False, cand_sim
                identity.update_feature(feat_check, alpha=0.80)
        elif identity.total_detections % 15 == 0:
            feat = self.extractor.extract_crop_feature(crop_bgr)
            if feat is not None:
                identity.update_feature(feat, alpha=0.90)

        return gid, identity.color, False, 1.0

    def match_or_create(self, cam_id, local_track_id, crop_bgr, box, current_time=None, sibling_boxes=None):
\
\
\

        if current_time is None:
            current_time = time.time()

        key = (cam_id, local_track_id)
        is_occluded = self._is_box_occluded(box, sibling_boxes)

        if key in self.local_to_global:
            return self._update_mapped_track(key, cam_id, local_track_id, crop_bgr, box, current_time, is_occluded=is_occluded)

        feat = self.extractor.extract_crop_feature(crop_bgr)
        best_gid, best_sim = self._find_best_candidate(feat, cam_id, local_track_id, current_time)

        if best_gid is not None:
            print(f"[*] {cam_id} Track_{local_track_id}: So khop voi Global ID {best_gid} dat Sim={best_sim:.2f} (Nguong: {self.similarity_thresh:.2f})")
        else:
            print(f"[*] {cam_id} Track_{local_track_id}: Khong co ung vien hop le (Gallery co {len(self.gallery)} IDs)")

        if best_gid is not None and best_sim >= self.similarity_thresh:
            return self._assign_existing(key[1] if False else best_gid, key, cam_id, local_track_id, feat, box, current_time, best_sim, is_occluded=is_occluded)
        return self._register_new(key, cam_id, local_track_id, feat, box, current_time, best_sim)

    def match_batch(self, cam_id, detections, current_time=None):
\
\
\
\
\
\
\

        if current_time is None:
            current_time = time.time()
        if not detections:
            return []

        all_boxes = [d["box"] for d in detections]
        results = [None] * len(detections)
        unmapped_indices = []


        for idx, det in enumerate(detections):
            tid = det["local_track_id"]
            box = det["box"]
            crop = det["crop_bgr"]
            siblings = [b for j, b in enumerate(all_boxes) if j != idx]
            is_occ = self._is_box_occluded(box, siblings)
            key = (cam_id, tid)
            if key in self.local_to_global:
                results[idx] = self._update_mapped_track(key, cam_id, tid, crop, box, current_time, is_occluded=is_occ)
            else:
                unmapped_indices.append((idx, is_occ))

        if not unmapped_indices:
            return results


        cand_gids = list(self.gallery.keys())
        unmapped_feats = [self.extractor.extract_crop_feature(detections[idx]["crop_bgr"]) for idx, _ in unmapped_indices]

        assigned_map = {}
        if cand_gids and linear_sum_assignment is not None:
            M = len(unmapped_indices)
            N = len(cand_gids)
            cost_matrix = np.full((M, N), 1e6, dtype=np.float64)
            sim_matrix = np.full((M, N), -1.0, dtype=np.float64)

            for r, (det_idx, _) in enumerate(unmapped_indices):
                feat = unmapped_feats[r]
                tid = detections[det_idx]["local_track_id"]
                if feat is None:
                    continue
                for c, gid in enumerate(cand_gids):
                    identity = self.gallery[gid]
                    if not self._is_candidate_eligible(gid, identity, cam_id, tid, current_time):
                        continue
                    sim = self.extractor.cosine_similarity(feat, identity.feature)
                    sim_matrix[r, c] = sim
                    if sim >= self.similarity_thresh:
                        cost_matrix[r, c] = 1.0 - sim

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 1e5 and sim_matrix[r, c] >= self.similarity_thresh:
                    assigned_map[r] = (cand_gids[c], float(sim_matrix[r, c]))


        for r, (det_idx, is_occ) in enumerate(unmapped_indices):
            det = detections[det_idx]
            tid = det["local_track_id"]
            box = det["box"]
            feat = unmapped_feats[r]
            key = (cam_id, tid)

            if r in assigned_map:
                gid, sim = assigned_map[r]
                results[det_idx] = self._assign_existing(gid, key, cam_id, tid, feat, box, current_time, sim, is_occluded=is_occ)
            elif linear_sum_assignment is None:
                best_gid, best_sim = self._find_best_candidate(feat, cam_id, tid, current_time)
                if best_gid is not None and best_sim >= self.similarity_thresh:
                    results[det_idx] = self._assign_existing(best_gid, key, cam_id, tid, feat, box, current_time, best_sim, is_occluded=is_occ)
                else:
                    results[det_idx] = self._register_new(key, cam_id, tid, feat, box, current_time, best_sim)
            else:
                best_gid, best_sim = self._find_best_candidate(feat, cam_id, tid, current_time)
                results[det_idx] = self._register_new(key, cam_id, tid, feat, box, current_time, best_sim)

        return results

    def get_active_identities(self, timeout_sec=30.0):

        current_time = time.time()
        active = {}
        for gid, identity in self.gallery.items():
            if (current_time - identity.last_seen_time) <= timeout_sec:
                active[gid] = identity
        return active
