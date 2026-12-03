\
\
\


import os
import torch
from ultralytics import YOLO


def resolve_yolo_weights(weights_name="yolov8s.pt"):
\
\
\
\
\
\

    candidates = [
        weights_name,
        os.path.join("models", weights_name),
        os.path.join("models", "checkpoints", weights_name),
        os.path.join(os.path.dirname(__file__), "..", "..", weights_name),
        os.path.join(os.path.dirname(__file__), "..", "..", "models", weights_name),
    ]
    for p in candidates:
        abs_p = os.path.abspath(p)
        if os.path.exists(abs_p):
            try:

                if os.path.getsize(abs_p) < 10240:
                    print(f"[!] Phat hien file Git LFS pointer (<10KB) tai: {abs_p}")
                    print(f"[*] Dang xoa file pointer loi va tu dong tai {os.path.basename(weights_name)} tu Ultralytics...")
                    os.remove(abs_p)
                    continue
            except OSError:
                pass
            return abs_p

    return os.path.basename(weights_name)


class YOLODetector:
    def __init__(self, model_name="yolov8s.pt", conf=0.45, device=None):
\
\
\
\
\

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights_path = resolve_yolo_weights(model_name)
        print(f"[*] Nap mo hinh YOLO Detection tu: {weights_path} (Thiet bi: {self.device})")
        self.model = YOLO(weights_path)
        self.conf = conf

    def detect_and_track(self, frame, tracker_cfg=None):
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

        results = self.model.track(
            source=frame,
            persist=True,
            classes=[0],
            conf=self.conf,
            tracker=tracker_cfg,
            verbose=False,
            device=self.device
        )
        return results[0] if results else None
