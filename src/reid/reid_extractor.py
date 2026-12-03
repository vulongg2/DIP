\
\
\
\
\
\
\


import os
import cv2
import numpy as np
import torch
import torchvision.transforms as T
import onnxruntime as ort

from .custom_reid_net import CustomReIDNet


def resolve_model_path(filename):
\
\
\

    candidates = [
        filename,
        os.path.join("models", filename),
        os.path.join("models", "checkpoints", filename),
        os.path.join(os.path.dirname(__file__), "..", "..", filename),
        os.path.join(os.path.dirname(__file__), "..", "..", "models", filename),
        os.path.join(os.path.dirname(__file__), "..", "..", "models", "checkpoints", filename),
    ]
    for p in candidates:
        abs_p = os.path.abspath(p)
        if os.path.exists(abs_p):
            try:
                if os.path.getsize(abs_p) < 10240:
                    print(f"[!] Bo qua file Git LFS pointer (<10KB): {abs_p}")
                    continue
            except OSError:
                pass
            return abs_p
    return filename


class ReIDExtractor:
    def __init__(self, backend="onnx", model_path="yolo26n-reid.onnx", device=None):
\
\
\
\
\
\
\

        self.backend = backend
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._clahe_strip = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self.model = None
        self.ort_session = None

        if self.backend in ("custom", "hybrid"):
            self._init_custom(model_path if model_path.endswith(".pth") else "custom_reid_net.pth")
        if self.backend in ("onnx", "hybrid"):
            try:
                self._init_onnx(model_path if model_path.endswith(".onnx") else "yolo26n-reid.onnx")
            except FileNotFoundError:
                if self.backend == "onnx":
                    raise
                print("[!] Khong tim thay ONNX, hybrid chi dung CustomReIDNet + DIP Spatial Root-HSV.")

        if self.backend == "hybrid":
            self.feature_dim = (512 if self.model is not None else 0) + (512 if self.ort_session is not None else 0) + 240
        else:
            self.feature_dim = 512

    def _init_custom(self, pth_name):
        print(f"[*] Khoi tao Customized ReID Model (Metric Learning + BNNeck) tren {self.device}...")
        self.model = CustomReIDNet(embedding_dim=512, pretrained=True).to(self.device)
        resolved_ckpt = resolve_model_path(pth_name)
        if os.path.exists(resolved_ckpt) and os.path.getsize(resolved_ckpt) >= 10240:
            try:
                state_dict = torch.load(resolved_ckpt, map_location=self.device)
                self.model.load_state_dict(state_dict, strict=False)
                print(f"[*] Nap thanh cong trong so customized weights tu {resolved_ckpt}!")
            except Exception as e:
                print(f"[!] Chu y: Dung weights ImageNet mac dinh do khong nap duoc {resolved_ckpt}: {e}")
        else:
            print("[*] Khoi tao CustomReIDNet voi trong so ImageNet Pretrained (san sang hoat dong).")

        self.model.eval()
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _init_onnx(self, onnx_name):
        resolved_onnx = resolve_model_path(onnx_name)
        if not os.path.exists(resolved_onnx) or os.path.getsize(resolved_onnx) < 10240:
            raise FileNotFoundError(f"Khong tim thay model ReID ONNX hop le: {resolved_onnx}")
        available_providers = ort.get_available_providers()
        providers = [p for p in ['CUDAExecutionProvider', 'CPUExecutionProvider'] if p in available_providers]
        if not providers:
            providers = ['CPUExecutionProvider']
        self.ort_session = ort.InferenceSession(resolved_onnx, providers=providers)
        self.input_name = self.ort_session.get_inputs()[0].name
        self.output_name = self.ort_session.get_outputs()[0].name
        print(f"[*] Nap thanh cong ReID ONNX Model tu {resolved_onnx} (Provider: {self.ort_session.get_providers()[0]})")

    @staticmethod
    def _l2_normalize(vec):
        norm = np.linalg.norm(vec)
        return (vec / norm) if norm > 1e-8 else vec

    def _extract_custom(self, crop_bgr):
        try:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            tensor = self.transform(rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat_np = self.model(tensor).cpu().squeeze(0).numpy()
            return self._l2_normalize(feat_np)
        except Exception as e:
            print(f"[!] Loi trich xuat feature (Custom): {e}")
            return None

    def _extract_onnx(self, crop_bgr):
        try:
            resized = cv2.resize(crop_bgr, (128, 256))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (rgb - mean) / std
            blob = np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            out = self.ort_session.run([self.output_name], {self.input_name: blob})[0][0]
            return self._l2_normalize(out)
        except Exception as e:
            print(f"[!] Loi trich xuat feature (ONNX): {e}")
            return None

    def _extract_dip_color_strips(self, crop_bgr):
\
\
\
\
\

        img = cv2.resize(crop_bgr, (64, 128))
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe_strip.apply(l)
        enh = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(enh, cv2.COLOR_BGR2HSV)
        strips = [hsv[22:50, 16:48], hsv[50:80, 16:48], hsv[80:114, 16:48]]
        hists = []
        for st in strips:
            hs = cv2.calcHist([st], [0, 1], None, [12, 6], [0, 180, 0, 256]).flatten()
            v = cv2.calcHist([st], [2], None, [8], [0, 256]).flatten()
            h = np.concatenate([hs / (hs.sum() + 1e-8), 0.5 * v / (v.sum() + 1e-8)])
            hists.append(np.sqrt(np.maximum(h, 0.0)))
        return self._l2_normalize(np.concatenate(hists).astype(np.float32))

    def extract_crop_feature(self, crop_bgr):
\
\
\

        if crop_bgr is None or crop_bgr.size == 0:
            return None

        try:
            lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            cl = self._clahe.apply(l)
            crop_bgr = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
        except Exception:
            pass

        if self.backend == "custom":
            return self._extract_custom(crop_bgr)
        elif self.backend == "onnx":
            return self._extract_onnx(crop_bgr)
        else:

            parts = []
            f_c = self._extract_custom(crop_bgr) if self.model is not None else None
            f_o = self._extract_onnx(crop_bgr) if self.ort_session is not None else None
            f_d = self._extract_dip_color_strips(crop_bgr)
            if f_c is not None:
                parts.append(0.45 * f_c)
            if f_o is not None:
                parts.append(0.45 * f_o)
            if f_d is not None:
                parts.append(0.35 * f_d)
            if not parts:
                return None
            return self._l2_normalize(np.concatenate(parts).astype(np.float32))

    @staticmethod
    def cosine_similarity(f1, f2):
\
\
\
\
\

        if f1 is None or f2 is None:
            return 0.0
        return float(np.dot(f1, f2))
