"""
Script Huấn luyện / Fine-tune Customized ReID Model với Metric Learning (Triplet Loss + BNNeck).
Đáp ứng yêu cầu 'customized model' và 'metric learning' trong đề bài BTL DIP.

Huấn luyện trực tiếp trên các ảnh crop đã thu thập trong outputs/crops/
hoặc bất kỳ bộ dataset ReID nào (Market-1501, Duke, dữ liệu tự thu thập).
"""

import os
import sys
import glob
import time


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from src.reid.custom_reid_net import CustomReIDNet, TripletLoss


class CropReIDDataset(Dataset):
    """Dataset đọc các folder ảnh crop theo person_id: outputs/crops/<track_id>/*.jpg"""
    def __init__(self, root_dir="outputs/crops", transform=None):
        self.samples = []
        self.transform = transform

        person_dirs = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.label_map = {d: idx for idx, d in enumerate(person_dirs)}

        for p_dir in person_dirs:
            p_path = os.path.join(root_dir, p_dir)
            images = glob.glob(os.path.join(p_path, "*.jpg"))
            for img_p in images:
                self.samples.append((img_p, self.label_map[p_dir]))

        print(f"[*] Đã tải {len(self.samples)} ảnh từ {len(person_dirs)} danh tính (classes).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((256, 128, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 65)
    print(f"[*] HUẤN LUYỆN CUSTOMIZED REID MODEL VỚI METRIC LEARNING")
    print(f"[*] Thiết bị: {device}")
    print("=" * 65)

    data_dir = "outputs/crops"
    if not os.path.exists(data_dir) or len(os.listdir(data_dir)) == 0:
        print(f"[!] Không tìm thấy dữ liệu trong {data_dir}. Hãy chạy localv.py hoặc live_cam.py trước để có ảnh crop.")
        return


    train_transform = T.Compose([
        T.ToPILImage(),
        T.Resize((256, 128)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.4, scale=(0.05, 0.25), ratio=(0.3, 3.3), value="random")
    ])

    full_dataset = CropReIDDataset(root_dir=data_dir, transform=train_transform)
    num_classes = max(1, len(full_dataset.label_map))


    indices_by_cls = {}
    for idx, lbl in enumerate(full_dataset.labels):
        indices_by_cls.setdefault(lbl, []).append(idx)
    train_idx, val_idx = [], []
    for lbl, idxs in indices_by_cls.items():
        if len(idxs) >= 5:
            split_pt = max(1, int(0.8 * len(idxs)))
            train_idx.extend(idxs[:split_pt])
            val_idx.extend(idxs[split_pt:])
        else:
            train_idx.extend(idxs)

    train_subset = torch.utils.data.Subset(full_dataset, train_idx)
    val_subset = torch.utils.data.Subset(full_dataset, val_idx) if val_idx else None
    dataloader = DataLoader(train_subset, batch_size=min(8, len(train_subset)), shuffle=True, drop_last=False)
    print(f"[*] Dataset: {num_classes} IDs | Train={len(train_idx)} ảnh | Val={len(val_idx)} ảnh")


    model = CustomReIDNet(embedding_dim=512, num_classes=num_classes, pretrained=True).to(device)
    if num_classes < 10:


        for name, param in model.features.named_parameters():
            block_idx = int(name.split(".")[0]) if name.split(".")[0].isdigit() else 99
            if block_idx < 8:
                param.requires_grad_(False)
        print("[*] Phat hien it lop (num_classes < 10): Da dong bang Backbone blocks 0-7 chong Overfitting.")

    model.train()

    criterion_id = nn.CrossEntropyLoss()
    criterion_triplet = TripletLoss(margin=0.3)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=0.0003, weight_decay=5e-4)

    epochs = 5
    val_loader = (
        DataLoader(val_subset, batch_size=min(8, len(val_subset)), shuffle=False)
        if val_subset is not None
        else None
    )
    print(f"\n[*] Bắt đầu huấn luyện {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            feat_norm, cls_score = model(imgs)

            loss_id = criterion_id(cls_score, labels)

            loss_triplet = criterion_triplet(feat_norm, labels) if len(torch.unique(labels)) > 1 else torch.tensor(0.0, device=device)

            loss = loss_id + loss_triplet
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_l = total_loss / max(1, len(dataloader))
        val_msg = ""
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for v_imgs, v_labels in val_loader:
                    v_imgs, v_labels = v_imgs.to(device), v_labels.to(device)
                    if len(torch.unique(v_labels)) > 1:
                        v_feat = model(v_imgs)
                        val_loss += criterion_triplet(v_feat, v_labels).item()
            val_msg = f" | Val Triplet: {val_loss / max(1, len(val_loader)):.4f}"
        print(f"  Epoch [{epoch+1}/{epochs}] - Train Loss: {avg_l:.4f}{val_msg}")


    save_path = "custom_reid_net.pth"
    torch.save(model.state_dict(), save_path)
    print("=" * 65)
    print(f"[*] HUẤN LUYỆN HOÀN TẤT! Đã lưu model tại: {save_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
