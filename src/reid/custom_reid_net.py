"""
Customized Person Re-Identification Neural Network with Metric Learning (Module 4).
Đáp ứng trực tiếp yêu cầu 'customized model' và 'metric learning' của đề bài BTL DIP.

Kiến trúc mạng 5 tầng:
1. Backbone: MobileNetV3-Small Feature Extractor (Nhẹ, tối ưu cho thời gian thực > 50 FPS).
2. Global Average Pooling (GAP): Nén không gian Feature Map [B, 576, 8, 4] xuống [B, 576, 1, 1].
3. BNNeck (Batch Normalization Neck): Tách biệt không gian đặc trưng cho Metric Loss và ID Loss.
4. Metric Learning Projection: Chiếu lên mặt cầu đơn vị 512 chiều (L2-normalized, ||f||_2 = 1.0).
5. Hard-Mining Triplet Loss + Cross-Entropy Loss: Kéo gần ảnh cùng người, đẩy xa ảnh khác người.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class MetricLearningHead(nn.Module):
    """
    Cổ chai BNNeck (Batch Normalization Neck) chuẩn cho bài toán Person ReID:
    - Tắt hệ số tự do bias (bias=False) ở cả lớp Linear và BatchNorm để ép các siêu phẳng
      phân lớp đi qua gốc tọa độ O, giúp tối ưu hóa góc cos(θ) trên mặt cầu đơn vị L2.
    """
    def __init__(self, in_features, embedding_dim=512, num_classes=None):
        super().__init__()

        self.fc = nn.Linear(in_features, embedding_dim, bias=False)


        self.bn = nn.BatchNorm1d(embedding_dim)
        self.bn.bias.requires_grad_(False)


        if num_classes is not None and num_classes > 0:
            self.classifier = nn.Linear(embedding_dim, num_classes, bias=False)
        else:
            self.classifier = None

    def forward(self, x):

        feat = self.fc(x)
        feat_norm = self.bn(feat)


        if self.training and self.classifier is not None:
            cls_score = self.classifier(feat_norm)
            return feat_norm, cls_score


        return F.normalize(feat_norm, p=2, dim=1)


class CustomReIDNet(nn.Module):
    """
    Mạng nơ-ron sâu ReID tùy biến (Customized Model) cho hệ thống theo dõi liên camera trong nhà.
    - Input: Tensor ảnh người chuẩn hóa kích thước [Batch, 3, 256, 128] (Cao 256, Rộng 128).
    - Output: Vector đặc trưng 512 chiều chuẩn hóa L2 [Batch, 512].
    """
    def __init__(self, embedding_dim=512, num_classes=0, pretrained=True):
        super().__init__()

        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        self.features = backbone.features

        in_channels = 576


        self.gap = nn.AdaptiveAvgPool2d((1, 1))


        self.head = MetricLearningHead(in_channels, embedding_dim=embedding_dim, num_classes=num_classes)

    def forward(self, x):

        feat_map = self.features(x)
        pooled = self.gap(feat_map)
        flattened = torch.flatten(pooled, 1)
        return self.head(flattened)


class TripletLoss(nn.Module):
    """
    Hàm mất mát Hard-Mining Triplet Loss chuẩn cho Metric Learning trong Person Re-Identification.
    Công thức toán học:
        L = max( d(Anchor, Hard_Positive) - d(Anchor, Hard_Negative) + margin, 0 )
    Mục tiêu:
        - Kéo khoảng cách giữa các ảnh của CÙNG 1 NGƯỜI (d_ap) lại gần bằng 0.
        - Đẩy khoảng cách giữa các ảnh của 2 NGƯỜI KHÁC NHAU (d_an) ra xa nhau ít nhất một đoạn bằng margin (0.3).
    """
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs, targets):
        """
        - inputs: Batch các vector đặc trưng [N, 512].
        - targets: Nhãn ID thật của từng ảnh trong batch [N].
        """
        n = inputs.size(0)


        dist = torch.pow(inputs, 2).sum(dim=1, keepdim=True).expand(n, n)
        dist = dist + dist.t()
        dist.addmm_(inputs, inputs.t(), beta=1, alpha=-2)
        dist = dist.clamp(min=1e-12).sqrt()


        mask = targets.expand(n, n).eq(targets.expand(n, n).t())
        dist_ap, dist_an = [], []
        for i in range(n):

            dist_ap.append(dist[i][mask[i]].max().unsqueeze(0))

            dist_an.append(dist[i][mask[i] == 0].min().unsqueeze(0))
        dist_ap = torch.cat(dist_ap)
        dist_an = torch.cat(dist_an)


        y = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, y)
        return loss
