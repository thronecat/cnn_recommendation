import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiScaleConvBlock(nn.Module):
    """
    多尺度CNN模块（导师要求：不同大小卷积核并行提取）
    包含膨胀卷积 + 残差连接
    """

    def __init__(self, in_channels, out_channels, kernel_sizes=[2, 3, 4],
                 dilations=[1, 2, 4], dropout=0.2):
        super().__init__()
        self.kernel_sizes = kernel_sizes
        self.dilations = dilations

        # 为每个kernel_size创建独立分支（多尺度）
        self.branches = nn.ModuleList()
        for k in kernel_sizes:
            # 每个分支是一个 ModuleList，存储多个卷积层（对应不同dilation）
            branch_layers = nn.ModuleList()
            for i, dil in enumerate(dilations):
                # 膨胀卷积：扩大感受野不增加参数
                conv = nn.Conv1d(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    kernel_size=k,
                    dilation=dil,
                    padding=(k - 1) * dil // 2,  # 保持长度
                    bias=False
                )
                bn = nn.BatchNorm1d(out_channels)
                # 使用 nn.Sequential 包装 conv 和 bn
                layer = nn.Sequential(conv, bn)
                branch_layers.append(layer)

            self.branches.append(branch_layers)

        # 残差投影（当输入输出维度不匹配时）
        self.residual_proj = nn.Conv1d(in_channels, out_channels, 1) \
            if in_channels != out_channels else None

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.adaptive_pool = nn.AdaptiveAvgPool1d(50)  # 固定输出长度50

    def forward(self, x):
        """
        x: [B, C, L]
        输出: [B, C*len(kernel_sizes), L]  多尺度特征拼接
        """
        batch_size, _, seq_len = x.shape
        multi_scale_features = []

        # 每个分支处理不同尺度
        for branch in self.branches:
            residual = x
            out = x

            # 深层残差堆叠（每个分支多层膨胀卷积）
            for layer in branch:  # layer 是 nn.Sequential(conv, bn)
                out = layer(out)  # 卷积 + BN
                out = self.relu(out)
                out = self.dropout(out)

            # 残差连接
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)

            # 确保尺寸匹配
            if out.shape[-1] != residual.shape[-1]:
                if out.shape[-1] > residual.shape[-1]:
                    out = out[..., :residual.shape[-1]]
                else:
                    residual = residual[..., :out.shape[-1]]

            out = out + residual  # 残差
            out = self.adaptive_pool(out)
            multi_scale_features.append(out)

        # 拼接多尺度特征 [B, C, L] x 3 -> [B, 3*C, L]
        concatenated = torch.cat(multi_scale_features, dim=1)
        return concatenated


class SessionRepresentationModule(nn.Module):
    """
    会话表示生成（导师要求：整合多尺度输出）
    使用最大池化 + 平均池化 + 最后时刻提取
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels

        # 降维投影
        self.proj = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )

        # 注意力机制：自动学习不同时间步的重要性
        self.attention = nn.Sequential(
            nn.Linear(out_channels, out_channels // 4),
            nn.Tanh(),
            nn.Linear(out_channels // 4, 1)
        )

    def forward(self, x, length=None):
        """
        x: [B, C, L] 多尺度拼接后的特征
        length: [B] 真实长度
        输出: [B, out_channels] 会话表示向量
        """
        # 1. 降维 [B, C, L] -> [B, H, L]
        x = self.proj(x)
        batch_size, hidden, seq_len = x.shape

        # 2. 转置为 [B, L, H] 便于处理
        x = x.transpose(1, 2)

        # 3. 全局池化（最大 + 平均）捕获全局兴趣
        # 需要处理padding：创建mask
        if length is not None:
            mask = torch.arange(seq_len, device=x.device).unsqueeze(0) < length.unsqueeze(1)
            mask = mask.unsqueeze(-1).float()  # [B, L, 1]

            # 平均池化（只考虑非padding位置）
            sum_x = (x * mask).sum(dim=1)  # [B, H]
            avg_pool = sum_x / length.unsqueeze(1).clamp(min=1)

            # 最大池化（padding位置设为极小值）
            x_masked = x.masked_fill(mask == 0, -1e4)
            max_pool = x_masked.max(dim=1)[0]  # [B, H]
        else:
            avg_pool = x.mean(dim=1)  # [B, H]
            max_pool = x.max(dim=1)[0]  # [B, H]

        # 4. 最后时刻（局部兴趣）
        if length is not None:
            last_idx = (length - 1).clamp(min=0, max=seq_len - 1)
            last_hidden = x[torch.arange(batch_size), last_idx]  # [B, H]
        else:
            last_hidden = x[:, -1, :]  # [B, H]

        # 5. 注意力加权（可选，增强表示）
        attn_weights = self.attention(x).squeeze(-1)  # [B, L]
        if length is not None:
            attn_weights = attn_weights.masked_fill(~mask.squeeze(-1).bool(), -1e4)
        attn_weights = F.softmax(attn_weights, dim=1)  # [B, L]
        attn_repr = (x * attn_weights.unsqueeze(-1)).sum(dim=1)  # [B, H]

        # 6. 整合：拼接全局 + 局部 + 注意力 [B, 3*H]
        session_repr = torch.cat([avg_pool, max_pool, attn_repr], dim=1)  # [B, 3H]

        return session_repr


class PureCNNRec(nn.Module):
    def __init__(self, num_items, emb_dim=64, hidden_dim=96, kernel_sizes=[2, 3, 4], max_len=50, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(num_items, emb_dim)
        self.pos = nn.Embedding(max_len, emb_dim)

        # 多尺度卷积（无BN，无深层残差堆叠）
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, hidden_dim // 3, k, padding=k // 2, bias=True)
            for k in kernel_sizes
        ])

        # 简单的会话表示：拼接所有尺度 + 全局平均
        repr_dim = (hidden_dim // 3) * len(kernel_sizes) * 2  # 每个尺度的全局+局部
        self.fc = nn.Sequential(
            nn.Linear(repr_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_items)
        )

    def forward(self, seq, length):
        x = self.emb(seq) + self.pos(torch.arange(seq.size(1), device=seq.device))
        x = x.transpose(1, 2)  # [B,D,L]

        feats = []
        for conv in self.convs:
            h = F.relu(conv(x))  # [B,H/3,L]
            # 全局平均
            g = h.mean(dim=2)
            # 局部最后
            if length is not None:
                idx = (length - 1).clamp(0, h.size(2) - 1)
                l = h[torch.arange(h.size(0)), :, idx]
            else:
                l = h[:, :, -1]
            feats.extend([g, l])  # 每个尺度贡献2个向量

        combined = torch.cat(feats, dim=1)
        return self.fc(combined)


class SimpleWorkingCNN(nn.Module):
    def __init__(self, num_items, emb_dim=64, hidden_dim=128):
        super().__init__()
        self.emb = nn.Embedding(num_items, emb_dim)
        # 单层卷积
        self.conv = nn.Conv1d(emb_dim, hidden_dim, 3, padding=1)
        # 简单全局平均池化
        self.fc = nn.Linear(hidden_dim, num_items)

    def forward(self, seq, length):
        x = self.emb(seq)  # [B,L,D]
        x = x.transpose(1, 2)  # [B,D,L]
        x = F.relu(self.conv(x))  # [B,H,L]
        x = x.mean(dim=2)  # [B,H] 简单平均
        return self.fc(x)