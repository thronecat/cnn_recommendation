import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import os
from tqdm import tqdm
import time
from model import *

# ==================== 1. Dataset 实现 ====================

class SessionDataset(Dataset):
    """
    会话推荐数据集
    处理 (input_seq, target) 对，进行padding和length计算
    """

    def __init__(self, data, max_len=50):
        """
        Args:
            data: list of (seq, target)，来自之前的预处理
            max_len: 最大序列长度（超过则截断，不足则前向填充）
        """
        self.data = data
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq, target = self.data[idx]

        # 记录原始长度（用于CNN取最后时刻）
        orig_len = len(seq)
        if orig_len < 4:
            # 复制最后一个item直到长度4（简单但有效的策略）
            seq = seq + [seq[-1]] * (4 - orig_len) if seq else [0, 0, 0, 0]
            orig_len = len(seq)

        # 前向填充或截断：保留最近的 max_len 个item
        if orig_len >= self.max_len:
            # 太长：取最后max_len个
            padded_seq = seq[-self.max_len:]
            length = self.max_len
        else:
            # 太短：前面补0（PAD的ID是0）
            pad_len = self.max_len - orig_len
            padded_seq = [0] * pad_len + seq
            length = orig_len  # 真实长度（非padding部分）

        return {
            'seq': torch.LongTensor(padded_seq),  # [max_len]
            'target': torch.LongTensor([target]),  # [1]
            'length': torch.LongTensor([length])  # [1] 真实长度
        }


class MetricCalculator:
    """计算推荐系统标准指标：MRR 和 Hit Rate"""

    @staticmethod
    def compute_metrics(predictions, targets, top_k=[5, 10, 20]):
        """
        Args:
            predictions: [batch_size, num_items] 概率分数或logits
            targets: [batch_size] 真实目标item的索引
            top_k: 计算的K值列表

        Returns:
            dict: 各指标的字典
        """
        metrics = {}
        targets = targets.view(-1, 1)  # [B, 1]

        for k in top_k:
            # 取top-k预测
            _, top_k_indices = torch.topk(predictions, k=k, dim=-1)  # [B, K]

            # Hit@K: 目标是否在top-k中
            hits = (top_k_indices == targets).any(dim=1).float()  # [B]
            metrics[f'Hit@{k}'] = hits.mean().item()

            # MRR@K: 目标在top-k中的排名的倒数
            # 找到目标位置（如果没找到，rank保持为无穷大，贡献0）
            target_in_topk = (top_k_indices == targets)  # [B, K] bool
            ranks = torch.arange(1, k + 1, device=predictions.device).float().unsqueeze(0)  # [1, K]

            # 对于每个样本，如果目标在topk中，取对应rank，否则0
            mrr = (target_in_topk.float() / ranks).sum(dim=1)  # [B]
            metrics[f'MRR@{k}'] = mrr.mean().item()

        return metrics


# ==================== 4. GPU 训练引擎 ====================

class Trainer:
    def __init__(self, model, train_loader, test_loader, device,
                 lr=0.001, weight_decay=1e-2, accum_steps=4, save_dir='./checkpoints',label_smoothing=0.1):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.save_dir = save_dir
        self.accum_steps = accum_steps  # 梯度累积步数
        os.makedirs(save_dir, exist_ok=True)

        # 使用AdamW（比Adam更适合Transformer/CNN架构）
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.98)
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=10, T_mult=2)

        # 混合精度训练必备（节省40-50%显存）
        self.scaler = None
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing,
            ignore_index=0  # 忽略PAD（虽然target不会是0）
        )

        # 记录最佳性能
        self.best_mrr = 0.0

    def train_epoch(self, epoch):
        """训练一个epoch（禁用混合精度，强制FP32以诊断梯度问题）"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            seq = batch['seq'].to(self.device)
            target = batch['target'].to(self.device).squeeze()
            length = batch['length'].to(self.device).squeeze()

            # ★ 禁用混合精度：直接FP32前向传播
            logits = self.model(seq, length)
            loss = self.criterion(logits, target) / self.accum_steps

            # ★ 普通反向传播（无scaler）
            loss.backward()

            # 每accum_steps个batch更新一次参数
            if (batch_idx + 1) % self.accum_steps == 0:
                # ★ 直接梯度裁剪（无需unscale，因为是FP32）
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )
                # ★ 普通参数更新（无scaler）
                self.optimizer.step()
                self.optimizer.zero_grad()
            if batch_idx == 0:
                print(f"\n{'=' * 60}")
                print("[致命诊断] 逐层梯度检查（寻找断裂点）")
                print(f"{'=' * 60}")

                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        grad_mean = param.grad.abs().mean().item()
                        grad_max = param.grad.abs().max().item()
                        grad_exists = grad_mean > 1e-10

                        status = "✅ 正常" if grad_mean > 1e-4 else ("⚠️ 微弱" if grad_exists else "❌ 死亡")
                        print(f"{status} | {name:45s} | mean={grad_mean:.2e} | max={grad_max:.2e}")
                    else:
                        print(f"❌ | {name:45s} | 无梯度!")

                print(f"{'=' * 60}\n")

            total_loss += loss.item() * self.accum_steps
            num_batches += 1
            pbar.set_postfix({'loss': f'{loss.item() * self.accum_steps:.4f}'})

        # 处理最后几个不足accum_steps的batch
        if (batch_idx + 1) % self.accum_steps != 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            print(f"\n[诊断] 末尾Batch FP32 Grad norm: {grad_norm:.2f}")

            self.optimizer.step()
            self.optimizer.zero_grad()

        return total_loss / num_batches

    def evaluate(self, epoch):
        """评估模型（流式计算，修复MRR逻辑）"""
        self.model.eval()

        # 指标计数器
        hits = {5: 0, 10: 0, 20: 0}
        mrrs = {5: 0.0, 10: 0.0, 20: 0.0}
        total = 0

        pbar = tqdm(self.test_loader, desc=f"Epoch {epoch} [Eval]")

        with torch.no_grad():
            for batch in pbar:
                seq = batch['seq'].to(self.device)
                target = batch['target'].to(self.device).squeeze()
                length = batch['length'].to(self.device).squeeze()


                logits = self.model(seq, length)

                # 实时计算指标（不保存logits到列表，防止OOM）
                for k in [5, 10, 20]:
                    _, topk_idx = torch.topk(logits, k=k, dim=-1)

                    # Hit@K: 目标是否在top-k中
                    hit_mask = (topk_idx == target.unsqueeze(1))  # [B, K] bool
                    hits[k] += hit_mask.any(dim=1).sum().item()

                    # MRR@K: 只有命中时才计算1/rank，否则为0
                    # 找到命中的位置（0-based rank，转为1-based）
                    hit_positions = hit_mask.nonzero(as_tuple=True)[1]  # [num_hits]

                    if len(hit_positions) > 0:
                        # 有命中的样本，计算倒数排名
                        ranks = hit_positions.float() + 1  # 1-based
                        mrrs[k] += (1.0 / ranks).sum().item()
                    # 未命中的样本自然贡献0，无需处理

                total += target.size(0)

                # 显存管理：删除中间变量
                del logits, topk_idx, hit_mask

        # 计算平均值
        metrics = {f'Hit@{k}': hits[k] / total for k in hits}
        metrics.update({f'MRR@{k}': mrrs[k] / total for k in mrrs})

        return metrics

    def save_checkpoint(self, epoch, filename='best_model.pt'):
        """保存模型（包含训练状态）"""
        path = os.path.join(self.save_dir, filename)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            #'scaler_state_dict': self.scaler.state_dict(),  # 保存混合精度状态
            'best_mrr': self.best_mrr,
        }, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, filename='best_model.pt'):
        """加载模型"""
        path = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])  # 恢复混合精度状态
        self.best_mrr = checkpoint.get('best_mrr', 0.0)
        print(f"Checkpoint loaded from {path}, best MRR: {self.best_mrr:.4f}")

    def fit(self, epochs=10):
        """完整训练流程"""
        print(f"Training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M")
        print(
            f"Gradient accumulation steps: {self.accum_steps} (effective batch size: {self.train_loader.batch_size * self.accum_steps})")

        for epoch in range(1, epochs + 1):
            start_time = time.time()

            # 训练
            train_loss = self.train_epoch(epoch)

            # 关键：训练后立即清理显存碎片
            torch.cuda.empty_cache()

            # 评估
            metrics = self.evaluate(epoch)

            epoch_time = time.time() - start_time

            # 打印结果
            print(f"\nEpoch {epoch}/{epochs} - {epoch_time:.1f}s")
            print(f"  Train Loss: {train_loss:.4f}")
            print(
                f"  Hit@5: {metrics['Hit@5']:.4f} | Hit@10: {metrics['Hit@10']:.4f} | Hit@20: {metrics['Hit@20']:.4f}")
            print(
                f"  MRR@5: {metrics['MRR@5']:.4f} | MRR@10: {metrics['MRR@10']:.4f} | MRR@20: {metrics['MRR@20']:.4f}")

            # 学习率调整
            self.scheduler.step()

            # 保存最佳模型
            if metrics['MRR@20'] > self.best_mrr:
                self.best_mrr = metrics['MRR@20']
                self.save_checkpoint(epoch)
                print(f"  *** New best MRR@20: {self.best_mrr:.4f} ***")

            # 再次清理显存
            torch.cuda.empty_cache()

        print(f"\nTraining completed! Best MRR@20: {self.best_mrr:.4f}")


# ==================== 5. 主函数：串联所有组件 ====================
def create_subset(data, fraction=1 / 64, seed=42):
    """
    随机采样子集，同时保持分布一致性
    """
    np.random.seed(seed)
    subset_size = int(len(data) * fraction)

    # 随机选择索引（不打乱原数据顺序，只选部分样本）
    indices = np.random.choice(len(data), size=subset_size, replace=False)
    indices = sorted(indices)  # 排序索引，保持相对顺序（可选）

    subset = [data[i] for i in indices]
    return subset
def main():
    # 配置参数
    CONFIG = {
        'data_dir': './processed',
        'batch_size': 32,  # 新模型参数量增加，适当减小batch_size
        'accum_steps': 4,  # 保持等效128
        'max_len': 50,

        # 新架构参数（关键修改）
        'emb_dim': 64,
        'hidden_dim': 126,  # 注意：实际每个分支是128/3≈43维，最终会话表示是384维(128*3)
        'kernel_sizes': [2, 3, 4],  # 多尺度卷积核（导师要求）
        'dilations': [1, 2, 4],  # 膨胀率（导师要求）
        'dropout': 0.3,  # 模型复杂，增大正则化

        'lr': 0.001,
        'weight_decay': 1e-3,  # 增大权重衰减（模型容量大，需强正则化）
        'epochs': 50,  # 复杂模型需要更多epoch
        'label_smoothing': 0.1,  # 关键：适合排序任务的损失（导师要求）

        'eval_interval': 3,
        'eval_samples': 5000,
        'num_workers': 0,
        'scheduler': 'cosine',
    }

    # 1. 加载预处理的数据
    print("Loading preprocessed data...")
    with open(f"{CONFIG['data_dir']}/train_data.pkl", 'rb') as f:
        train_data = pickle.load(f)
    with open(f"{CONFIG['data_dir']}/test_data.pkl", 'rb') as f:
        test_data = pickle.load(f)
    with open(f"{CONFIG['data_dir']}/vocab.pkl", 'rb') as f:
        vocab_info = pickle.load(f)

    SUBSET_FRACTION = 1 / 64  # 改为 1.0 即使用完整数据

    num_items = vocab_info['num_items']
    print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")
    print(f"Vocab size: {num_items}")

    train_data = create_subset(train_data, SUBSET_FRACTION, seed=42)
    test_data = create_subset(test_data, SUBSET_FRACTION, seed=42)
    print(f"子集数据量 - 训练集: {len(train_data)}, 测试集: {len(test_data)}")
    # 2. 构建 Dataset
    train_dataset = SessionDataset(train_data, max_len=CONFIG['max_len'])
    test_dataset = SessionDataset(test_data, max_len=CONFIG['max_len'])

    # 3. 构建 DataLoader
    # num_workers>0 加速数据加载，pin_memory=True 加速CPU到GPU传输
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,  # 训练时打乱顺序
        num_workers=0,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,  # 测试时不打乱
        num_workers=0,
        pin_memory= False
    )

    # 4. 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: Using CPU training (slow)")

    # 5. 初始化模型

    model = PureCNNRec(
        num_items=num_items,
        emb_dim=CONFIG['emb_dim'],
        hidden_dim=CONFIG['hidden_dim'],
        kernel_sizes=CONFIG['kernel_sizes'],  # 新增
        max_len=CONFIG['max_len'],
        dropout=CONFIG['dropout']
    )


    #model = SimpleWorkingCNN(num_items, 64, 128)

    # 6. 开始训练
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        lr=CONFIG['lr'],
        save_dir='./checkpoints'
    )

    trainer.fit(epochs=CONFIG['epochs'])


# 快速验证脚本

if __name__=='__main__':
    main()