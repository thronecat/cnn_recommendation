import os
import pickle
import numpy as np
import pandas as pd

file_path='./archive/yoochoose-clicks.dat'
class Mydataprocessor:
    def __init__(self,path_dir='./data',min_session_len=2, min_item_freq=5):
        self.data_dir=path_dir
        self.min_session_len = min_session_len
        self.min_item_freq = min_item_freq
        self.item2idx = {'PAD': 0}  # 0留给padding
        self.idx2item = {0: 'PAD'}

    def load_raw_data(self, file_path='yoochoose-clicks.dat'):
        """
        加载数据
        """
        print(f"正在加载数据: {file_path}")

        # 如果文件太大，使用分块读取
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"找不到数据文件: {file_path}，")

        # Yoochoose格式: session_id,timestamp,item_id,category
        df = pd.read_csv(
            file_path,
            header=None,
            names=['session_id', 'timestamp', 'item_id', 'category'],
            parse_dates=['timestamp'],  # 自动解析时间
            infer_datetime_format=True
        )

        print(f"原始数据量: {len(df)} 行, {df['session_id'].nunique()} 个会话, {df['item_id'].nunique()} 个物品")
        return df

    def clean_data(self, df):
        """
        数据清洗
        """
        print("\n步骤1: 数据清洗...")
        # 1. 去除完全重复的行
        df = df.drop_duplicates()
        print(f"  去重后: {len(df)} 行")

        # 按session_id和时间排序（确保序列时序正确）
        df = df.sort_values(['session_id', 'timestamp'])

        # 3. 过滤session长度小于阈值的
        session_lengths = df.groupby('session_id').size()
        valid_sessions = session_lengths[session_lengths >= self.min_session_len].index
        df = df[df['session_id'].isin(valid_sessions)]
        print(f"  过滤短会话(>={self.min_session_len})后: {len(df)} 行, {len(valid_sessions)} 个会话")

        return df

    def filter_items(self, df):
        """
        物品频率过滤
        """
        print("\n步骤2: 物品频率过滤...")

        item_counts = df['item_id'].value_counts()
        print(f"  原始物品数: {len(item_counts)}")
        print(f"  物品频率统计: min={item_counts.min()}, max={item_counts.max()}, median={item_counts.median()}")

        # 只保留出现次数>=min_item_freq的物品
        valid_items = item_counts[item_counts >= self.min_item_freq].index
        df = df[df['item_id'].isin(valid_items)]

        # 重新过滤session（因为可能有些session所有item都被过滤掉了）
        session_lengths = df.groupby('session_id').size()
        valid_sessions = session_lengths[session_lengths >= self.min_session_len].index
        df = df[df['session_id'].isin(valid_sessions)]

        print(f"  保留高频物品(>={self.min_item_freq})后: {len(df)} 行, {df['item_id'].nunique()} 个物品")
        return df

    def build_vocab(self, df):
        """
        构建词汇表（ID映射）
        """
        unique_items = df['item_id'].unique()
        for i, item in enumerate(unique_items, start=1):  # 从1开始，0是PAD
            self.item2idx[item] = i
            self.idx2item[i] = item

        print(f"  词汇表大小: {len(self.item2idx)} (包含PAD)")
        return self

    def build_sequences(self, df):
        """
        构建训练序列
        """
        sequences = []
        targets = []
        session_ids = []

        grouped = df.groupby('session_id')

        for sess_id, group in grouped:
            items = group['item_id'].tolist()
            item_ids = [self.item2idx[item] for item in items]

            # 生成这个session的所有训练对
            for i in range(1, len(item_ids)):
                input_seq = item_ids[:i]  # 前i个作为输入
                target = item_ids[i]  # 第i个作为目标

                sequences.append(input_seq)
                targets.append(target)
                session_ids.append(sess_id)

        print(f"  生成训练样本数: {len(sequences)}")
        print(f"  示例序列: 输入长度分布 min={min(len(s) for s in sequences)}, max={max(len(s) for s in sequences)}")

        return sequences, targets, session_ids

    def split_train_test(self, sequences, targets, session_ids, test_ratio=0.2):
        """
        划分训练集和测试集

        """
        print(f"\n步骤5: 划分训练/测试集 (测试比例: {test_ratio})...")

        # 获取唯一session并随机打乱
        unique_sessions = list(set(session_ids))
        np.random.seed(42)
        np.random.shuffle(unique_sessions)

        split_idx = int(len(unique_sessions) * (1 - test_ratio))
        train_sessions = set(unique_sessions[:split_idx])
        test_sessions = set(unique_sessions[split_idx:])

        # 按session划分样本
        train_data = []
        test_data = []

        for seq, tgt, sid in zip(sequences, targets, session_ids):
            if sid in train_sessions:
                train_data.append((seq, tgt))
            else:
                test_data.append((seq, tgt))

        print(f"  训练集: {len(train_data)} 样本 ({len(train_sessions)} 会话)")
        print(f"  测试集: {len(test_data)} 样本 ({len(test_sessions)} 会话)")

        return train_data, test_data

    def save_processed_data(self, train_data, test_data, output_dir='./processed'):
        """保存处理后的数据"""
        os.makedirs(output_dir, exist_ok=True)

        # 保存数据
        with open(f'{output_dir}/train_data.pkl', 'wb') as f:
            pickle.dump(train_data, f)
        with open(f'{output_dir}/test_data.pkl', 'wb') as f:
            pickle.dump(test_data, f)

        # 保存词汇表
        vocab_info = {
            'item2idx': self.item2idx,
            'idx2item': self.idx2item,
            'num_items': len(self.item2idx)
        }
        with open(f'{output_dir}/vocab.pkl', 'wb') as f:
            pickle.dump(vocab_info, f)

        print(f"\n处理完成！数据保存至: {output_dir}")
        print(f"词汇表大小: {vocab_info['num_items']}")

        return vocab_info


def process_yoochoose():
    """完整处理流程"""

    # 初始化处理器
    processor = Mydataprocessor(
        min_session_len=2,  # 至少需要2个item才能预测
        min_item_freq=5  # 过滤出现少于5次的冷门item
    )

    # 1. 加载原始数据（你需要先从Kaggle下载Yoochoose数据集）
    # 下载地址: https://www.kaggle.com/datasets/chadgostopp/yoochoose
    # 如果暂时没下载，我可以提供一个小样本生成器用于测试
    try:
        df = processor.load_raw_data(file_path)
    except FileNotFoundError:
        print("未找到Yoochoose数据集，生成模拟数据用于测试...")


    # 2. 数据清洗
    df = processor.clean_data(df)

    # 3. 过滤低频物品
    df = processor.filter_items(df)

    # 4. 构建词汇表
    processor.build_vocab(df)

    # 5. 构建序列
    sequences, targets, session_ids = processor.build_sequences(df)

    # 6. 划分训练/测试集
    train_data, test_data = processor.split_train_test(
        sequences, targets, session_ids, test_ratio=0.2
    )

    # 7. 保存
    vocab_info = processor.save_processed_data(train_data, test_data)

    return train_data, test_data, vocab_info


def preview_data(data, vocab_info, n_samples=5):
    """预览处理后的数据格式"""
    print("\n========== 数据预览 ==========")
    print(f"词汇表大小: {vocab_info['num_items']}")
    print(f"样本总数: {len(data)}")

    idx2item = vocab_info['idx2item']

    print(f"\n前{n_samples}个训练样本:")
    for i, (seq, target) in enumerate(data[:n_samples]):
        # 将ID转回item（只显示前3个和后3个如果太长）
        if len(seq) > 6:
            seq_str = f"[{', '.join(map(str, seq[:3]))} ... {', '.join(map(str, seq[-3:]))}]"
        else:
            seq_str = str(seq)
        print(f"  样本{i + 1}: 输入序列长度={len(seq)}, 目标Item={target}")


if __name__ == '__main__':
    # 执行处理
    train_data, test_data, vocab_info = process_yoochoose()

    # 预览结果
    print("\n训练集:")
    preview_data(train_data, vocab_info)
    print("\n测试集:")
    preview_data(test_data, vocab_info)
