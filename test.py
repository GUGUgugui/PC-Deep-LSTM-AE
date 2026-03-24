import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import os
from model import DeepLSTMAutoencoder

# ================= 配置参数 =================
CONFIG = {
    'seq_length': 30,
    'embedding_dim': 128,
    'num_layers': 2,
    'model_path': 'best_model.pth',
    'data_path': 'industrial_dataset_randomized.csv'
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_scattered_test_data():
    """
    准备 [正常 -> 故障 -> 正常 -> 故障 -> 正常] 的多段分散数据
    模拟间歇性故障场景
    """
    if not os.path.exists(CONFIG['data_path']):
        raise FileNotFoundError(f"找不到数据集: {CONFIG['data_path']}")

    df = pd.read_csv(CONFIG['data_path'])
    feature_cols = [c for c in df.columns if c not in ['Timestamp', 'anomaly_flag', 'anomaly_type']]

    # 1. 拟合 Scaler (仅用全量正常数据学习分布)
    df_normal = df[df['anomaly_type'] == 'Normal']
    scaler = MinMaxScaler()
    scaler.fit(df_normal[feature_cols].values)

    # 2. 准备多个数据片段
    # 为了让数据看起来更分散，我们将提取多段正常和多段故障数据

    # 获取源数据
    df_fault_source = df[df['anomaly_type'] == 'Synthetic_Gradual_Fault']

    # 如果故障数据不够，就复制一下
    if len(df_fault_source) < 2000:
        df_fault_source = pd.concat([df_fault_source, df_fault_source])

    # 定义片段配置 (类型, 长度, 来源切片偏移量)
    # 类型: 'Normal' 或 'Fault'
    # 长度: 该段数据的行数
    segments_config = [
        {'type': 'Normal', 'len': 1000, 'offset': -5000},  # 初始正常运行
        {'type': 'Fault', 'len': 500, 'offset': 0},  # 第一次故障 (渐变初期)
        {'type': 'Normal', 'len': 1500, 'offset': -3000},  # 恢复正常较长时间
        {'type': 'Fault', 'len': 800, 'offset': 500},  # 第二次故障 (更严重阶段)
        {'type': 'Normal', 'len': 1000, 'offset': -1000},  # 再次恢复
        {'type': 'Fault', 'len': 600, 'offset': 1300},  # 第三次故障
        {'type': 'Normal', 'len': 800, 'offset': -200}  # 结尾
    ]

    combined_list = []
    fault_ranges = []  # 记录故障发生的 [start, end] 区间，用于画图
    current_idx = 0

    print(" 构建分散测试数据集:")

    for seg in segments_config:
        length = seg['len']
        offset = seg['offset']

        if seg['type'] == 'Normal':
            # 从正常数据中取一段
            # 使用负数offset表示从后往前取，保证数据较新且不重复
            start_iloc = offset
            if start_iloc + length >= 0:  # 越界保护
                chunk = df_normal.iloc[start_iloc:].copy()
            else:
                chunk = df_normal.iloc[start_iloc: start_iloc + length].copy()

            # 如果取出来的长度不够 (比如越界了)，就补齐
            if len(chunk) < length:
                chunk = df_normal.iloc[:length].copy()

        else:
            # 从故障数据中取一段
            chunk = df_fault_source.iloc[offset: offset + length].copy()
            if len(chunk) < length:
                chunk = df_fault_source.iloc[:length].copy()

            # 记录故障区间 (相对于拼接后的总长度)
            # 注意：因为滑动窗口的原因，实际画图时x轴会平移，但这里记录绝对位置即可
            fault_ranges.append((current_idx, current_idx + len(chunk)))

        print(f"   -> 添加片段: {seg['type']:<6} | 长度: {len(chunk)}")
        combined_list.append(chunk)
        current_idx += len(chunk)

    # 3. 拼接并归一化
    combined = pd.concat(combined_list)
    combined_scaled = scaler.transform(combined[feature_cols].values)

    print(f" 总计生成测试数据: {len(combined)} 行")
    print(f"   包含 {len(fault_ranges)} 个故障区段")

    return combined_scaled, fault_ranges, len(feature_cols)


def create_sequences(data, seq_length):
    xs = []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i + seq_length)])
    return np.array(xs)


def run_test():
    if not os.path.exists(CONFIG['model_path']):
        print(" 请先运行 model_train.py 进行训练！")
        return

    print(" 准备分散式测试数据...")
    test_data, fault_ranges, n_features = prepare_scattered_test_data()

    X_test = create_sequences(test_data, CONFIG['seq_length'])
    test_tensor = torch.from_numpy(X_test).float().to(device)

    # 加载模型
    model = DeepLSTMAutoencoder(n_features, CONFIG['embedding_dim'], CONFIG['num_layers']).to(device)
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=device))
    model.eval()

    print(" 开始推理...")
    with torch.no_grad():
        recon = model(test_tensor)
        loss = torch.mean((test_tensor - recon) ** 2, dim=[1, 2]).cpu().numpy()

    # 动态阈值 (基于第一段正常数据的统计)
    # 我们假设前 500 个点肯定是正常的
    normal_losses = loss[:500]
    threshold = np.mean(normal_losses) + 3 * np.std(normal_losses)
    print(f" 计算阈值 (Mean+3Std): {threshold:.5f}")

    # 画图
    try:
        plt.style.use('seaborn-whitegrid')
    except:
        pass

    plt.figure(figsize=(16, 6))  # 宽图

    # 1. 画误差曲线
    plt.plot(loss, label='Anomaly Score', color='#333333', linewidth=1.0, alpha=0.9)

    # 2. 画阈值线
    plt.axhline(threshold, color='#d62728', linestyle='--', linewidth=1.5, label='Threshold')

    # 3. 智能填充背景
    # 默认全绿 (正常)
    plt.axvspan(0, len(loss), color='green', alpha=0.05, label='Normal Region')

    # 遍历故障列表，把故障区域涂红
    # 注意：loss的长度比data少 seq_length，所以需要截断一下边界
    seq_len = CONFIG['seq_length']
    added_label = False  # 防止图例重复

    for (start, end) in fault_ranges:
        # 调整坐标：因为滑动窗口从 start 开始，到 start+seq_len 才产生第一个以故障为主的窗口
        # 这里简单处理，直接画原始区间，视觉上偏差很小
        plot_start = max(0, start)
        plot_end = min(len(loss), end)

        if plot_end > plot_start:
            plt.axvspan(plot_start, plot_end, color='red', alpha=0.15,
                        label='Fault Region' if not added_label else "")
            added_label = True

            # 在故障区上方加个标注
            mid_point = (plot_start + plot_end) / 2
            max_val = np.max(loss[int(plot_start):int(plot_end)]) if int(plot_end) > int(plot_start) else threshold
            plt.text(mid_point, max_val + (max_val * 0.1), "FAULT",
                     color='red', fontsize=8, ha='center', fontweight='bold')

    plt.title(f'Scattered Anomaly Test: Intermittent Fault Detection ({len(loss)} steps)', fontsize=14,
              fontweight='bold')
    plt.xlabel('Time Steps')
    plt.ylabel('Reconstruction Error (MSE)')
    plt.legend(loc='upper right')
    plt.ylim(bottom=0)

    output_file = 'pictures/test_scattered_result.png'
    plt.savefig(output_file, dpi=300)
    print(f" 结果已保存为: {output_file}")
    plt.show()


if __name__ == "__main__":
    run_test()