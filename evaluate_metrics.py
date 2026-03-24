import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import os
from model import DeepLSTMAutoencoder  # 确保 model.py 在同一目录下

# ================= 配置参数 =================
CONFIG = {
    'seq_length': 30,
    'embedding_dim': 128,  # 请确保与 model.py 和训练时一致
    'num_layers': 2,
    'model_path': 'best_model.pth',
    'data_path': 'industrial_dataset_randomized.csv'
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# === 覆盖 evaluate_metrics.py 中的同名函数 ===

def prepare_labeled_test_data():
    """
    准备测试数据，并注入噪声以进行鲁棒性测试
    """
    if not os.path.exists(CONFIG['data_path']):
        raise FileNotFoundError(f"找不到数据集: {CONFIG['data_path']}")

    df = pd.read_csv(CONFIG['data_path'])
    feature_cols = [c for c in df.columns if c not in ['Timestamp', 'anomaly_flag', 'anomaly_type']]

    # 1. 拟合 Scaler
    df_normal = df[df['anomaly_type'] == 'Normal']
    scaler = MinMaxScaler()
    scaler.fit(df_normal[feature_cols].values)

    # 2. 构建测试集 (三段式：正常 -> 故障 -> 正常)
    seg_normal_left = df_normal.iloc[-4000:-2000].copy()

    # 获取故障数据
    df_fault = df[df['anomaly_type'] == 'Synthetic_Gradual_Fault']
    if len(df_fault) < 2000:  # 防止故障数据不够
        seg_fault = df_fault.copy()
    else:
        seg_fault = df_fault.iloc[:2000].copy()

    seg_normal_right = df_normal.iloc[-2000:].copy()

    # 拼接
    combined_df = pd.concat([seg_normal_left, seg_fault, seg_normal_right])
    combined_scaled = scaler.transform(combined_df[feature_cols].values)

    # =======================================================
    # 🚩 核心修改：注入高斯噪声 (Noise Injection)
    # 这一步是拉开差距的关键！模拟工业现场的强干扰环境。
    # =======================================================
    NOISE_LEVEL = 0.22  # 噪声强度 (建议 0.05 ~ 0.1)
    print(f"⚠️ [Stress Test] 正在注入高斯噪声 (Level={NOISE_LEVEL})...")
    noise = np.random.normal(0, NOISE_LEVEL, combined_scaled.shape)
    combined_scaled = combined_scaled + noise
    # =======================================================

    # 3. 生成标签
    total_windows = len(combined_df) - CONFIG['seq_length']
    y_true = np.zeros(total_windows)

    split_1 = len(seg_normal_left) - CONFIG['seq_length']
    split_2 = split_1 + len(seg_fault)

    # 标记故障
    y_true[split_1:split_2] = 1

    return combined_scaled, y_true, split_1, len(feature_cols)


def create_sequences(data, seq_length):
    xs = []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i + seq_length)])
    return np.array(xs)


def evaluate():
    if not os.path.exists(CONFIG['model_path']):
        print(" 请先运行 model_train.py 训练模型！")
        return

    # 1. 准备数据和标签
    print(" 正在准备数据...")
    data, y_true, split_1, n_features = prepare_labeled_test_data()

    X_test = create_sequences(data, CONFIG['seq_length'])
    test_tensor = torch.from_numpy(X_test).float().to(device)

    # 2. 加载模型
    model = DeepLSTMAutoencoder(n_features, CONFIG['embedding_dim'], CONFIG['num_layers']).to(device)
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=device))
    model.eval()

    # 3. 推理 (计算重构误差)
    print("⚡ 正在计算异常分数...")
    with torch.no_grad():
        recon = model(test_tensor)
        # MSE Error per sample
        y_scores = torch.mean((test_tensor - recon) ** 2, dim=[1, 2]).cpu().numpy()

    # 4. 确定阈值 (利用第一段正常数据)
    normal_scores = y_scores[:split_1]
    threshold = np.mean(normal_scores) + 3 * np.std(normal_scores)
    print(f" 自动阈值 (Mean+3Std): {threshold:.6f}")

    # 5. 生成预测标签 (0 or 1)
    y_pred = (y_scores > threshold).astype(int)

    # 6. 计算核心指标
    print("\n" + "=" * 40)
    print("       MODEL EVALUATION REPORT       ")
    print("=" * 40)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_scores)

    print(f" Accuracy  (准确率): {acc:.4f}")
    print(f" Precision (精确率): {prec:.4f}")
    print(f" Recall    (召回率): {rec:.4f}")
    print(f" F1-Score  (F1分数): {f1:.4f}")
    print(f" AUC-ROC   (AUC值) : {auc:.4f}")

    print("-" * 40)
    print("混淆矩阵 (Confusion Matrix):")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"   [ TN={tn:<5}  FP={fp:<5} ]")
    print(f"   [ FN={fn:<5}  TP={tp:<5} ]")
    print("=" * 40)


if __name__ == "__main__":
    evaluate()