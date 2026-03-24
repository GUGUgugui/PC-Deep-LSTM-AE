import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import os
import random
from model import DeepLSTMAutoencoder  # 导入模型
from loss_pcc import PhysicsCouplingLoss

# ================= 配置参数 =================
CONFIG = {
    'seq_length': 30,
    'batch_size': 64,
    'embedding_dim': 128,  # 隐层维度
    'num_layers': 2,  # 层数
    'dropout': 0.2,
    'lr': 1e-3,
    'epochs': 30,
    'patience': 5,
    'data_path': 'industrial_dataset_randomized.csv',
    'save_path': 'best_model.pth'
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    def __init__(self, patience=5, path='best_model.pth'):
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.path = path

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss:
            self.counter += 1
            if self.counter >= self.patience: self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.path)


def create_sequences(data, seq_length):
    xs = []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i + seq_length)])
    return np.array(xs)


# === 覆盖 model_train.py 中的同名函数 ===

def train_pipeline():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training on: {device}")

    # 1. 数据准备
    if not os.path.exists(CONFIG['data_path']):
        raise FileNotFoundError(f"找不到数据集: {CONFIG['data_path']}")
    df = pd.read_csv(CONFIG['data_path'])
    feature_cols = [c for c in df.columns if c not in ['Timestamp', 'anomaly_flag', 'anomaly_type']]

    df_normal = df[df['anomaly_type'] == 'Normal'].copy()
    train_size = int(len(df_normal) * 0.8)
    train_df = df_normal.iloc[:train_size]
    val_df = df_normal.iloc[train_size:]

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df[feature_cols].values)
    val_scaled = scaler.transform(val_df[feature_cols].values)

    X_train = create_sequences(train_scaled, CONFIG['seq_length'])
    X_val = create_sequences(val_scaled, CONFIG['seq_length'])

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train).float()), batch_size=CONFIG['batch_size'],
                              shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val).float()), batch_size=CONFIG['batch_size'],
                            shuffle=False)

    # 2. 模型初始化
    model = DeepLSTMAutoencoder(len(feature_cols), CONFIG['embedding_dim'], CONFIG['num_layers'], CONFIG['dropout']).to(
        device)

    # 优化器设置
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)  # 降低学习率，让它学得更细

    # Loss设置：根据是否需要 PCC (消融实验控制)
    # 如果是 Baseline, w_corr=0; 如果是 Ours, w_corr=0.5
    criterion = PhysicsCouplingLoss(w_mse=1.0, w_corr=0.5).to(device)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    early_stopper = EarlyStopping(patience=10, path=CONFIG['save_path'])  # 增加耐心值

    # 3. 训练循环
    history = {'train': [], 'val': []}
    print("🔥 开始训练...")

    # 强制增加 Epochs，确保充分收敛
    MAX_EPOCHS = 50

    for epoch in range(MAX_EPOCHS):
        model.train()
        train_loss = 0
        for [batch_x] in train_loader:
            batch_x = batch_x.to(device)

            # =================================================
            # 🚩 关键修改：训练时注入噪声 (Denoising Training)
            # 这行代码只在训练 "Ours" 和 "No PCC" 时启用
            # 训练 Baseline 时，请注释掉下面这两行！
            # =================================================
            #noise_factor = 0.05
           # noisy_batch = batch_x + noise_factor * torch.randn_like(batch_x)

            optimizer.zero_grad()

            # 输入是脏的 (noisy_batch)
            output = model(batch_x)

            # 目标是干净的 (batch_x)
            # Loss 计算：重构误差 + PCC Loss
            loss, _ = criterion(output, batch_x)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for [batch_x] in val_loader:
                batch_x = batch_x.to(device)
                output = model(batch_x)
                batch_loss, _ = criterion(output, batch_x)
                val_loss += batch_loss.item()

        val_loss /= len(val_loader)
        history['train'].append(train_loss)
        history['val'].append(val_loss)

        print(f"Epoch {epoch + 1:02d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        scheduler.step(val_loss)
        early_stopper(val_loss, model)
        if early_stopper.early_stop:
            print("🛑 Early stopping!")
            break

    # ... (绘图代码不变) ...

    # 4. 简单可视化训练过程
    plt.figure(figsize=(10, 5))
    plt.plot(history['train'], label='Train Loss')
    plt.plot(history['val'], label='Val Loss')
    plt.title('Training History')
    plt.legend()
    plt.savefig('training_curve.png')
    print(" 训练完成，模型已保存！")


if __name__ == "__main__":
    train_pipeline()