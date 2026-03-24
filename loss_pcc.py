import torch
import torch.nn as nn


class PhysicsCouplingLoss(nn.Module):
    """
    物理耦合一致性损失 (PCC Loss)
    计算公式: Loss = MSE + w_corr * || Corr(Input) - Corr(Recon) ||
    """

    def __init__(self, w_mse=1.0, w_corr=0.5, eps=1e-8):
        super(PhysicsCouplingLoss, self).__init__()
        self.w_mse = w_mse
        self.w_corr = w_corr
        self.mse = nn.MSELoss()
        self.eps = eps

    def batch_correlation_matrix(self, x):
        """计算 Batch 内变量间的皮尔逊相关系数矩阵"""
        # x shape: [batch, seq_len, features]
        b, s, f = x.shape
        x_flat = x.reshape(-1, f)  # 展平为 [batch*seq, features]

        # 1. 减均值
        mean = x_flat.mean(dim=0, keepdim=True)
        x_centered = x_flat - mean

        # 2. 计算协方差: cov = x.T @ x / (N-1)
        cov = torch.matmul(x_centered.T, x_centered) / (x_flat.shape[0] - 1)

        # 3. 计算标准差并防除零
        var = torch.diag(cov)
        std = torch.sqrt(var + self.eps)

        # 4. 计算相关系数矩阵
        std_matrix = torch.ger(std, std)
        corr = cov / std_matrix
        return corr

    def forward(self, recon, target):
        # 1. 基础数值精度 (MSE)
        l_mse = self.mse(recon, target)

        # 2. 物理一致性 (PCC)
        corr_target = self.batch_correlation_matrix(target)
        corr_recon = self.batch_correlation_matrix(recon)
        l_corr = self.mse(corr_recon, corr_target)

        # 3. 总损失
        total_loss = self.w_mse * l_mse + self.w_corr * l_corr

        # 返回总loss用于反向传播，返回分项loss用于打印日志
        return total_loss, (l_mse.item(), l_corr.item())