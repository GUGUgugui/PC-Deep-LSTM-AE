import torch
import torch.nn as nn
import torch.nn.init as init

class Encoder(nn.Module):
    """
    编码器：LSTM -> LayerNorm -> Linear Projection (Bottleneck)
    """
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super(Encoder, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        # 瓶颈层：强制压缩特征到一半维度
        self.compress_dim = hidden_dim // 2 if hidden_dim > 10 else hidden_dim
        #self.compress_dim = hidden_dim
        self.projection = nn.Linear(hidden_dim, self.compress_dim)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        out, (hidden, cell) = self.lstm(x)
        out_norm = self.layer_norm(out)
        encoded_seq = self.act(self.projection(out_norm))
        return encoded_seq

class Decoder(nn.Module):
    """
    解码器：Linear Expansion -> LSTM -> LayerNorm -> Output
    """
    def __init__(self, output_dim, hidden_dim, num_layers, dropout):
        super(Decoder, self).__init__()
        self.compress_dim = hidden_dim // 2 if hidden_dim > 10 else hidden_dim
        #self.compress_dim = hidden_dim
        self.expansion = nn.Linear(self.compress_dim, hidden_dim)
        self.act = nn.LeakyReLU(0.1)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        expanded = self.act(self.expansion(x))
        out, _ = self.lstm(expanded)
        out_norm = self.layer_norm(out)
        prediction = self.output_layer(out_norm)
        return prediction

class DeepLSTMAutoencoder(nn.Module):
    """
    高级深度 LSTM-AE 主模型
    """
    def __init__(self, n_features, hidden_dim=128, num_layers=2, dropout=0.2):
        super(DeepLSTMAutoencoder, self).__init__()
        self.encoder = Encoder(n_features, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(n_features, hidden_dim, num_layers, dropout)
        self._init_weights()

    def forward(self, x):
        encoded_seq = self.encoder(x)
        reconstructed = self.decoder(encoded_seq)
        return reconstructed

    def _init_weights(self):
        # 专业权重初始化
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                init.orthogonal_(param.data)
            elif 'linear' in name and 'weight' in name:
                init.kaiming_normal_(param.data, a=0.1, mode='fan_in')