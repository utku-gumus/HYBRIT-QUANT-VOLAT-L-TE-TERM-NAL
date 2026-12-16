import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, gru_out):
        # gru_out: (Batch, Seq_Len, Hidden_Dim)
        scores = self.attn(gru_out)                    # (B, Seq_Len, 1)
        weights = torch.softmax(scores, dim=1)         # (B, Seq_Len, 1)
        context = torch.sum(gru_out * weights, dim=1)  # (B, Hidden_Dim)
        return context, weights.squeeze(-1)            # (B, Hidden_Dim), (B, Seq_Len)


class HybridVolGRU(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.input_norm = nn.LayerNorm(n_features)
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Softplus(),  # Volatilite > 0 garantisi
        )
        self._init_weights()

    def _init_weights(self):
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, return_attn: bool = False):
        x = self.input_norm(x)
        out, _ = self.gru(x)
        context, attn_weights = self.attention(out)
        pred = self.head(context)

        if return_attn:
            return pred, attn_weights
        return pred


class QLIKELoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, y_pred, y_true):
        var_pred = torch.clamp(y_pred ** 2, min=self.eps)
        var_true = torch.clamp(y_true ** 2, min=self.eps)
        return torch.mean(torch.log(var_pred) + (var_true / var_pred))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    dummy_x = torch.randn(32, 30, 12)  # (Batch=32, Gün=30, Özellik=12)
    dummy_y = torch.abs(torch.randn(32, 1)) * 20 + 10

    model = HybridVolGRU(n_features=12)
    pred, attn = model(dummy_x, return_attn=True)
    loss_fn = QLIKELoss()

    print("Parametre sayısı:", count_parameters(model))
    print("Pred shape:", pred.shape, "| Attn shape:", attn.shape)
    print("Örnek QLIKE loss:", round(loss_fn(pred, dummy_y).item(), 4))