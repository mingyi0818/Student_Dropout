"""
Model implementations for student dropout prediction.
Includes baselines and the proposed Multi-Source Fusion Network.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# =================== Proposed Model: Multi-Source Fusion Network ===================

class CrossModalAttention(nn.Module):
    """Cross-modal attention for fusing different feature sources."""
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, query, key, value, mask=None):
        B = query.size(0)
        Q = self.q_proj(query).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, -1, self.num_heads * self.head_dim)
        out = self.out_proj(out)
        return self.norm(out + query)

class SourceEncoder(nn.Module):
    """Encoder for a single data source."""
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            layers.append(nn.LayerNorm(hidden_dim))
            in_dim = hidden_dim
        self.encoder = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.encoder(x)

class MultiSourceFusionNetwork(nn.Module):
    """
    Proposed Multi-Source Fusion Network for early dropout prediction.
    Fuses demographic, assessment, and VLE behavior features.
    """
    def __init__(self, demo_dim, assess_dim, vle_dim, hidden_dim=128, 
                 num_layers=2, dropout=0.3, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Source-specific encoders
        self.demo_encoder = SourceEncoder(demo_dim, hidden_dim, num_layers, dropout)
        self.assess_encoder = SourceEncoder(assess_dim, hidden_dim, num_layers, dropout)
        self.vle_encoder = SourceEncoder(vle_dim, hidden_dim, num_layers, dropout)
        
        # Cross-modal attention layers
        self.cross_attn1 = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.cross_attn2 = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.cross_attn3 = CrossModalAttention(hidden_dim, num_heads, dropout)
        
        # Temporal encoding for early warning time points
        self.temporal_embed = nn.Embedding(4, hidden_dim)  # 4 time points
        
        # Fusion layers
        fusion_dim = hidden_dim * 3
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        
        # Prediction head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # Uncertainty estimation for early warning
        self.uncertainty = nn.Linear(hidden_dim, 1)
        
    def forward(self, demo, assess, vle, time_idx):
        # Encode each source
        demo_h = self.demo_encoder(demo).unsqueeze(1)  # (B, 1, H)
        assess_h = self.assess_encoder(assess).unsqueeze(1)
        vle_h = self.vle_encoder(vle).unsqueeze(1)
        
        # Cross-modal attention
        demo_h = self.cross_attn1(demo_h, assess_h, vle_h)
        assess_h = self.cross_attn2(assess_h, vle_h, demo_h)
        vle_h = self.cross_attn3(vle_h, demo_h, assess_h)
        
        # Concatenate
        fused = torch.cat([demo_h.squeeze(1), assess_h.squeeze(1), vle_h.squeeze(1)], dim=-1)
        
        # Temporal encoding
        t_emb = self.temporal_embed(time_idx)
        
        # Fusion
        h = self.fusion(fused) + t_emb
        
        # Prediction
        logits = self.classifier(h).squeeze(-1)
        unc = torch.sigmoid(self.uncertainty(h)).squeeze(-1)
        
        return logits, unc

# =================== LSTM Baseline for Sequence Data ===================

class LSTMBaseline(nn.Module):
    """LSTM baseline for sequential feature processing."""
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=dropout, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]  # Last timestep
        return self.fc(out).squeeze(-1)

# =================== GRU + Attention Baseline ===================

class GRUAttention(nn.Module):
    """GRU with self-attention baseline."""
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers,
                         batch_first=True, dropout=dropout, bidirectional=True)
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        gru_out, _ = self.gru(x)
        attn_weights = F.softmax(self.attn(gru_out).squeeze(-1), dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), gru_out).squeeze(1)
        return self.fc(context).squeeze(-1)

if __name__ == '__main__':
    # Test models
    B = 4
    demo = torch.randn(B, 8)
    assess = torch.randn(B, 10)
    vle = torch.randn(B, 20)
    time_idx = torch.randint(0, 4, (B,))
    
    model = MultiSourceFusionNetwork(8, 10, 20)
    logits, unc = model(demo, assess, vle, time_idx)
    print(f"FusionNet output: {logits.shape}, uncertainty: {unc.shape}")
