import sys
import torch
import torch.nn as nn


# --------------------------- Mlp ---------------------------
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.1):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# --------------------------- AdaLN-Zero ---------------------------
class AdaLNZero(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, dim * 2),
            nn.SiLU()
        )
        nn.init.zeros_(self.cond_proj[0].weight)
        nn.init.zeros_(self.cond_proj[0].bias)

    def forward(self, x, cond):
        gamma_beta = self.cond_proj(cond)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        x = self.norm(x)
        x = x * (1.0 + gamma) + beta
        return x


# --------------------------- CondTransformerBlock ---------------------------
class CondTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, cond_dim):
        super().__init__()
        self.adaln1 = AdaLNZero(dim, cond_dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.adaln2 = AdaLNZero(dim, cond_dim)
        self.mlp = Mlp(dim, hidden_features=dim * 4)

    def forward(self, x, cond):
        residual = x
        x = self.adaln1(x, cond)
        attn_out, _ = self.attn(x, x, x)
        x = residual + attn_out

        residual = x
        x = self.adaln2(x, cond)
        x = residual + self.mlp(x)
        return x


# --------------------------- VMAF 主Pipeline ---------------------------
class VMAFPredictionModel(nn.Module):
    def __init__(self, cond_out_dim=128, out_features=16, seq_layers=4, seq_dim=768):
        super().__init__()
        self.res_emb = nn.Embedding(num_embeddings=2, embedding_dim=out_features)
        self.rate_mode_emb = nn.Embedding(num_embeddings=2, embedding_dim=out_features)
        self.encoder_emb = nn.Embedding(num_embeddings=4, embedding_dim=out_features * 2)
        self.parameters_in = nn.Linear(1, out_features)
        self.features_class = nn.Embedding(num_embeddings=2, embedding_dim=int(out_features / 2))

        self.cond_proj = nn.Linear(int(out_features * 11 / 2), cond_out_dim)

        self.seq_blocks = nn.ModuleList([
            CondTransformerBlock(dim=seq_dim, num_heads=12, cond_dim=cond_out_dim)
            for _ in range(seq_layers)
        ])

        self.pool_score = nn.Sequential(
            nn.LayerNorm(seq_dim),
            nn.Linear(seq_dim, 1),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(seq_dim),
            nn.Linear(seq_dim, 1)
        )

    def forward(self, feat_seq, resolution, encoder, encoding_mode,
                encoding_parameters):
        B = resolution.shape[0]
        encoding_parameters = encoding_parameters.unsqueeze(-1)
        res_emb = self.res_emb(resolution)
        mode_emb = self.rate_mode_emb(encoding_mode)
        enc_emb = self.encoder_emb(encoder)
        param_in = self.parameters_in(encoding_parameters)
        features_slice = self.features_class(torch.tensor(0, device=resolution.device)).expand(B, -1)
        features_frame = self.features_class(torch.tensor(1, device=resolution.device)).expand(B, -1)
        base_cond_raw = torch.cat([res_emb, mode_emb, enc_emb, param_in], dim=-1)

        cond_slice = torch.cat([base_cond_raw, features_slice], dim=-1)
        cond_frame = torch.cat([base_cond_raw, features_frame], dim=-1)

        cond_seq_slice = cond_slice.unsqueeze(1).expand(-1, 6, -1)
        cond_seq_frame = cond_frame.unsqueeze(1).expand(-1, 5, -1)
        cond_seq = torch.cat([cond_seq_slice, cond_seq_frame], dim=1)
        cond_seq = self.cond_proj(cond_seq)

        x = feat_seq
        for blk in self.seq_blocks:
            x = blk(x, cond_seq)

        # ---- 可学习 attention pooling ----
        score = self.pool_score(x)  # [B_transformTofilm, 11, 1]
        attn_w = torch.softmax(score, dim=1)  # [B_transformTofilm, 11, 1]
        x = (x * attn_w).sum(dim=1)  # [B_transformTofilm, D]

        return self.head(x).squeeze(-1)
