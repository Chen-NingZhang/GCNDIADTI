import torch
import torch.nn as nn
from einops import rearrange
from parameters import args as default_args


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=16, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, context=None):
        x_norm = self.norm(x)
        ctx_norm = x_norm if context is None else self.context_norm(context)

        q = self.to_q(x_norm)
        k, v = self.to_kv(ctx_norm).chunk(2, dim=-1)

        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.heads)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class InteractionBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.3):
        super().__init__()
        self.drug_self_attn = Attention(dim, heads, dim_head, dropout)
        self.protein_self_attn = Attention(dim, heads, dim_head, dropout)
        self.drug_self_ffn = FeedForward(dim, mlp_dim, dropout)
        self.protein_self_ffn = FeedForward(dim, mlp_dim, dropout)

        self.drug_cross_attn = Attention(dim, heads, dim_head, dropout)
        self.protein_cross_attn = Attention(dim, heads, dim_head, dropout)
        self.drug_cross_ffn = FeedForward(dim, mlp_dim, dropout)
        self.protein_cross_ffn = FeedForward(dim, mlp_dim, dropout)

    def forward(self, x_drug, x_protein, drug_gnn_context, protein_gnn_context):
        x_drug = self.drug_self_attn(x_drug) + x_drug
        x_drug = self.drug_self_ffn(x_drug) + x_drug

        x_protein = self.protein_self_attn(x_protein) + x_protein
        x_protein = self.protein_self_ffn(x_protein) + x_protein

        drug_cross_out = self.drug_cross_attn(x_drug, context=protein_gnn_context) + x_drug
        protein_cross_out = self.protein_cross_attn(x_protein, context=drug_gnn_context) + x_protein

        drug_final = self.drug_cross_ffn(drug_cross_out) + drug_cross_out
        protein_final = self.protein_cross_ffn(protein_cross_out) + protein_cross_out
        return drug_final, protein_final


class InterT(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or default_args
        self.num_tokens = cfg.num_tokens
        self.token_dim = cfg.token_dim
        assert self.num_tokens % 2 == 0, "num_tokens must be even"
        half_tokens = self.num_tokens // 2
        branch_out_dim = half_tokens * self.token_dim
        dim_head = max(1, self.token_dim // cfg.attention_heads)

        self.drug_homo_proj = nn.Linear(128, branch_out_dim)
        self.drug_hete_proj = nn.Linear(128, branch_out_dim)
        self.prot_homo_proj = nn.Linear(128, branch_out_dim)
        self.prot_hete_proj = nn.Linear(128, branch_out_dim)

        self.drug_subspace_emb = nn.Parameter(torch.randn(1, self.num_tokens, self.token_dim) * 0.02)
        self.prot_subspace_emb = nn.Parameter(torch.randn(1, self.num_tokens, self.token_dim) * 0.02)

        self.dropout = nn.Dropout(cfg.embed_dropout)

        self.transformer_layers = nn.ModuleList([
            InteractionBlock(
                dim=self.token_dim,
                heads=cfg.attention_heads,
                dim_head=dim_head,
                mlp_dim=cfg.mlp_dim,
                dropout=cfg.attention_dropout,
            )
            for _ in range(getattr(cfg, 'interaction_layer_depth', getattr(cfg, 'depth_interact_attention', 1)))
        ])

        self.output_norm = nn.LayerNorm(self.token_dim)

    def _tokenize(self, h, homo_proj, hete_proj, subspace_emb):
        b = h.shape[0]
        half = self.num_tokens // 2
        t_homo = homo_proj(h[:, :128]).view(b, half, self.token_dim)
        t_hete = hete_proj(h[:, 128:]).view(b, half, self.token_dim)
        return torch.cat([t_homo, t_hete], dim=1) + subspace_emb

    def forward(self, h_d, h_t, drug_gnn_context, protein_gnn_context):
        x_drug = self.dropout(self._tokenize(h_d, self.drug_homo_proj, self.drug_hete_proj, self.drug_subspace_emb))
        x_protein = self.dropout(self._tokenize(h_t, self.prot_homo_proj, self.prot_hete_proj, self.prot_subspace_emb))

        for layer in self.transformer_layers:
            x_drug, x_protein = layer(x_drug, x_protein, drug_gnn_context, protein_gnn_context)

        x_drug = self.output_norm(x_drug)
        x_protein = self.output_norm(x_protein)

        x_drug_final = rearrange(x_drug, 'b n d -> b (n d)')
        x_protein_final = rearrange(x_protein, 'b n d -> b (n d)')

        return torch.stack([x_drug_final, x_protein_final], dim=1).unsqueeze(1)
