import torch
import torch.nn as nn
import Model517
from Transformer import InterT
from parameters import args as default_args


class GCNDIADTI(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or default_args
        self.drug_num = cfg.drug_num
        self.latdim = cfg.latdim
        self.num_tokens = cfg.num_tokens
        self.token_dim = cfg.token_dim
        out_dim = self.num_tokens * self.token_dim

        self.NAPGCN = Model517.NAPGCN(cfg)
        self.neighbor_info_integration = Model517.Neighbor_info_integration(cfg)
        self.transformer = InterT(cfg)

        half_ctx = (self.num_tokens // 2) * self.token_dim
        self.ctx_drug_homo = nn.Linear(128, half_ctx)
        self.ctx_drug_hete = nn.Linear(128, half_ctx)
        self.ctx_prot_homo = nn.Linear(128, half_ctx)
        self.ctx_prot_hete = nn.Linear(128, half_ctx)

        self.gate_drug = nn.Sequential(nn.Linear(256 + out_dim, 256), nn.Sigmoid())
        self.gate_prot = nn.Sequential(nn.Linear(256 + out_dim, 256), nn.Sigmoid())

        self.fusion_linear = nn.Linear(256, 512)
        self.fusion_norm = nn.LayerNorm(512)
        self.fusion_act = nn.LeakyReLU()
        self.fusion_dropout = nn.Dropout(cfg.fusion_dropout)

        self.classifier = Model517.MLPClassifier(1024, dropout=cfg.classifier_dropout)
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)

    def _build_gnn_contexts(self, neigh_drug, neigh_prot):
        b = neigh_drug.shape[0]
        half_t = self.num_tokens // 2
        drug_ctx = torch.cat([
            self.ctx_drug_homo(neigh_drug[:, :128]).view(b, half_t, self.token_dim),
            self.ctx_drug_hete(neigh_drug[:, 128:]).view(b, half_t, self.token_dim),
        ], dim=1)
        prot_ctx = torch.cat([
            self.ctx_prot_homo(neigh_prot[:, :128]).view(b, half_t, self.token_dim),
            self.ctx_prot_hete(neigh_prot[:, 128:]).view(b, half_t, self.token_dim),
        ], dim=1)
        return drug_ctx, prot_ctx

    def forward(self, x1, x2, embeds, adj_DP, adj_D, adj_P):
        drug_homo_embed = embeds[:self.drug_num, :]
        prot_homo_embed = embeds[self.drug_num:self.latdim, :]

        drg1hop, drg2hop, prot1hop, prot2hop, dm1hop, dm2hop = self.NAPGCN(
            adj_DP, adj_D, adj_P, drug_homo_embed, prot_homo_embed, embeds
        )
        x_neighbor = self.neighbor_info_integration(
            drg1hop, drg2hop, prot1hop, prot2hop, dm1hop, dm2hop, x1, x2
        )
        neigh_drug = x_neighbor[:, 0, 0, :]
        neigh_prot = x_neighbor[:, 0, 1, :]

        drug_ctx, prot_ctx = self._build_gnn_contexts(neigh_drug, neigh_prot)
        x_transformer = self.transformer(neigh_drug, neigh_prot, drug_ctx, prot_ctx)
        trans_drug, trans_prot = x_transformer[:, 0, 0, :], x_transformer[:, 0, 1, :]

        g_drug = self.gate_drug(torch.cat([neigh_drug, trans_drug], dim=1))
        g_prot = self.gate_prot(torch.cat([neigh_prot, trans_prot], dim=1))

        fused_drug = neigh_drug + g_drug * trans_drug
        fused_prot = neigh_prot + g_prot * trans_prot

        fused_drug = self.fusion_dropout(self.fusion_act(self.fusion_norm(self.fusion_linear(fused_drug))))
        fused_prot = self.fusion_dropout(self.fusion_act(self.fusion_norm(self.fusion_linear(fused_prot))))

        x = torch.cat([fused_drug, fused_prot], dim=1).unsqueeze(1).unsqueeze(1)
        output = self.classifier(x) / self.temperature
        return output


final_model = GCNDIADTI
