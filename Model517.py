import torch
from torch import nn
from parameters import args as default_args


class MLPClassifier(nn.Module):
    def __init__(self, in_dim=1024, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        return self.net(x)


class FFN_Branch(nn.Module):
    def __init__(self, in_dim=1280, hidden_dim=512, out_dim=128):
        super().__init__()
        self.L1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.L2 = nn.Linear(hidden_dim, out_dim, bias=True)
        self.act = nn.Tanh()

    def forward(self, x):
        return self.act(self.L2(self.act(self.L1(x))))


class NAPGCN(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or default_args
        self.drug_num = cfg.drug_num
        self.protein_num = cfg.protein_num
        latdim = cfg.latdim

        h_dim1, h_dim2 = 768, 512
        self.wd1 = nn.Linear(latdim, h_dim1)
        self.wd2 = nn.Linear(h_dim1, h_dim2)
        self.wp1 = nn.Linear(latdim, h_dim1)
        self.wp2 = nn.Linear(h_dim1, h_dim2)
        self.dm1 = nn.Linear(latdim, h_dim1)
        self.dm2 = nn.Linear(h_dim1, h_dim2)

        self.norm_d1 = nn.LayerNorm(h_dim1)
        self.norm_d2 = nn.LayerNorm(h_dim2)
        self.norm_p1 = nn.LayerNorm(h_dim1)
        self.norm_p2 = nn.LayerNorm(h_dim2)
        self.norm_m1 = nn.LayerNorm(h_dim1)
        self.norm_m2 = nn.LayerNorm(h_dim2)

        self.dropout = nn.Dropout(0.4)
        self.act = nn.LeakyReLU()

    def forward(self, adj_DP, adj_D, adj_P, drug_homo_embed, prot_homo_embed, hete_embed):
        drg1hop = self.dropout(self.act(self.norm_d1(self.wd1(adj_D @ drug_homo_embed))))
        drg2hop = self.dropout(self.act(self.norm_d2(self.wd2(adj_D @ drg1hop))))

        prot1hop = self.dropout(self.act(self.norm_p1(self.wp1(adj_P @ prot_homo_embed))))
        prot2hop = self.dropout(self.act(self.norm_p2(self.wp2(adj_P @ prot1hop))))

        dm_hop1_base = self.dm1(adj_DP @ hete_embed)
        drug_part_h1, protein_part_h1 = torch.split(
            dm_hop1_base, [self.drug_num, self.protein_num], dim=0
        )
        dm1hop = self.dropout(self.act(self.norm_m1(
            torch.cat([drug_part_h1 + drg1hop, protein_part_h1 + prot1hop], dim=0)
        )))

        dm_hop2_base = self.dm2(adj_DP @ dm1hop)
        drug_part_h2, protein_part_h2 = torch.split(
            dm_hop2_base, [self.drug_num, self.protein_num], dim=0
        )
        dm2hop = self.dropout(self.act(self.norm_m2(
            torch.cat([drug_part_h2 + drg2hop, protein_part_h2 + prot2hop], dim=0)
        )))

        return drg1hop, drg2hop, prot1hop, prot2hop, dm1hop, dm2hop


class Neighbor_info_integration(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or default_args
        self.drug_num = cfg.drug_num
        self.ffn_d = FFN_Branch(1280, 512, 128)
        self.ffn_p = FFN_Branch(1280, 512, 128)
        self.ffn_dm = FFN_Branch(1280, 512, 128)

    def forward(self, drg1hop, drg2hop, prot1hop, prot2hop, dm1hop, dm2hop, x1, x2):
        drg_embed = self.ffn_d(torch.cat([drg1hop, drg2hop], dim=1))
        prot_embed = self.ffn_p(torch.cat([prot1hop, prot2hop], dim=1))
        dm_embed = self.ffn_dm(torch.cat([dm1hop, dm2hop], dim=1))

        embed_homo_pair = torch.cat([
            drg_embed[x1][:, None, None, :],
            prot_embed[x2][:, None, None, :],
        ], dim=2)
        embed_hete_pair = torch.cat([
            dm_embed[x1][:, None, None, :],
            dm_embed[x2 + self.drug_num][:, None, None, :],
        ], dim=2)
        return torch.cat([embed_homo_pair, embed_hete_pair], dim=3)
