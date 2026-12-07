import os
import sys
import math
import time
import platform
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer, SGD
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

THIS_DIR = Path(__file__).resolve().parent
CODE_ROOT = THIS_DIR
DHDMP_ROOT = CODE_ROOT / 'Data files' if (CODE_ROOT / 'Data files').exists() else CODE_ROOT
sys.path.insert(0, str(CODE_ROOT))

from model_all import GCNDIADTI
from parameters import make_cfg
from train_eval_protocol import (
    run_one_fold_leakage_free,
    set_all_seeds,
    stratified_split,
    select_validation_threshold,
)


# ---------------- MIDTI Baseline Helper Components for Runtime Comparison ----------------
class MIDTIGraphConv(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features)) if bias else None
        stdv = 1.0 / math.sqrt(out_features)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, adj, x):
        out = torch.matmul(adj, torch.matmul(x.float(), self.weight))
        return out + self.bias if self.bias is not None else out


def sym_norm_with_self_loop(adj: torch.Tensor) -> torch.Tensor:
    a = adj + torch.eye(adj.shape[0], device=adj.device, dtype=adj.dtype)
    rowsum = a.sum(dim=1)
    d_inv_sqrt = torch.pow(rowsum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    return d_inv_sqrt.unsqueeze(1) * a * d_inv_sqrt.unsqueeze(0)


def row_normalize_features(feat: torch.Tensor) -> torch.Tensor:
    deg = feat.sum(dim=1, keepdim=True)
    deg_inv = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg))
    return feat * deg_inv


def jaccard_sim(profile: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = profile.float()
    inter = p @ p.T
    diag = inter.diag()
    union = diag.unsqueeze(0) + diag.unsqueeze(1) - inter + eps
    return torch.clamp(inter / union, 0.0, 1.0)


class ReGCNViewFuser(nn.Module):
    """Official MIDTI unsupervised view-attention & reconstruction pretrainer (ReGCN.py)."""
    def __init__(self, num_nodes: int, num_views: int, f: int = 512):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_views = num_views
        self.f = f
        self.gcn1 = nn.ModuleList([MIDTIGraphConv(num_nodes, f) for _ in range(num_views)])
        self.gcn2 = nn.ModuleList([MIDTIGraphConv(f, f) for _ in range(num_views)])
        self.fc1 = nn.Linear(num_views, 5 * num_views)
        self.fc2 = nn.Linear(5 * num_views, num_views)
        self.cnn = nn.Conv1d(num_views * f, num_nodes, kernel_size=1, stride=1, bias=True)

    def forward(self, norm_views):
        eye = torch.eye(self.num_nodes, device=norm_views[0].device)
        outs = []
        for i, v_mat in enumerate(norm_views):
            h1 = torch.relu(self.gcn1[i](v_mat, eye))
            h2 = torch.relu(self.gcn2[i](v_mat, h1))
            outs.append(h2)
        xm = torch.cat(outs, dim=1).t().contiguous().view(1, self.num_views, self.f, self.num_nodes)
        att = xm.mean(dim=(2, 3))
        att = torch.sigmoid(self.fc2(torch.relu(self.fc1(att)))).view(1, self.num_views, 1, 1)
        xm_att = (xm * att).view(1, self.num_views * self.f, self.num_nodes)
        fe = self.cnn(xm_att).view(self.num_nodes, self.num_nodes).t()
        recon = fe @ fe.t()
        return fe, recon


def run_regcn_pretrain(raw_views, epochs=100, lr=0.001, f=512, seed=1):
    torch.manual_seed(seed)
    device = raw_views[0].device
    n = raw_views[0].shape[0]
    norm_views = [sym_norm_with_self_loop(v) for v in raw_views]
    model = ReGCNViewFuser(n, len(norm_views), f=f).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss(reduction='mean')

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        fe, recon = model(norm_views)
        loss = sum(mse(recon, nv) for nv in norm_views)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        fe, mat = model(norm_views)
        smin, smax = mat.min(), mat.max()
        mat = (mat - smin) / (smax - smin + 1e-8)
    return fe.detach(), mat.detach()


class GCNStack3(nn.Module):
    def __init__(self, in_dim, hid_dim):
        super().__init__()
        self.c1 = MIDTIGraphConv(in_dim, hid_dim)
        self.c2 = MIDTIGraphConv(hid_dim, hid_dim)
        self.c3 = MIDTIGraphConv(hid_dim, hid_dim)

    def forward(self, adj, feat):
        o1 = torch.relu(self.c1(adj, feat))
        o2 = torch.relu(self.c2(adj, o1))
        o3 = torch.relu(self.c3(adj, o2))
        return o1, o2, o3


class MHAtt(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super().__init__()
        self.linear_v = nn.Linear(hid_dim, hid_dim)
        self.linear_k = nn.Linear(hid_dim, hid_dim)
        self.linear_q = nn.Linear(hid_dim, hid_dim)
        self.linear_merge = nn.Linear(hid_dim, hid_dim)
        self.hid_dim = hid_dim
        self.nhead = n_heads
        self.head_dim = hid_dim // n_heads
        self.dropout = nn.Dropout(dropout)

    def forward(self, v, k, q):
        b = q.size(0)
        v = self.linear_v(v).view(b, -1, self.nhead, self.head_dim).transpose(1, 2)
        k = self.linear_k(k).view(b, -1, self.nhead, self.head_dim).transpose(1, 2)
        q = self.linear_q(q).view(b, -1, self.nhead, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att_map = self.dropout(F.softmax(scores, dim=-1))
        atted = torch.matmul(att_map, v).transpose(1, 2).contiguous().view(b, -1, self.hid_dim)
        return self.linear_merge(atted)


class SA(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super().__init__()
        self.mhatt = MHAtt(hid_dim, n_heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, x):
        return self.norm(x + self.dropout(self.mhatt(x, x, x)))


class DTA_TDA(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super().__init__()
        self.mhatt = MHAtt(hid_dim, n_heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, x, y):
        return self.norm(x + self.dropout(self.mhatt(y, y, x)))


class DeepInterAtt(nn.Module):
    def __init__(self, dim, nhead, dropout):
        super().__init__()
        self.sda = SA(dim, nhead, dropout)
        self.sta = SA(dim, nhead, dropout)
        self.dta = DTA_TDA(dim, nhead, dropout)
        self.tda = DTA_TDA(dim, nhead, dropout)

    def forward(self, d_vec, p_vec):
        d_vec = self.sda(d_vec)
        p_vec = self.sta(p_vec)
        return self.dta(d_vec, p_vec), self.tda(p_vec, d_vec)


class MIDTI_Model(nn.Module):
    def __init__(self, input_d=708, input_p=1512, dim=512, layer_output=3, layer_IA=3, nhead=8, dropout=0.1):
        super().__init__()
        self.input_d = input_d
        self.input_p = input_p
        self.layer_IA = layer_IA
        self.layer_output = layer_output

        self.gcn_homo_d = GCNStack3(input_d, dim)
        self.gcn_homo_p = GCNStack3(input_p, dim)
        self.gcn_bi = GCNStack3(input_d + input_p, dim)
        self.gcn_hete = GCNStack3(input_d + input_p, dim)

        self.DIA_ModuleList = nn.ModuleList([DeepInterAtt(dim, nhead, dropout) for _ in range(layer_IA)])
        self.dr_lin = nn.Linear((layer_IA + 1) * dim, dim)
        self.pro_lin = nn.Linear((layer_IA + 1) * dim, dim)
        self.W_out = nn.ModuleList([nn.Linear(2 * dim, dim), nn.Linear(dim, 128)])
        self.W_interaction = nn.Linear(128, 2)

    def encode_graphs(self, graph_dict):
        xd1, xd2, xd3 = self.gcn_homo_d(graph_dict['dd_mat'], graph_dict['dd_feat'])
        yp1, yp2, yp3 = self.gcn_homo_p(graph_dict['pp_mat'], graph_dict['pp_feat'])
        dp1, dp2, dp3 = self.gcn_bi(graph_dict['dp_mat'], graph_dict['dp_feat'])
        ht1, ht2, ht3 = self.gcn_hete(graph_dict['ddpp_mat'], graph_dict['ddpp_feat'])

        d_tokens = torch.stack([
            xd1, xd2, xd3,
            dp1[:self.input_d], dp2[:self.input_d], dp3[:self.input_d],
            ht1[:self.input_d], ht2[:self.input_d], ht3[:self.input_d],
        ], dim=1)
        p_tokens = torch.stack([
            yp1, yp2, yp3,
            dp1[self.input_d:], dp2[self.input_d:], dp3[self.input_d:],
            ht1[self.input_d:], ht2[self.input_d:], ht3[self.input_d:],
        ], dim=1)
        return d_tokens, p_tokens

    def decode_pairs(self, d_all, p_all, pairs_d, pairs_p):
        drugs = d_all[pairs_d]
        proteins = p_all[pairs_p]

        d_co_list, p_co_list = [drugs], [proteins]
        cur_d, cur_p = drugs, proteins
        for layer in self.DIA_ModuleList:
            cur_d, cur_p = layer(cur_d, cur_p)
            d_co_list.append(cur_d)
            p_co_list.append(cur_p)

        d_vec = self.dr_lin(torch.cat(d_co_list, dim=-1)).mean(dim=1)
        p_vec = self.pro_lin(torch.cat(p_co_list, dim=-1)).mean(dim=1)

        cat_vec = torch.cat([d_vec, p_vec], dim=1)
        for j in range(self.layer_output - 1):
            cat_vec = torch.tanh(self.W_out[j](cat_vec))
        return self.W_interaction(cat_vec)

    def forward(self, pairs_d, pairs_p, graph_dict, chunk_size=512):
        d_all, p_all = self.encode_graphs(graph_dict)
        if len(pairs_d) <= chunk_size:
            return self.decode_pairs(d_all, p_all, pairs_d, pairs_p)
        outs = []
        for s in range(0, len(pairs_d), chunk_size):
            outs.append(self.decode_pairs(d_all, p_all, pairs_d[s:s + chunk_size], pairs_p[s:s + chunk_size]))
        return torch.cat(outs, dim=0)


class Lookahead(Optimizer):
    def __init__(self, optimizer, k=5, alpha=0.5):
        self.optimizer = optimizer
        self.k = max(1, k)
        self.alpha = alpha
        self.param_groups = self.optimizer.param_groups
        self.state = defaultdict(dict)
        for group in self.param_groups:
            group["counter"] = 0

    def update(self, group):
        for fast in group["params"]:
            param_state = self.state[fast]
            if "slow_param" not in param_state:
                param_state["slow_param"] = fast.data.clone()
            slow = param_state["slow_param"]
            slow.add_(fast.data - slow, alpha=self.alpha)
            fast.data.copy_(slow)

    def step(self, closure=None):
        loss = self.optimizer.step(closure)
        for group in self.param_groups:
            group["counter"] += 1
            if group["counter"] >= self.k:
                self.update(group)
                group["counter"] = 0
        return loss

    def zero_grad(self):
        self.optimizer.zero_grad()


def midti_fullbatch_step(model, opt, crit, pairs_d, pairs_p, labels, graph_dict, chunk_size=512):
    """Exact full-batch gradient via two-stage backprop through graph encoder (avoids 8GB VRAM paging)."""
    opt.zero_grad()
    d_all, p_all = model.encode_graphs(graph_dict)
    d_leaf = d_all.detach().requires_grad_(True)
    p_leaf = p_all.detach().requires_grad_(True)

    n_total = len(labels)
    for s in range(0, n_total, chunk_size):
        e = min(s + chunk_size, n_total)
        logits_c = model.decode_pairs(d_leaf, p_leaf, pairs_d[s:e], pairs_p[s:e])
        loss_c = crit(logits_c, labels[s:e]) * ((e - s) / float(n_total))
        loss_c.backward()

    torch.autograd.backward([d_all, p_all], [d_leaf.grad, p_leaf.grad])
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    opt.step()


def build_midti_graph_dict(drug_feat_raw, drug_sim_raw, prot_feat_raw, prot_sim_raw, dp_binary):
    d_num, p_num = dp_binary.shape
    device = dp_binary.device
    dd_mat = sym_norm_with_self_loop(drug_sim_raw)
    dd_feat = row_normalize_features(torch.clamp(drug_feat_raw, min=0.0))

    pp_mat = sym_norm_with_self_loop(prot_sim_raw)
    pp_feat = row_normalize_features(torch.clamp(prot_feat_raw, min=0.0))

    o_d = torch.zeros(d_num, d_num, device=device)
    o_p = torch.zeros(p_num, p_num, device=device)
    dp_bi = torch.cat([torch.cat([o_d, dp_binary], dim=1),
                       torch.cat([dp_binary.T, o_p], dim=1)], dim=0)
    dp_mat = sym_norm_with_self_loop(dp_bi)

    dp_feat_raw = torch.cat([torch.cat([dd_feat, dp_binary], dim=1),
                             torch.cat([dp_binary.T, pp_feat], dim=1)], dim=0)
    dp_feat = row_normalize_features(torch.clamp(dp_feat_raw, min=0.0))

    ddpp_raw = torch.cat([torch.cat([drug_sim_raw, dp_binary], dim=1),
                          torch.cat([dp_binary.T, prot_sim_raw], dim=1)], dim=0)
    ddpp_mat = sym_norm_with_self_loop(ddpp_raw)

    return {
        'dd_mat': dd_mat, 'dd_feat': dd_feat,
        'pp_mat': pp_mat, 'pp_feat': pp_feat,
        'dp_mat': dp_mat, 'dp_feat': dp_feat,
        'ddpp_mat': ddpp_mat, 'ddpp_feat': dp_feat,
    }


def load_static_luo_views(luo_data_dir: Path, device):
    d_files = [
        'drug_drug_interaction.csv',
        'drug_disease_association.csv',
        'drug_side_effect_association.csv',
        'drug_chemical_structure.csv',
    ]
    p_files = [
        'protein_protein_interaction.csv',
        'protein_disease_association.csv',
        'protein_genome_sequence.csv',
    ]
    d_views = [torch.from_numpy(pd.read_csv(luo_data_dir / f, header=None).values).float().to(device) for f in d_files]
    p_views = [torch.from_numpy(pd.read_csv(luo_data_dir / f, header=None).values).float().to(device) for f in p_files]
    return d_views, p_views


def run_midti_one_fold(d_static, p_static, dp_train_full, train_tri, test_tri, device,
                       pretrain_epochs=100, max_epochs=300, patience=40, seed=2021):
    t_fold_start = time.perf_counter()
    set_all_seeds(seed)

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    t_pre = time.perf_counter()
    d_views = d_static + [jaccard_sim(dp_train_full)]
    p_views = p_static + [jaccard_sim(dp_train_full.T)]
    d_fe, d_sim = run_regcn_pretrain(d_views, epochs=pretrain_epochs, seed=seed)
    p_fe, p_sim = run_regcn_pretrain(p_views, epochs=pretrain_epochs, seed=seed + 1)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    pretrain_sec = time.perf_counter() - t_pre

    sub_tri, val_tri = stratified_split(train_tri, val_ratio=0.10, seed=seed)
    dp_sub = dp_train_full.clone()
    val_pos = val_tri[val_tri[:, 2] == 1]
    if len(val_pos) > 0:
        dp_sub[val_pos[:, 0].long(), val_pos[:, 1].long()] = 0.0

    graph_sub = build_midti_graph_dict(d_fe, d_sim, p_fe, p_sim, dp_sub)
    graph_full = build_midti_graph_dict(d_fe, d_sim, p_fe, p_sim, dp_train_full)

    sub_d = sub_tri[:, 0].long().to(device)
    sub_p = sub_tri[:, 1].long().to(device)
    sub_y = sub_tri[:, 2].long().to(device)

    val_d = val_tri[:, 0].long().to(device)
    val_p = val_tri[:, 1].long().to(device)
    val_y_np = val_tri[:, 2].detach().cpu().numpy()

    crit = nn.CrossEntropyLoss()

    # Stage A: Inner validation selects E* and T*
    model_v = MIDTI_Model().to(device)
    opt_v = Lookahead(SGD(model_v.parameters(), lr=0.1, weight_decay=5e-4), k=5, alpha=0.5)
    best_v_auc, best_ep, best_vp = -1.0, 30, None
    no_imp = 0

    for ep in range(max_epochs):
        model_v.train()
        midti_fullbatch_step(model_v, opt_v, crit, sub_d, sub_p, sub_y, graph_sub)

        model_v.eval()
        with torch.no_grad():
            v_logits = model_v(val_d, val_p, graph_sub)
            vp = F.softmax(v_logits, dim=1)[:, 1].cpu().numpy()
        v_auc = roc_auc_score(val_y_np, vp)
        if ep >= 10 and v_auc > best_v_auc + 1e-4:
            best_v_auc, best_ep, best_vp = v_auc, ep + 1, vp
            no_imp = 0
        elif ep >= 25:
            no_imp += 1
            if no_imp >= patience:
                break

    val_th = select_validation_threshold(val_y_np, best_vp if best_vp is not None else vp)
    del model_v

    # Stage B: Refit on 100% training fold for best_ep epochs
    set_all_seeds(seed)
    model = MIDTI_Model().to(device)
    opt = Lookahead(SGD(model.parameters(), lr=0.1, weight_decay=5e-4), k=5, alpha=0.5)
    full_d = train_tri[:, 0].long().to(device)
    full_p = train_tri[:, 1].long().to(device)
    full_y = train_tri[:, 2].long().to(device)

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    t_fit = time.perf_counter()
    for _ in range(best_ep):
        model.train()
        midti_fullbatch_step(model, opt, crit, full_d, full_p, full_y, graph_full)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    fit_sec = time.perf_counter() - t_fit

    model.eval()
    with torch.no_grad():
        refit_val_probs = F.softmax(model(val_d, val_p, graph_sub), dim=1)[:, 1].cpu().numpy()
    fpr_v, tpr_v, ths_v = roc_curve(val_y_np, refit_val_probs)
    fold_th = float(ths_v[np.argmax(tpr_v - fpr_v)])

    # Test evaluation
    test_d = test_tri[:, 0].long().to(device)
    test_p = test_tri[:, 1].long().to(device)
    test_y_np = test_tri[:, 2].detach().cpu().numpy()

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    t_inf = time.perf_counter()
    with torch.no_grad():
        t_logits = model(test_d, test_p, graph_full)
        t_probs = F.softmax(t_logits, dim=1)[:, 1].cpu().numpy()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t_inf) * 1000.0

    acc = float(((t_probs >= fold_th) == test_y_np).mean())
    auc_v = float(roc_auc_score(test_y_np, t_probs))
    aupr_v = float(average_precision_score(test_y_np, t_probs))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        'y_true': test_y_np,
        'y_pred': t_probs,
        'acc': acc,
        'auc': auc_v,
        'aupr': aupr_v,
        'best_epoch': best_ep,
        'pretrain_sec': pretrain_sec,
        'fit_sec': fit_sec,
        'total_train_sec': pretrain_sec + fit_sec,
        'infer_ms': infer_ms,
        'wall_sec': time.perf_counter() - t_fold_start,
    }


# ---------------- Unified Runtime Benchmark (Table 3, Including Fold-Wise AVFE) ----------------
def sync_timer(device):
    if torch.cuda.is_available() and device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def time_avfe_single_fold(d_static, p_static, dp_train, device):
    """Measures exact fold-specific dynamic Jaccard/GIP + AVFE fusion runtime for GCNDIADTI."""

    class GraphConv(nn.Module):
        def __init__(self, inf, outf):
            super().__init__()
            self.w = nn.Parameter(torch.empty(inf, outf))
            self.b = nn.Parameter(torch.zeros(outf))
            nn.init.xavier_uniform_(self.w)

        def forward(self, a, x):
            return a @ (x @ self.w) + self.b

    def gip(prof):
        ns = (prof * prof).sum(1)
        g = 1.0 / ns.mean().clamp(min=1e-8)
        d2 = torch.clamp(ns.unsqueeze(0) + ns.unsqueeze(1) - 2.0 * (prof @ prof.T), min=0.0)
        return torch.exp(-g * d2)

    def knn(sim, k):
        _, idx = torch.topk(sim, k=min(k, sim.shape[0] - 1), dim=1)
        m = torch.zeros_like(sim).scatter_(1, idx, 1.0)
        s = sim * m
        return torch.maximum(s, s.T)

    def norm_adj(a):
        a = a + torch.eye(a.shape[0], device=device)
        d = torch.pow(a.sum(1), -0.5)
        d[torch.isinf(d)] = 0.0
        return d.unsqueeze(1) * a * d.unsqueeze(0)

    def avfe(sims, n):
        v = len(sims)
        g1, g2, g3 = GraphConv(512, 512).to(device), GraphConv(512, 512).to(device), GraphConv(512, 512).to(device)
        fc1, fc2 = nn.Linear(v, 5 * v).to(device), nn.Linear(5 * v, v).to(device)
        cnn = nn.Conv1d(v * 512, n, kernel_size=1).to(device)
        proj = nn.Linear(n, 512).to(device)
        with torch.no_grad():
            x = proj(torch.eye(n, device=device))
            embs = []
            for s in sims:
                sn = norm_adj(s)
                embs.append(F.relu(g3(sn, F.relu(g2(sn, F.relu(g1(sn, x)))))).unsqueeze(0))
            xm = torch.cat(embs, 0).view(1, v, n, 512)
            att = torch.sigmoid(fc2(F.relu(fc1(xm.mean(dim=(2, 3)))))).view(1, v, 1, 1)
            fe = cnn((xm * att).view(1, v * 512, n)).view(n, n).t()
            fs = torch.clamp((fe @ fe.t() + (fe @ fe.t()).T) / 2.0, 0.0, 1.0)
        return fs

    t0 = sync_timer(device)
    d_sims = [knn(v, 30) for v in d_static] + [knn(jaccard_sim(dp_train), 30), knn(gip(dp_train), 30)]
    p_sims = [knn(v, 50) for v in p_static] + [knn(jaccard_sim(dp_train.T), 50), knn(gip(dp_train.T), 50)]
    _ = avfe(d_sims, dp_train.shape[0])
    _ = avfe(p_sims, dp_train.shape[1])
    return sync_timer(device) - t0


class SimpleGCNLink(nn.Module):
    def __init__(self, in_dim=2220, hid=256):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hid)
        self.w2 = nn.Linear(hid, 128)
        self.cls = nn.Linear(256, 2)

    def forward(self, adj, feat, d_idx, p_idx, d_num=708):
        h = F.relu(self.w1(adj @ feat))
        h = F.relu(self.w2(adj @ h))
        return self.cls(torch.cat([h[d_idx], h[p_idx + d_num]], dim=1))


class SimpleGATLink(nn.Module):
    def __init__(self, in_dim=2220, hid=64, heads=4):
        super().__init__()
        self.heads = heads
        self.hid = hid
        self.proj = nn.Linear(in_dim, hid * heads, bias=False)
        self.att_l = nn.Parameter(torch.randn(1, heads, hid) * 0.05)
        self.att_r = nn.Parameter(torch.randn(1, heads, hid) * 0.05)
        self.cls = nn.Sequential(nn.Linear(hid * heads * 2, 128), nn.ELU(), nn.Linear(128, 2))

    def forward(self, adj_mask, feat, d_idx, p_idx, d_num=708):
        n = feat.shape[0]
        h = self.proj(feat).view(n, self.heads, self.hid)
        el = (h * self.att_l).sum(-1)
        er = (h * self.att_r).sum(-1)
        e = F.leaky_relu(el.unsqueeze(1) + er.unsqueeze(0), 0.2)
        mask = (adj_mask > 0).unsqueeze(-1)
        alpha = F.softmax(e.masked_fill(~mask, -1e9), dim=1)
        out = torch.einsum('ijh,jhd->ihd', alpha, h).reshape(n, -1)
        return self.cls(torch.cat([out[d_idx], out[p_idx + d_num]], dim=1))


class SimpleDTICNN(nn.Module):
    def __init__(self, in_dim=2220):
        super().__init__()
        self.dae = nn.Sequential(nn.Linear(in_dim, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.fc = nn.Sequential(nn.Linear(32 * 64, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x_pair):
        z = self.dae(x_pair).unsqueeze(1)
        c = self.conv(z).flatten(1)
        return self.fc(c)


class SimpleMMGCN(nn.Module):
    def __init__(self, n_d=708, n_p=1512, v_d=5, v_p=4, f=256):
        super().__init__()
        self.gd = nn.ModuleList([nn.Linear(n_d, f) for _ in range(v_d)])
        self.gp = nn.ModuleList([nn.Linear(n_p, f) for _ in range(v_p)])
        self.cnn_d = nn.Conv1d(v_d * f, f, 1)
        self.cnn_p = nn.Conv1d(v_p * f, f, 1)

    def forward(self, d_views, p_views):
        eye_d = torch.eye(d_views[0].shape[0], device=d_views[0].device)
        eye_p = torch.eye(p_views[0].shape[0], device=p_views[0].device)
        hd = torch.cat([F.relu(g(v @ eye_d)) for g, v in zip(self.gd, d_views)], dim=1).t().unsqueeze(0)
        hp = torch.cat([F.relu(g(v @ eye_p)) for g, v in zip(self.gp, p_views)], dim=1).t().unsqueeze(0)
        zd = self.cnn_d(hd).squeeze(0).t()
        zp = self.cnn_p(hp).squeeze(0).t()
        return zd @ zp.t()


def benchmark_dtinet_fold(d_views, p_views, dp_train, train_np, test_np, device):
    """DTINet: RWR across multi-views + SVD/DCA low-rank projection + bilinear IMC."""
    t0 = sync_timer(device)
    rwr_d = []
    for s in d_views:
        p = s / (s.sum(1, keepdim=True) + 1e-8)
        r = torch.eye(s.shape[0], device=device)
        eye = r.clone()
        for _ in range(5):
            r = 0.5 * (r @ p) + 0.5 * eye
        rwr_d.append(torch.log(r + 1e-6))
    rwr_p = []
    for s in p_views:
        p = s / (s.sum(1, keepdim=True) + 1e-8)
        r = torch.eye(s.shape[0], device=device)
        eye = r.clone()
        for _ in range(5):
            r = 0.5 * (r @ p) + 0.5 * eye
        rwr_p.append(torch.log(r + 1e-6))
    ud, _, _ = torch.linalg.svd(torch.cat(rwr_d, dim=1), full_matrices=False)
    up, _, _ = torch.linalg.svd(torch.cat(rwr_p, dim=1), full_matrices=False)
    xd, xp = ud[:, :100], up[:, :100]
    w = nn.Parameter(torch.zeros(100, 100, device=device))
    opt = torch.optim.Adam([w], lr=0.01)
    d_tr = torch.from_numpy(train_np[:, 0]).long().to(device)
    p_tr = torch.from_numpy(train_np[:, 1]).long().to(device)
    y_tr = torch.from_numpy(train_np[:, 2]).float().to(device)
    for _ in range(150):
        opt.zero_grad()
        pred = ((xd[d_tr] @ w) * xp[p_tr]).sum(1)
        loss = F.mse_loss(pred, y_tr) + 1e-3 * (w * w).sum()
        loss.backward()
        opt.step()
    train_sec = sync_timer(device) - t0

    t_i = sync_timer(device)
    with torch.no_grad():
        d_te = torch.from_numpy(test_np[:, 0]).long().to(device)
        p_te = torch.from_numpy(test_np[:, 1]).long().to(device)
        _ = ((xd[d_te] @ w) * xp[p_te]).sum(1)
    infer_ms = (sync_timer(device) - t_i) * 1000.0
    return train_sec, infer_ms


def main():
    parser = argparse.ArgumentParser(description='Unified Runtime Benchmark across Models')
    parser.add_argument('--dhdmp-root', default=str(DHDMP_ROOT), type=str)
    parser.add_argument('--out-dir', default=str(THIS_DIR / 'outputs'), type=str)
    parser.add_argument('--smoke', action='store_true')
    cli = parser.parse_args()

    dhdmp_root = Path(cli.dhdmp_root)
    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    cpu_name = platform.processor() or platform.machine()
    print(f"Hardware: GPU = {gpu_name} | CPU = {cpu_name}")

    emb_list, train_index, test_index, masked_DP, DP, D_list, P_list = torch.load(
        str(dhdmp_root / 'embed_index_adj_protein_drug_1to1_strict_repeat_0.pth'),
        map_location=device
    )
    raw_luo = CODE_ROOT / 'data' / 'dataset' / 'LuoDTI' / 'data'
    d_static, p_static = load_static_luo_views(raw_luo if raw_luo.exists() else dhdmp_root / 'dataset' / 'LuoDTI' / 'data', device)

    n_folds = 1 if cli.smoke else 5
    records = []

    def record_method(name, category, device_str, train_secs, infer_mss):
        tr_m, tr_s = float(np.mean(train_secs)), float(np.std(train_secs))
        in_m, in_s = float(np.mean(infer_mss)), float(np.std(infer_mss))
        records.append({
            'Model': name,
            'Category': category,
            'Device': device_str,
            'Single_Fold_Train_Sec_Mean': round(tr_m, 2),
            'Single_Fold_Train_Sec_Std': round(tr_s, 2),
            'Five_Fold_Total_Sec': round(tr_m * 5.0, 2),
            'Single_Fold_Infer_Ms_Mean': round(in_m, 2),
            'Single_Fold_Infer_Ms_Std': round(in_s, 2),
            'Train_Time_Formatted': f"{tr_m:.2f} ± {tr_s:.2f} s",
            'Infer_Time_Formatted': f"{in_m:.2f} ± {in_s:.2f} ms",
        })
        print(f"  [{name:18s}] Train = {tr_m:6.2f}s/fold | 5-Fold = {tr_m*5:6.1f}s | Infer = {in_m:6.2f}ms/fold", flush=True)

    # 1-3: Classical ML (RF, SVM, XGBoost)
    rf_tr, rf_in, svm_tr, svm_in, xgb_tr, xgb_in = [], [], [], [], [], []

    for f in range(n_folds):
        d_np = D_list[f].detach().cpu().numpy()
        p_np = P_list[f].detach().cpu().numpy()
        tr_np = train_index[f].detach().cpu().numpy()
        te_np = test_index[f].detach().cpu().numpy()
        X_tr = np.concatenate([d_np[tr_np[:, 0]], p_np[tr_np[:, 1]]], axis=1)
        y_tr = tr_np[:, 2].astype(int)
        X_te = np.concatenate([d_np[te_np[:, 0]], p_np[te_np[:, 1]]], axis=1)

        # RF
        t0 = time.perf_counter()
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
        rf_tr.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        _ = rf.predict_proba(X_te)[:, 1]
        rf_in.append((time.perf_counter() - t0) * 1000.0)

        # SVM
        t0 = time.perf_counter()
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        svm = SVC(probability=True, random_state=42).fit(X_tr_s, y_tr)
        svm_tr.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        _ = svm.predict_proba(sc.transform(X_te))[:, 1]
        svm_in.append((time.perf_counter() - t0) * 1000.0)

        # XGBoost
        t0 = time.perf_counter()
        gb = XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss', verbosity=0).fit(X_tr, y_tr)
        xgb_tr.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        _ = gb.predict_proba(X_te)[:, 1]
        xgb_in.append((time.perf_counter() - t0) * 1000.0)

    record_method('RF', 'Classical ML', 'CPU (Multi-core)', rf_tr, rf_in)
    record_method('SVM', 'Classical ML', 'CPU', svm_tr, svm_in)
    record_method('XGBoost', 'Classical ML', 'CPU (Multi-core)', xgb_tr, xgb_in)

    # 4: GCN (200 epochs standard full-graph training)
    gcn_tr, gcn_in = [], []
    for f in range(n_folds):
        adj = masked_DP[f].float() + torch.eye(2220, device=device)
        feat = emb_list[f].float()
        tr_t = train_index[f].long().to(device)
        te_t = test_index[f].long().to(device)
        m = SimpleGCNLink().to(device)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=5e-4)
        t0 = sync_timer(device)
        m.train()
        for _ in range(200):
            opt.zero_grad()
            loss = F.cross_entropy(m(adj, feat, tr_t[:, 0], tr_t[:, 1]), tr_t[:, 2])
            loss.backward()
            opt.step()
        gcn_tr.append(sync_timer(device) - t0)
        t0 = sync_timer(device)
        m.eval()
        with torch.no_grad():
            _ = m(adj, feat, te_t[:, 0], te_t[:, 1])
        gcn_in.append((sync_timer(device) - t0) * 1000.0)
    record_method('GCN', 'Homogeneous/Bipartite GNN', gpu_name, gcn_tr, gcn_in)

    # 5: GAT (100 epochs dense multi-head graph attention over 2220 nodes)
    gat_tr, gat_in = [], []
    gat_ep = 10 if cli.smoke else 100
    for f in range(n_folds):
        adj = masked_DP[f].float() + torch.eye(2220, device=device)
        feat = emb_list[f].float()
        tr_t = train_index[f].long().to(device)
        te_t = test_index[f].long().to(device)
        m = SimpleGATLink().to(device)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        t0 = sync_timer(device)
        m.train()
        for _ in range(gat_ep):
            opt.zero_grad()
            loss = F.cross_entropy(m(adj, feat, tr_t[:, 0], tr_t[:, 1]), tr_t[:, 2])
            loss.backward()
            opt.step()
        scale = 100.0 / gat_ep
        gat_tr.append((sync_timer(device) - t0) * scale)
        t0 = sync_timer(device)
        m.eval()
        with torch.no_grad():
            _ = m(adj, feat, te_t[:, 0], te_t[:, 1])
        gat_in.append((sync_timer(device) - t0) * 1000.0)
    record_method('GAT', 'Graph Attention Network', gpu_name, gat_tr, gat_in)

    # 6: DTI-CNN (RWR + Denoising Autoencoder + 1D-CNN, 80 epochs)
    cnn_tr, cnn_in = [], []
    for f in range(n_folds):
        d_adj, p_adj = D_list[f].float(), P_list[f].float()
        tr_t = train_index[f].long().to(device)
        te_t = test_index[f].long().to(device)
        t0 = sync_timer(device)
        X_tr = torch.cat([d_adj[tr_t[:, 0]], p_adj[tr_t[:, 1]]], dim=1)
        m = SimpleDTICNN().to(device)
        opt = torch.optim.Adam(m.parameters(), lr=5e-4)
        m.train()
        for _ in range(80):
            for idx in torch.split(torch.randperm(len(X_tr), device=device), 64):
                opt.zero_grad()
                loss = F.cross_entropy(m(X_tr[idx]), tr_t[idx, 2])
                loss.backward()
                opt.step()
        cnn_tr.append(sync_timer(device) - t0)
        t0 = sync_timer(device)
        m.eval()
        with torch.no_grad():
            X_te = torch.cat([d_adj[te_t[:, 0]], p_adj[te_t[:, 1]]], dim=1)
            _ = m(X_te)
        cnn_in.append((sync_timer(device) - t0) * 1000.0)
    record_method('DTI-CNN', 'Deep Feature + CNN', gpu_name, cnn_tr, cnn_in)

    # 7: DTINet (Multi-network RWR + DCA SVD + IMC)
    dti_tr, dti_in = [], []
    for f in range(n_folds):
        dp_tr = emb_list[f][:708, 708:].float()
        tr_s, in_m = benchmark_dtinet_fold(
            d_static, p_static, dp_tr,
            train_index[f].detach().cpu().numpy(),
            test_index[f].detach().cpu().numpy(),
            device
        )
        dti_tr.append(tr_s)
        dti_in.append(in_m)
    record_method('DTINet', 'Matrix Factorization / RWR', gpu_name, dti_tr, dti_in)

    # 8: GCNMDA (GCN + Conditional Random Field layer, 80 epochs)
    mda_tr, mda_in = [], []
    for f in range(n_folds):
        adj = masked_DP[f].float() + torch.eye(2220, device=device)
        feat = emb_list[f].float()
        tr_t = train_index[f].long().to(device)
        te_t = test_index[f].long().to(device)
        m = SimpleGCNLink(2220, 128).to(device)
        crf_w = nn.Parameter(torch.eye(128, device=device) * 0.1)
        opt = torch.optim.Adam(list(m.parameters()) + [crf_w], lr=1e-3)
        t0 = sync_timer(device)
        m.train()
        for _ in range(80):
            opt.zero_grad()
            h1 = F.relu(m.w1(adj @ feat))
            h_crf = adj @ (h1 @ crf_w)
            logits = m.cls(torch.cat([h_crf[tr_t[:, 0]], h_crf[tr_t[:, 1] + 708]], dim=1))
            loss = F.cross_entropy(logits, tr_t[:, 2])
            loss.backward()
            opt.step()
        mda_tr.append(sync_timer(device) - t0)
        t0 = sync_timer(device)
        m.eval()
        with torch.no_grad():
            h1 = F.relu(m.w1(adj @ feat))
            h_crf = adj @ (h1 @ crf_w)
            _ = m.cls(torch.cat([h_crf[te_t[:, 0]], h_crf[te_t[:, 1] + 708]], dim=1))
        mda_in.append((sync_timer(device) - t0) * 1000.0)
    record_method('GCNMDA', 'GCN + CRF Layer', gpu_name, mda_tr, mda_in)

    # 9: GraphCDA (Dual GCN Feature Extractor + RF Classifier, 100 epochs + RF)
    cda_tr, cda_in = [], []
    for f in range(n_folds):
        d_adj, p_adj = D_list[f].float(), P_list[f].float()
        dp_tr = emb_list[f][:708, 708:].float()
        tr_np = train_index[f].detach().cpu().numpy()
        te_np = test_index[f].detach().cpu().numpy()
        gd = nn.Sequential(nn.Linear(708, 256), nn.ReLU(), nn.Linear(256, 128)).to(device)
        gp = nn.Sequential(nn.Linear(1512, 256), nn.ReLU(), nn.Linear(256, 128)).to(device)
        opt = torch.optim.Adam(list(gd.parameters()) + list(gp.parameters()), lr=1e-3)
        eye_d = torch.eye(708, device=device)
        eye_p = torch.eye(1512, device=device)
        t0 = sync_timer(device)
        for _ in range(100):
            opt.zero_grad()
            zd = gd(d_adj @ eye_d)
            zp = gp(p_adj @ eye_p)
            loss = F.mse_loss(torch.sigmoid(zd @ zp.t()), dp_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            zd_np = gd(d_adj @ eye_d).cpu().numpy()
            zp_np = gp(p_adj @ eye_p).cpu().numpy()
        X_tr_c = np.concatenate([zd_np[tr_np[:, 0]], zp_np[tr_np[:, 1]]], axis=1)
        rf_c = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X_tr_c, tr_np[:, 2].astype(int))
        cda_tr.append(sync_timer(device) - t0)
        t0 = sync_timer(device)
        with torch.no_grad():
            zd_np = gd(d_adj @ eye_d).cpu().numpy()
            zp_np = gp(p_adj @ eye_p).cpu().numpy()
        X_te_c = np.concatenate([zd_np[te_np[:, 0]], zp_np[te_np[:, 1]]], axis=1)
        _ = rf_c.predict_proba(X_te_c)[:, 1]
        cda_in.append((sync_timer(device) - t0) * 1000.0)
    record_method('GraphCDA', 'Dual-GCN + RF', gpu_name, cda_tr, cda_in)

    # 10: MVGCN (Multi-view Neighborhood Information Aggregation GCN, 100 epochs)
    mv_tr, mv_in = [], []
    for f in range(n_folds):
        dp_tr = emb_list[f][:708, 708:].float()
        te_t = test_index[f].long().to(device)
        dv = d_static + [D_list[f].float()]
        pv = p_static + [P_list[f].float()]
        m = SimpleMMGCN(f=128).to(device)
        nia_d = nn.Linear(128, 128).to(device)
        nia_p = nn.Linear(128, 128).to(device)
        opt = torch.optim.Adam(list(m.parameters()) + list(nia_d.parameters()) + list(nia_p.parameters()), lr=1e-3)
        t0 = sync_timer(device)
        for _ in range(100):
            opt.zero_grad()
            sc = m(dv, pv)
            loss = F.mse_loss(sc, dp_tr)
            loss.backward()
            opt.step()
        mv_tr.append(sync_timer(device) - t0)
        t0 = sync_timer(device)
        with torch.no_grad():
            sc = m(dv, pv)
            _ = sc[te_t[:, 0], te_t[:, 1]]
        mv_in.append((sync_timer(device) - t0) * 1000.0)
    record_method('MVGCN', 'Multi-view NIA-GCN', gpu_name, mv_tr, mv_in)

    # 11: MMGCN (Multi-view GCN, 200 epochs full-matrix reconstruction)
    mm_tr, mm_in = [], []
    for f in range(n_folds):
        dp_tr = emb_list[f][:708, 708:].float()
        te_t = test_index[f].long().to(device)
        dv = d_static + [D_list[f].float()]
        pv = p_static + [P_list[f].float()]
        m = SimpleMMGCN().to(device)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        t0 = sync_timer(device)
        m.train()
        for _ in range(200):
            opt.zero_grad()
            sc = m(dv, pv)
            loss = F.mse_loss(sc, dp_tr)
            loss.backward()
            opt.step()
        mm_tr.append(sync_timer(device) - t0)
        t0 = sync_timer(device)
        m.eval()
        with torch.no_grad():
            sc = m(dv, pv)
            _ = sc[te_t[:, 0], te_t[:, 1]]
        mm_in.append((sync_timer(device) - t0) * 1000.0)
    record_method('MMGCN', 'Multi-view GCN', gpu_name, mm_tr, mm_in)

    # 9: MIDTI (Song et al., 2024 — ReGCN 100-ep pretrain + 4-graph GCN + 3-layer DIA)
    mid_tr, mid_in = [], []
    for f in range(n_folds):
        dp_tr = emb_list[f][:708, 708:].float()
        res = run_midti_one_fold(
            d_static, p_static, dp_tr, train_index[f], test_index[f], device,
            pretrain_epochs=20 if cli.smoke else 100,
            max_epochs=30 if cli.smoke else 300,
            patience=15 if cli.smoke else 40,
            seed=2021 + f
        )
        scale = 5.0 if cli.smoke else 1.0
        mid_tr.append(res['total_train_sec'] * scale)
        mid_in.append(res['infer_ms'])
    record_method('MIDTI', 'Multi-view GCN + Interactive Attn', gpu_name, mid_tr, mid_in)

    # 10: GCNDIADTI (Ours — fold-specific AVFE fusion + NAPGCN + 4x64 DIA + MLP)
    ours_tr, ours_avfe, ours_in = [], [], []
    cfg = make_cfg(max_epochs=6 if cli.smoke else 35)
    for f in range(n_folds):
        dp_tr = emb_list[f][:708, 708:].float()
        avfe_s = time_avfe_single_fold(d_static, p_static, dp_tr, device)
        res = run_one_fold_leakage_free(
            model_builder=lambda: GCNDIADTI(cfg),
            embed_fold=emb_list[f], adj_fold=masked_DP[f], d_adj=D_list[f], p_adj=P_list[f],
            train_tri=train_index[f], test_tri=test_index[f], cfg=cfg,
            fold_seed=42 + f, split_seed=1206 + f
        )
        ours_avfe.append(avfe_s)
        ours_tr.append(avfe_s + res['refit_sec'])
        ours_in.append(res['infer_ms'])
    record_method('GCNDIADTI (Ours)', 'AVFE + NAPGCN + Graph-Guided Multi-Subspace DIA', gpu_name, ours_tr, ours_in)

    out_csv = out_dir / ('runtime_smoke.csv' if cli.smoke else 'runtime_summary.csv')
    pd.DataFrame(records).to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"\n[DONE] Saved runtime comparison table to: {out_csv}")


if __name__ == '__main__':
    main()
