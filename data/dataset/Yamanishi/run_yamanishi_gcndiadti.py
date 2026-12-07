import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parents[2]))

from model_all import GCNDIADTI
from parameters import make_cfg
from train_eval_protocol import (
    preprocess_bipartite_adj,
    run_5x5_experiment,
    run_one_fold_leakage_free,
)


SUBSETS = {
    'enzyme': {
        'folder': 'enzyme',
        'drug_num': 445,
        'protein_num': 664,
        'lr': 1e-4,
        'trans_scale': 1.0,
        'mask_prob': 0.0,
        'max_ep': 25,
    },
    'ion_channel': {
        'folder': 'ion_channel',
        'drug_num': 210,
        'protein_num': 204,
        'lr': 1e-4,
        'trans_scale': 1.0,
        'mask_prob': 0.0,
        'max_ep': 25,
    },
}


def gip_kernel(profile: torch.Tensor) -> torch.Tensor:
    p = profile.float()
    ns = (p * p).sum(dim=1)
    gamma = 1.0 / ns.mean().clamp(min=1e-8)
    dist_sq = torch.clamp(ns.unsqueeze(0) + ns.unsqueeze(1) - 2.0 * (p @ p.T), min=0.0)
    return torch.exp(-gamma * dist_sq)


def jaccard_from_profile(profile: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = profile.float()
    inter = p @ p.T
    diag = inter.diag()
    union = diag.unsqueeze(0) + diag.unsqueeze(1) - inter + eps
    return torch.clamp(inter / union, 0.0, 1.0)


def sym_norm_adj(adj: torch.Tensor) -> torch.Tensor:
    a = adj + torch.eye(adj.shape[0], device=adj.device, dtype=adj.dtype)
    d = torch.pow(a.sum(dim=1), -0.5)
    d[torch.isinf(d)] = 0.0
    return d.unsqueeze(1) * a * d.unsqueeze(0)


def resolve_subset_dir(subset_key: str, yama_root: Path) -> Path:
    folder = SUBSETS[subset_key]['folder']
    for base in [yama_root, THIS_DIR]:
        cand = base / folder
        if (cand / "Compound structure similarity matrix.txt").exists():
            return cand
    raise FileNotFoundError(f"Could not locate raw Yamanishi files for subset '{subset_key}' under {yama_root}")


def load_clean_yamanishi_sims(subset_dir: Path, drug_num: int, prot_num: int, device, return_dp: bool = False):
    adj_df = pd.read_csv(
        subset_dir / "Adjacency matrix of the gold standard drug-target interaction data.txt",
        sep=r"\s+", index_col=0,
    )
    if adj_df.shape == (prot_num, drug_num):
        drug_ids, prot_ids = list(adj_df.columns), list(adj_df.index)
        dp_np = adj_df.values.T.astype(np.float32)
    else:
        drug_ids, prot_ids = list(adj_df.index), list(adj_df.columns)
        dp_np = adj_df.values.astype(np.float32)

    d_df = pd.read_csv(subset_dir / "Compound structure similarity matrix.txt", sep=r"\s+", index_col=0)
    if set(drug_ids).issubset(set(d_df.index)):
        d_df = d_df.loc[drug_ids, drug_ids]
    p_df = pd.read_csv(subset_dir / "Protein sequence similarity matrix.txt", sep=r"\s+", index_col=0)
    if set(prot_ids).issubset(set(p_df.index)):
        p_df = p_df.loc[prot_ids, prot_ids]

    d_sim = torch.from_numpy(d_df.values.astype(np.float32)).to(device)
    p_sim = torch.from_numpy(p_df.values.astype(np.float32)).to(device)
    d_sim = torch.clamp((d_sim + d_sim.T) / 2.0, 0.0, 1.0)
    p_sim = torch.clamp((p_sim + p_sim.T) / 2.0, 0.0, 1.0)
    if return_dp:
        return d_sim, p_sim, torch.from_numpy(dp_np).to(device)
    return d_sim, p_sim


def build_1to1_splits_from_dp(dp: torch.Tensor, repeat: int, nfold: int = 5):
    gen = torch.Generator(device='cpu').manual_seed(1206 + repeat)
    dp_cpu = dp.detach().cpu()
    pos_idx = dp_cpu.nonzero()
    neg_all = (dp_cpu == 0).nonzero()
    neg_idx = neg_all[torch.randperm(len(neg_all), generator=gen)[:len(pos_idx)]]

    pos_idx = pos_idx[torch.randperm(len(pos_idx), generator=gen)]
    neg_idx = neg_idx[torch.randperm(len(neg_idx), generator=gen)]
    pos_folds = torch.arange(len(pos_idx)) % nfold
    neg_folds = torch.arange(len(neg_idx)) % nfold

    train_list, test_list = [], []
    for k in range(nfold):
        tr_p = pos_idx[pos_folds != k]
        te_p = pos_idx[pos_folds == k]
        tr_n = neg_idx[neg_folds != k]
        te_n = neg_idx[neg_folds == k]
        tr = torch.cat([
            torch.cat([tr_p, torch.ones(len(tr_p), 1, dtype=torch.long)], dim=1),
            torch.cat([tr_n, torch.zeros(len(tr_n), 1, dtype=torch.long)], dim=1),
        ], dim=0)
        te = torch.cat([
            torch.cat([te_p, torch.ones(len(te_p), 1, dtype=torch.long)], dim=1),
            torch.cat([te_n, torch.zeros(len(te_n), 1, dtype=torch.long)], dim=1),
        ], dim=0)
        train_list.append(tr[torch.randperm(len(tr), generator=gen)].to(dp.device))
        test_list.append(te[torch.randperm(len(te), generator=gen)].to(dp.device))
    return train_list, test_list


def ensure_clean_preprocessed(subset_key: str, yama_root: Path, out_dir: Path, device):
    meta = SUBSETS[subset_key]
    src_dir = resolve_subset_dir(subset_key, yama_root)

    bundled_prep = src_dir / 'preprocessed_clean'
    if all((bundled_prep / f'repeat_{r}.pth').exists() for r in range(5)):
        return bundled_prep

    prep_dir = out_dir / 'preprocessed_clean' / subset_key
    prep_dir.mkdir(parents=True, exist_ok=True)

    d_num, p_num = meta['drug_num'], meta['protein_num']
    d_chem, p_seq, dp_raw = load_clean_yamanishi_sims(src_dir, d_num, p_num, device, return_dp=True)

    for r in range(5):
        dst_file = prep_dir / f'repeat_{r}.pth'
        if dst_file.exists():
            continue
        orig_pth = src_dir / f'embed_index_adj_protein_drug_1to1_strict_repeat_{r}.pth'
        if orig_pth.exists():
            _, train_idx_list, test_idx_list, _, dp_orig, _, _ = torch.load(str(orig_pth), map_location=device)
            dp = dp_orig.detach().float().to(device)
        else:
            dp = dp_raw
            train_idx_list, test_idx_list = build_1to1_splits_from_dp(dp, repeat=r, nfold=5)

        emb_list, mdp_list, d_list, p_list = [], [], [], []
        for fold in range(5):
            tr_tri = train_idx_list[fold].detach().long().to(device)
            tr_pos = tr_tri[tr_tri[:, 2] == 1]
            dp_train = torch.zeros((d_num, p_num), device=device)
            dp_train[tr_pos[:, 0], tr_pos[:, 1]] = 1.0

            fold_d_raw = 0.5 * d_chem + 0.25 * jaccard_from_profile(dp_train) + 0.25 * gip_kernel(dp_train)
            fold_p_raw = 0.5 * p_seq + 0.25 * jaccard_from_profile(dp_train.T) + 0.25 * gip_kernel(dp_train.T)

            d_list.append(sym_norm_adj(fold_d_raw).detach())
            p_list.append(sym_norm_adj(fold_p_raw).detach())

            dp_norm = preprocess_bipartite_adj(dp_train)
            o1 = torch.zeros((d_num, d_num), device=device)
            o2 = torch.zeros((p_num, p_num), device=device)
            mdp_list.append(torch.cat([torch.cat([o1, dp_norm], 1), torch.cat([dp_norm.T, o2], 1)], 0).detach())
            emb_list.append(torch.cat([torch.cat([fold_d_raw, dp_train], 1), torch.cat([dp_train.T, fold_p_raw], 1)], 0).detach())

        torch.save([
            emb_list,
            [t.detach() for t in train_idx_list],
            [t.detach() for t in test_idx_list],
            mdp_list, dp, d_list, p_list
        ], str(dst_file))
        print(f"  [Preprocessed] {subset_key} repeat {r + 1}/5 -> {dst_file.name}", flush=True)

    return prep_dir


def main():
    parser = argparse.ArgumentParser(description='GCNDIADTI Evaluation on Yamanishi Subsets')
    parser.add_argument('--yamanishi-root', default=str(THIS_DIR), type=str)
    parser.add_argument('--out-dir', default=str(THIS_DIR / 'outputs'), type=str)
    parser.add_argument('--subset', default='all', choices=['all', 'enzyme', 'ion_channel'])
    parser.add_argument('--smoke', action='store_true')
    cli = parser.parse_args()

    yama_root = Path(cli.yamanishi_root)
    out_dir = Path(cli.out_dir)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    keys = ['enzyme', 'ion_channel'] if cli.subset == 'all' else [cli.subset]

    if cli.smoke:
        for k in keys:
            meta = SUBSETS[k]
            prep_dir = ensure_clean_preprocessed(k, yama_root, out_dir, device)
            cfg = make_cfg(
                drug_num=meta['drug_num'], protein_num=meta['protein_num'],
                learning_rate=meta['lr'], trans_lr_scale=meta['trans_scale'],
                target_edge_mask_prob=meta['mask_prob'], max_epochs=meta['max_ep'],
            )
            emb, tr, te, mdp, dp, dl, pl = torch.load(str(prep_dir / 'repeat_0.pth'), map_location=device)
            accs, aucs, auprs = [], [], []
            for f in range(5):
                res = run_one_fold_leakage_free(
                    model_builder=lambda c=cfg: GCNDIADTI(c),
                    embed_fold=emb[f], adj_fold=mdp[f], d_adj=dl[f], p_adj=pl[f],
                    train_tri=tr[f], test_tri=te[f], cfg=cfg, fold_seed=42 + f, split_seed=1206 + f
                )
                accs.append(res['acc'])
                aucs.append(res['auc'])
                auprs.append(res['aupr'])
            print(f"[Repeat 0 5-Fold - {k}] ACC={np.mean(accs):.4f} | AUC={np.mean(aucs):.4f} | AUPR={np.mean(auprs):.4f}")
        return

    summaries = []
    for k in keys:
        meta = SUBSETS[k]
        prep_dir = ensure_clean_preprocessed(k, yama_root, out_dir, device)
        cfg = make_cfg(
            drug_num=meta['drug_num'],
            protein_num=meta['protein_num'],
            num_tokens=4,
            token_dim=64,
            attention_heads=4,
            interaction_layer_depth=1,
            learning_rate=meta['lr'],
            trans_lr_scale=meta['trans_scale'],
            attention_dropout=0.3,
            target_edge_mask_prob=meta['mask_prob'],
            max_epochs=meta['max_ep'],
        )
        data_fn = lambda r, pd_dir=prep_dir: str(pd_dir / f'repeat_{r}.pth')
        s = run_5x5_experiment(
            tag=f'GCNDIADTI_Yamanishi_{k}',
            model_builder=lambda c=cfg: GCNDIADTI(c),
            data_path_fn=data_fn,
            cfg=cfg,
            out_dir=str(out_dir),
            num_repeats=5,
            num_folds=5,
            save_checkpoints=False,
        )
        if s is not None:
            summaries.append(s)

    if summaries:
        out_table = out_dir / 'yamanishi_summary.csv'
        pd.DataFrame(summaries).to_csv(out_table, index=False, encoding='utf-8-sig')
        print(f"\nSaved Yamanishi summary to: {out_table}")


if __name__ == '__main__':
    main()
