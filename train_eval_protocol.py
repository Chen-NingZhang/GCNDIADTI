import os
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_bipartite_adj(adj):
    row_sum = torch.sum(adj, dim=1) + 1e-8
    col_sum = torch.sum(adj, dim=0) + 1e-8
    return adj * torch.pow(row_sum, -0.5).unsqueeze(1) * torch.pow(col_sum, -0.5).unsqueeze(0)


def mask_pairs_in_graph(full_embed, pairs_tri, drug_num, prot_num):
    device = full_embed.device
    emb = full_embed.clone()
    dp = emb[:drug_num, drug_num:drug_num + prot_num].clone()
    pos = pairs_tri[pairs_tri[:, 2] == 1]
    if len(pos) > 0:
        dp[pos[:, 0].long(), pos[:, 1].long()] = 0.0
    emb[:drug_num, drug_num:] = dp
    emb[drug_num:, :drug_num] = dp.T
    dp_norm = preprocess_bipartite_adj(dp)
    o1 = torch.zeros(drug_num, drug_num, device=device)
    o2 = torch.zeros(prot_num, prot_num, device=device)
    adj = torch.cat([torch.cat([o1, dp_norm], dim=1), torch.cat([dp_norm.T, o2], dim=1)], dim=0)
    return emb, adj


def stratified_split(train_tri, val_ratio=0.10, seed=1206):
    rng = np.random.RandomState(seed)
    tri_np = train_tri.detach().cpu().numpy()
    pos_idx = np.where(tri_np[:, 2] == 1)[0]
    neg_idx = np.where(tri_np[:, 2] == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    nvp = max(1, int(round(len(pos_idx) * val_ratio)))
    nvn = max(1, int(round(len(neg_idx) * val_ratio)))
    val_i = np.concatenate([pos_idx[:nvp], neg_idx[:nvn]])
    sub_i = np.concatenate([pos_idx[nvp:], neg_idx[nvn:]])
    rng.shuffle(val_i)
    rng.shuffle(sub_i)
    return train_tri[sub_i], train_tri[val_i]


def select_validation_threshold(y_true, y_prob):
    fpr, tpr, ths = roc_curve(y_true, y_prob)
    j = tpr - fpr
    valid = (ths >= 0.15) & (ths <= 0.85)
    if np.any(valid):
        jv, tv = j[valid], ths[valid]
        return float(np.median(tv[jv >= np.max(jv) - 0.01]))
    return 0.5


class PairDataset(Dataset):
    def __init__(self, tri):
        self.tri = tri

    def __getitem__(self, idx):
        return self.tri[idx, 0], self.tri[idx, 1], self.tri[idx, 2]

    def __len__(self):
        return self.tri.shape[0]


def make_optimizer_and_schedulers(net, cfg):
    tp = [p for n, p in net.named_parameters() if ("transformer" in n or "ctx_" in n)]
    op = [p for n, p in net.named_parameters() if not ("transformer" in n or "ctx_" in n)]
    param_groups = [{'params': op, 'lr': cfg.learning_rate}]
    if len(tp) > 0:
        param_groups.append({'params': tp, 'lr': cfg.learning_rate * cfg.trans_lr_scale})
    opt = torch.optim.Adam(param_groups, weight_decay=cfg.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=max(1, cfg.max_epochs - cfg.warmup_epochs))
    warm = LambdaLR(opt, lr_lambda=lambda e: (e + 1) / (cfg.warmup_epochs + 1) if e < cfg.warmup_epochs else 1.0)
    return opt, sched, warm


def train_one_epoch_masked(net, loader, embeds_base, adj_base, D_adj, P_adj, opt, crit, cfg, device):
    net.train()
    mask_prob = cfg.target_edge_mask_prob
    drug_num = cfg.drug_num
    for x1, x2, y in loader:
        x1, x2, y = x1.long().to(device), x2.long().to(device), y.long().to(device)
        if mask_prob > 0:
            pos_m = (y == 1) & (torch.rand_like(y.float()) < mask_prob)
        else:
            pos_m = torch.zeros_like(y, dtype=torch.bool)

        if pos_m.any():
            r_b = x1[pos_m]
            c_b = x2[pos_m] + drug_num
            embeds_b = embeds_base.clone()
            adj_b = adj_base.clone()
            embeds_b[r_b, c_b] = 0.0
            embeds_b[c_b, r_b] = 0.0
            adj_b[r_b, c_b] = 0.0
            adj_b[c_b, r_b] = 0.0
        else:
            embeds_b, adj_b = embeds_base, adj_base

        out = net(x1, x2, embeds_b, adj_b, D_adj, P_adj)
        loss = crit(out, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()


def eval_logits_and_probs(net, loader, embeds, adj, D_adj, P_adj, device):
    net.eval()
    logits_list, ys_list = [], []
    if torch.cuda.is_available() and device.type == 'cuda':
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for x1, x2, y in loader:
            out = net(x1.long().to(device), x2.long().to(device), embeds, adj, D_adj, P_adj)
            logits_list.append(out.cpu())
            ys_list.append(y.cpu())
    if torch.cuda.is_available() and device.type == 'cuda':
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    logits = torch.cat(logits_list, dim=0)
    ys = torch.cat(ys_list, dim=0)
    probs = torch.softmax(logits, dim=1)[:, 1].numpy()
    return logits, probs, ys.numpy(), infer_ms


def run_one_fold_leakage_free(model_builder, embed_fold, adj_fold, d_adj, p_adj,
                              train_tri, test_tri, cfg, fold_seed, split_seed,
                              save_ckpt_path=None, save_pred_path=None):
    device = torch.device(cfg.device)
    t_total_start = time.perf_counter()

    set_all_seeds(fold_seed)
    sub_tri, val_tri = stratified_split(train_tri, val_ratio=cfg.val_ratio, seed=split_seed)

    embeds_full = embed_fold.detach().float().to(device)
    adj_full = adj_fold.detach().float().to(device)
    D_adj = d_adj.detach().float().to(device)
    P_adj = p_adj.detach().float().to(device)
    embeds_sub, adj_sub = mask_pairs_in_graph(embeds_full, val_tri, cfg.drug_num, cfg.protein_num)

    sub_ld = DataLoader(PairDataset(sub_tri), cfg.batch_size, shuffle=True)
    val_ld = DataLoader(PairDataset(val_tri), cfg.batch_size, shuffle=False)
    full_ld = DataLoader(PairDataset(train_tri), cfg.batch_size, shuffle=True)
    test_ld = DataLoader(PairDataset(test_tri), cfg.batch_size, shuffle=False)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    net_v = model_builder().to(device)
    opt_v, sch_v, wrm_v = make_optimizer_and_schedulers(net_v, cfg)
    best_v_auc, best_ep, best_vp, best_vy = -1.0, 12, None, None
    no_imp = 0

    for ep in range(cfg.max_epochs):
        train_one_epoch_masked(net_v, sub_ld, embeds_sub, adj_sub, D_adj, P_adj, opt_v, crit, cfg, device)
        _, vp, vy, _ = eval_logits_and_probs(net_v, val_ld, embeds_sub, adj_sub, D_adj, P_adj, device)
        v_auc = roc_auc_score(vy, vp)
        if ep >= 5 and v_auc > best_v_auc + 1e-4:
            best_v_auc, best_ep, best_vp, best_vy = v_auc, ep + 1, vp, vy
            no_imp = 0
        elif ep >= 10:
            no_imp += 1
            if no_imp >= cfg.patience:
                break
        (wrm_v if ep < cfg.warmup_epochs else sch_v).step()

    val_th = select_validation_threshold(best_vy, best_vp)
    del net_v

    set_all_seeds(fold_seed)
    net = model_builder().to(device)
    opt_f, sch_f, wrm_f = make_optimizer_and_schedulers(net, cfg)
    if torch.cuda.is_available() and device.type == 'cuda':
        torch.cuda.synchronize(device)
    t_fit_start = time.perf_counter()
    for ep in range(best_ep):
        train_one_epoch_masked(net, full_ld, embeds_full, adj_full, D_adj, P_adj, opt_f, crit, cfg, device)
        (wrm_f if ep < cfg.warmup_epochs else sch_f).step()
    if torch.cuda.is_available() and device.type == 'cuda':
        torch.cuda.synchronize(device)
    refit_sec = time.perf_counter() - t_fit_start

    if save_ckpt_path is not None:
        os.makedirs(os.path.dirname(save_ckpt_path), exist_ok=True)
        torch.save(net.state_dict(), save_ckpt_path)

    _, refit_vp, refit_vy, _ = eval_logits_and_probs(
        net, val_ld, embeds_sub, adj_sub, D_adj, P_adj, device
    )
    fpr_rv, tpr_rv, ths_rv = roc_curve(refit_vy, refit_vp)
    val_th = float(ths_rv[np.argmax(tpr_rv - fpr_rv)])

    test_logits, test_probs, test_ys, infer_ms = eval_logits_and_probs(
        net, test_ld, embeds_full, adj_full, D_adj, P_adj, device
    )
    if save_pred_path is not None:
        os.makedirs(os.path.dirname(save_pred_path), exist_ok=True)
        torch.save((test_logits, torch.from_numpy(test_ys)), save_pred_path)

    acc = float(((test_probs >= val_th) == test_ys).mean())
    acc_05 = float(((test_probs >= 0.5) == test_ys).mean())
    auc_v = float(roc_auc_score(test_ys, test_probs))
    aupr_v = float(average_precision_score(test_ys, test_probs))
    total_sec = time.perf_counter() - t_total_start

    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        'acc': acc,
        'acc_05': acc_05,
        'auc': auc_v,
        'aupr': aupr_v,
        'best_epoch': int(best_ep),
        'val_auc': float(best_v_auc),
        'val_th': float(val_th),
        'refit_sec': float(refit_sec),
        'total_sec': float(total_sec),
        'infer_ms': float(infer_ms),
    }


def run_5x5_experiment(tag, model_builder, data_path_fn, cfg, out_dir,
                       num_repeats=5, num_folds=5, save_checkpoints=False):
    os.makedirs(out_dir, exist_ok=True)
    folds_csv = os.path.join(out_dir, f'{tag}_folds.csv')
    repeats_csv = os.path.join(out_dir, f'{tag}_repeats.csv')
    summary_csv = os.path.join(out_dir, f'{tag}_summary.csv')

    if os.path.exists(folds_csv):
        done_df = pd.read_csv(folds_csv)
        fold_records = done_df.to_dict('records')
    else:
        fold_records = []

    done_keys = {(int(r['repeat']), int(r['fold'])) for r in fold_records}
    device = torch.device(cfg.device)

    print(f"\n[{tag}] Running {num_repeats} x {num_folds}-fold cross-validation")
    for repeat in range(num_repeats):
        missing_folds = [f for f in range(num_folds) if (repeat, f) not in done_keys]
        if not missing_folds:
            print(f"[{tag}] Repeat {repeat + 1}/{num_repeats}: already completed, skipping.")
            continue

        data_path = data_path_fn(repeat)
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Preprocessed data file not found: {data_path}")

        embed_list, train_index, test_index, masked_DP, DP, D_list, P_list = torch.load(
            data_path, map_location=device
        )

        for fold in range(num_folds):
            if (repeat, fold) in done_keys:
                continue

            pred_path = os.path.join(out_dir, 'predictions', tag, f'repeat_{repeat}', f'fold_{fold}')
            ckpt_path = (
                os.path.join(out_dir, 'checkpoints', tag, f'repeat_{repeat}', f'fold_{fold}_best.pth')
                if save_checkpoints else None
            )

            d_adj_fold = D_list[fold] if isinstance(D_list, (list, tuple)) else embed_list[fold][:cfg.drug_num, :cfg.drug_num]
            p_adj_fold = P_list[fold] if isinstance(P_list, (list, tuple)) else embed_list[fold][cfg.drug_num:, cfg.drug_num:]

            res = run_one_fold_leakage_free(
                model_builder=model_builder,
                embed_fold=embed_list[fold],
                adj_fold=masked_DP[fold],
                d_adj=d_adj_fold,
                p_adj=p_adj_fold,
                train_tri=train_index[fold],
                test_tri=test_index[fold],
                cfg=cfg,
                fold_seed=42 + repeat * 10 + fold,
                split_seed=1206 + repeat * 100 + fold,
                save_ckpt_path=ckpt_path,
                save_pred_path=pred_path,
            )

            row = {'tag': tag, 'repeat': repeat, 'fold': fold, **res}
            fold_records.append(row)
            done_keys.add((repeat, fold))
            pd.DataFrame(fold_records).to_csv(folds_csv, index=False)

            print(
                f"  [{tag}] R{repeat + 1}-F{fold + 1} (epoch={res['best_epoch']:2d}, th={res['val_th']:.3f}) -> "
                f"ACC={res['acc']:.4f} | AUC={res['auc']:.4f} | AUPR={res['aupr']:.4f} "
                f"(fit={res['refit_sec']:.1f}s, infer={res['infer_ms']:.1f}ms)",
                flush=True,
            )

    df_all = pd.DataFrame(fold_records)
    rep_rows = []
    for repeat in range(num_repeats):
        sub = df_all[df_all['repeat'] == repeat]
        if len(sub) == num_folds:
            rep_rows.append({
                'tag': tag,
                'repeat': repeat + 1,
                'ACC': float(sub['acc'].mean()),
                'AUC': float(sub['auc'].mean()),
                'AUPR': float(sub['aupr'].mean()),
                'refit_sec_mean': float(sub['refit_sec'].mean()),
                'infer_ms_mean': float(sub['infer_ms'].mean()),
            })
    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(repeats_csv, index=False)

    if len(df_rep) > 0:
        summary = {
            'Model_Variant': tag,
            'Num_Repeats': len(df_rep),
            'ACC_mean': float(df_rep['ACC'].mean()),
            'ACC_std': float(df_rep['ACC'].std(ddof=0)),
            'AUC_mean': float(df_rep['AUC'].mean()),
            'AUC_std': float(df_rep['AUC'].std(ddof=0)),
            'AUPR_mean': float(df_rep['AUPR'].mean()),
            'AUPR_std': float(df_rep['AUPR'].std(ddof=0)),
            'ACC_formatted': f"{df_rep['ACC'].mean():.4f} ± {df_rep['ACC'].std(ddof=0):.4f}",
            'AUC_formatted': f"{df_rep['AUC'].mean():.4f} ± {df_rep['AUC'].std(ddof=0):.4f}",
            'AUPR_formatted': f"{df_rep['AUPR'].mean():.4f} ± {df_rep['AUPR'].std(ddof=0):.4f}",
            'Avg_Fold_Train_Sec': float(df_rep['refit_sec_mean'].mean()),
            'Avg_Fold_Infer_Ms': float(df_rep['infer_ms_mean'].mean()),
        }
        pd.DataFrame([summary]).to_csv(summary_csv, index=False, encoding='utf-8-sig')
        print(
            f"\n[{tag}] Summary ({len(df_rep)}x{num_folds} CV): "
            f"ACC = {summary['ACC_formatted']} | "
            f"AUC = {summary['AUC_formatted']} | "
            f"AUPR = {summary['AUPR_formatted']} "
            f"(Train={summary['Avg_Fold_Train_Sec']:.2f}s/fold, Infer={summary['Avg_Fold_Infer_Ms']:.2f}ms/fold)\n",
            flush=True,
        )
        return summary
    return None
