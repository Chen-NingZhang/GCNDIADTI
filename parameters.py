import argparse
from types import SimpleNamespace
import torch


DEFAULT_PARAMS = dict(
    drug_num=708,
    protein_num=1512,
    latdim=2220,
    gnn_layer=2,
    droprate=0.4,
    num_tokens=4,
    token_dim=64,
    attention_heads=4,
    head_dim=16,
    embed_dropout=0.4,
    attention_dropout=0.3,
    interaction_layer_depth=1,
    mlp_dim=256,
    fusion_dropout=0.4,
    classifier_dropout=0.5,
    label_smoothing=0.1,
    learning_rate=5e-5,
    trans_lr_scale=0.5,
    weight_decay=1e-4,
    batch_size=64,
    max_epochs=35,
    warmup_epochs=2,
    patience=12,
    target_edge_mask_prob=0.5,
    val_ratio=0.10,
    drug_knn_k=30,
    protein_knn_k=50,
    device='cuda:0' if torch.cuda.is_available() else 'cpu',
)


def make_cfg(**overrides):
    if 'depth_interact_attention' in overrides and 'interaction_layer_depth' not in overrides:
        overrides['interaction_layer_depth'] = overrides.pop('depth_interact_attention')
    else:
        overrides.pop('depth_interact_attention', None)
    params = DEFAULT_PARAMS.copy()
    params.update(overrides)
    params['latdim'] = params['drug_num'] + params['protein_num']
    params['head_dim'] = max(1, params['token_dim'] // params['attention_heads'])
    return SimpleNamespace(**params)


def build_arg_parser(description='GCNDIADTI Parameters'):
    parser = argparse.ArgumentParser(description=description)
    for k, v in DEFAULT_PARAMS.items():
        parser.add_argument(f'--{k}', default=v, type=type(v))
    return parser


args = make_cfg()
