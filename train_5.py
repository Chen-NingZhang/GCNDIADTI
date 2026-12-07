import argparse
from pathlib import Path
from parameters import make_cfg
from model_all import GCNDIADTI
from train_eval_protocol import run_5x5_experiment


def main():
    here = Path(__file__).resolve().parent
    default_data = here / "Data files" if (here / "Data files").exists() else here
    parser = argparse.ArgumentParser(description="GCNDIADTI 5x5-Fold CV on Luo Dataset")
    parser.add_argument("--data-dir", default=str(default_data), type=str)
    parser.add_argument("--out-dir", default=str(here / "outputs"), type=str)
    cli = parser.parse_args()

    cfg = make_cfg(
        drug_num=708,
        protein_num=1512,
        num_tokens=4,
        token_dim=64,
        attention_heads=4,
        interaction_layer_depth=1,
        learning_rate=5e-5,
        attention_dropout=0.3,
    )
    data_dir = Path(cli.data_dir)
    run_5x5_experiment(
        tag="GCNDIADTI_Luo_Main",
        model_builder=lambda: GCNDIADTI(cfg),
        data_path_fn=lambda r: str(data_dir / f"embed_index_adj_protein_drug_1to1_strict_repeat_{r}.pth"),
        cfg=cfg,
        out_dir=cli.out_dir,
        num_repeats=5,
        num_folds=5,
        save_checkpoints=True,
    )


if __name__ == "__main__":
    main()
