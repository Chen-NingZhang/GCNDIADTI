# GCNDIADTI

Official PyTorch implementation of **GCNDIADTI: Graph Convolutional Networks and Deep Interactive Attention Module for Drug-Target Interaction Prediction**.

## Overview

GCNDIADTI integrates multi-source biomedical similarity networks and known drug-target interactions (DTIs) for DTI prediction through three components:
1. **Attentive View Fusion Encoder (AVFE)** for fold-specific multi-view similarity integration during preprocessing without test-set leakage;
2. **Neighborhood-Aware Parallel & Cross-Coupled GCN (`NAPGCN`)** for multi-hop homogeneous and heterogeneous topological representation learning;
3. **Deep Interactive Attention (`InterT`)** with multi-subspace tokenization ($4 \times 64$), graph-guided cross-attention, and gated residual fusion for drug-target interaction modeling.

## Repository Structure

```text
GCNDIADTI/
├── data/
│   └── dataset/
│       ├── LuoDTI/data/                  # Multi-source Luo benchmark raw matrices
│       └── Yamanishi/                    # Yamanishi Enzyme & Ion Channel benchmarks
│           ├── enzyme/
│           ├── ion_channel/
│           └── run_yamanishi_gcndiadti.py
├── data_process_5.py                     # Fold-specific multi-view preprocessing & AVFE fusion (Luo)
├── Model517.py                           # NAPGCN, neighbor integration, and MLP classifier
├── Transformer.py                        # Multi-subspace Deep Interactive Attention module
├── model_all.py                          # Full GCNDIADTI architecture
├── parameters.py                         # Default model and training hyperparameters
├── train_eval_protocol.py                # Two-stage cross-validation training & evaluation engine
├── train_5.py                            # Main 5x5-fold cross-validation runner (Luo)
├── run_runtime_benchmark.py              # Per-fold training (incl. dynamic views + AVFE) & inference timing
├── requirements.txt                      # Python package dependencies
└── LICENSE                               # MIT License
```

## Requirements

Install dependencies (Python >= 3.8, PyTorch with CUDA recommended):

```bash
pip install -r requirements.txt
```

## Usage

### 1. Luo Benchmark (5 Repetitions of 5-Fold Cross-Validation)

Generate the fold-specific preprocessed data tensors from `data/dataset/LuoDTI/data/`:

```bash
python data_process_5.py
```

Run 5 repetitions of 5-fold cross-validation:

```bash
python train_5.py
```

### 2. Yamanishi Benchmarks (Enzyme & Ion Channel)

Run 5 repetitions of 5-fold cross-validation on the Yamanishi Enzyme and Ion Channel datasets:

```bash
python data/dataset/Yamanishi/run_yamanishi_gcndiadti.py
```

### 3. Runtime Efficiency Benchmark

Measure per-fold training runtime (including dynamic similarity construction and AVFE fusion for GCNDIADTI) and inference latency across compared methods (note: please run `python data_process_5.py` in Step 1 first to generate the fold-specific preprocessed `.pth` files):

```bash
python run_runtime_benchmark.py
```

## Data Sources

- **Luo Dataset**: Luo et al., *Nature Communications*, 2017 ([https://github.com/luoyunan/DTINet](https://github.com/luoyunan/DTINet), DOI: `10.1038/s41467-017-00680-8`)
- **Yamanishi Dataset**: Yamanishi et al., *Bioinformatics*, 2008 (DOI: `10.1093/bioinformatics/btn162`)

## License

This project is released under the [MIT License](LICENSE).
