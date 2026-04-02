
# SpaRe: SpaRe: Efficient Multimodal Spatial Reasoning via Spectral Compression and Shared–Residual Factorization

This repository contains the implementation of **SpaRe** (Cosine-Compressed Shared–Residual Factorization), built on top of the **Anole** multimodal LLM and the **MVoT** interleaved visual–text reasoning framework.

SpaRe enables **efficient multi-hop multimodal reasoning** by:
- Compressing intermediate visual thoughts in the **cosine domain**
- Caching **shared semantics once**
- Preserving **lightweight modality-specific residual evidence**

SpaRe is primarily an **inference-time KV-cache management method**:
- It does **not** modify transformer attention kernels
- It can be applied **without retraining the backbone**

It includes:
- A baseline Anole training script (`traino.py`) with DeepSpeed ZeRO-3
- SpaRe modules (`model_utils/spare/`) for cosine compression and shared–residual factorization
- A SpaRe driver (`train_SpaRe.py`) enabling SpaRe decoding during evaluation/prediction
- Utilities and configs for spatial reasoning benchmarks (Maze / MiniBehavior / FrozenLake)

---

## 1. Repository Structure

At the top level:

```text
SpaRe/
├── cfg/                         # YAML / config files (model, data, deepspeed, etc.)
├── model_utils/
│   ├── cosre/                   # Core SpaRe implementation
│   │   ├── __init__.py
│   │   ├── config.py            # SpaReConfig dataclass
│   │   ├── controller.py        # SpaRe controller (prefix construction)
│   │   ├── cosine_codec.py      # Blockwise cosine transform + quantization
│   │   ├── shared_residual.py   # Shared–residual semantic factorization
│   │   └── hooks.py             # Generation-time hooks (prefix injection)
│   ├── logging.py               # Logging helpers
│   └── wrapped_visualizer.py    # Optional visualization / debugging utilities
├── prompt/                      # Prompt templates and instruction formats
├── utils/                       # Common utilities (data loading, evaluation)
│   └── trainer/
│       └── CustomizeSeq2SeqTrainer.py
├── traino.py                    # Baseline Anole training (no SpaRe)
├── train_SpaRe.py               # SpaRe driver (baseline + SpaRe decoding)
├── traino.sh                    # Baseline launcher
├── train_SpaRe.sh               # SpaRe launcher
├── requirements.txt             # Full dependency list
├── requirements_clean.txt       # Minimal dependency list
└── README.md                    # This file

````

---

## 2. Environment Setup


We recommend **conda** with **Python 3.10**.

```bash
conda create -n SpaRe python=3.10 -y
conda activate SpaRe

pip install torch==2.4.0
pip install -r requirements.txt --user
# or minimal:
# pip install -r requirements_clean.txt --user
```

**Hardware:** Experiments are typically run on multi-GPU systems (e.g., **4× H100**).
NCCL and DeepSpeed must be available for `torchrun`.

---

## 3. Data Preparation

After unpacking `data-samples.zip`:

```text
~/Datasets/data-samples/
├── frozenlake-datasets/
├── maze-datasets/
└── minibehavior-dataset/
```

Set:

```bash
DATA_ROOT=~/Data/datasets/data-samples
```

### Maze datasets

```text
${DATA_ROOT}/maze-datasets/
├── grid3/
├── grid3_paths.json
├── grid4/
├── grid4_paths.json
├── grid5/
├── grid5_paths.json
├── grid6/
└── grid6_paths.json
```

* `grid*/` contain rendered frames and metadata
* `*_paths.json` store ground-truth trajectories

Processed datasets are referenced via:

```bash
--data interleaved_maze
--data_dir ${DATA_ROOT}
```

Expected layout:

```text
${DATA_ROOT}/interleaved_maze/
├── train.jsonl
├── val.jsonl
├── images/
└── ...
```

---

## 4. Step 1 – Baseline Anole Training (No SpaRe)

```bash
torchrun --nproc_per_node=4 traino.py \
  --model anole \
  --data interleaved_maze \
  --data_dir ${DATA_ROOT} \
  --decoder_type anole \
  --do_train \
  --do_eval \
  --cfg_path cfg \
  --output outputs/anole7b_zero3_4gpusoutput \
  --report_to none \
  --train_bz 2 \
  --val_bz 2 \
  --grad_acc 32 \
  --image_seq_length 1024 \
  --note "anole7b_zero3_4gpus_"
```

Checkpoint produced at:

```text
outputs/anole7b_zero3_4gpusoutput/
```

---

## 5. Step 2 – SpaRe Evaluation / Prediction

Enable SpaRe during inference:

```bash
torchrun --nproc_per_node=4 train_SpaRe.py \
  --model anole \
  --data interleaved_maze \
  --data_dir ${DATA_ROOT} \
  --decoder_type anole \
  --image_seq_length 1024 \
  --input_format anole \
  --do_eval \
  --cfg_path cfg \
  --output outputs/cosre-anole7b-maze \
  --note "cosre-maze-" \
  --report_to none \
  --model_ckpt outputs/anole7b_zero3_4gpusoutput \
  --load_last_checkpoint \
  --enable_SpaRe \
  --cosre_block 8 \
  --cosre_keep_h 4 \
  --cosre_keep_w 4 \
  --cosre_slots 32 \
  --cosre_base_delta 0.5
```

### SpaRe-specific flags

* `--enable_SpaRe`
  Enable SpaRe decoding.

* `--cosre_block`
  Cosine block size `b`.

* `--cosre_keep_h`, `--cosre_keep_w`
  Low-frequency spatial retention per block.

* `--cosre_slots`
  Number of shared semantic slots `K`.

* `--cosre_base_delta`
  Base quantization step.

---


