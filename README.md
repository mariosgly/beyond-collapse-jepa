# Beyond Collapse

Train and score the active matter JEPA models reported in the paper. The `winner` recipe is **CNN + Attention with spatial-map prediction, SIGReg and InfoNCE**.

## Install

Use Python 3.11 and one NVIDIA GPU for paper runs. For CUDA 12.6 wheels, follow the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v271).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Use your existing [The Well active matter data](https://huggingface.co/datasets/polymathic-ai/active_matter), or download it with the Hugging Face CLI.

```bash
python -m pip install -U huggingface_hub
hf download polymathic-ai/active_matter --repo-type dataset --include 'data/*' --local-dir datasets/active_matter
data=datasets/active_matter
```

The dataset path points to the directory containing `data/train`, `data/valid`, and `data/test`.

## Train

```bash
python train.py --run winner --data "$data"
python train.py --list
python train.py --run matched-3d-map-infonce --data "$data"
```

`--list` shows each recipe and its paper table and checkpoint. Change `--run` to switch experiments. The matched runs in Table 2 report epoch 20 of a 30-epoch schedule. Checkpoints are saved every five epochs under `runs/<name>/`. Repeat the same command with `--resume` to continue from `last.ckpt`.

The optional resized-frame cache is shared across runs. Prepare it once, then pass `--cache .cache/frames` when training.

```bash
python prepare_cache.py --data-dir "$data" --cache-root .cache/frames
```

## Score

Use `runs/winner/epoch-30.ckpt` from training, or download the [reported winner checkpoint](https://drive.google.com/file/d/1zly0XLpin6E2LOzpy59vXkPFQsSwtt6k/view?usp=sharing) to that path. The command below loads the frozen encoder, exports clean embeddings, and runs the course scorer on validation and test.

```bash
python export_embeddings.py runs/winner/epoch-30.ckpt --data "$data" --output runs/winner/embeddings.npz --score
```

Add `--device cpu` for CPU inference.

The [environment file](ENV.md) and [baseline diff](baseline.diff) accompany the code. Baseline attribution is recorded in [PROVENANCE.json](PROVENANCE.json).
