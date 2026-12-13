# Environment

Use Python 3.11. For GPU reproduction, install the PyTorch 2.7.1 CUDA 12.6 wheels before installing the project.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Core versions are pinned in `pyproject.toml`. The recipes use FP32 (`32-true`) with deterministic training enabled. The main runs use seed 42, and the four-frame VICReg example uses seed 43. The README gives the data paths and commands.
