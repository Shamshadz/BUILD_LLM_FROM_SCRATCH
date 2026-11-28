# Run Chapter 7 on Google Colab

This guide runs `ch07.ipynb` directly on a free Colab GPU and saves the trained checkpoint to Google Drive. Free GPU availability and runtime limits can change.

## 1. Open the notebook

1. Go to [Google Colab](https://colab.research.google.com/).
2. Choose **GitHub** and open `https://github.com/Shamshadz/BUILD_LLM_FROM_SCRATCH`.
3. Select `ch07/ch07.ipynb`.

Colab opens the committed GitHub version. Save and push any local notebook changes you want included first. Colab notebook edits are separate from your local VS Code copy.

## 2. Select and verify a GPU

Choose **Runtime → Change runtime type → T4 GPU**, if available. Add a cell at the top of the notebook and run:

```python
import torch

assert torch.cuda.is_available(), "No GPU is available. Select a GPU runtime."
print("GPU:", torch.cuda.get_device_name(0))
```

## 3. Clone the project and set paths

Add and run another cell near the top:

```python
%cd /content
!git clone https://github.com/Shamshadz/BUILD_LLM_FROM_SCRATCH.git

import os
import sys

project_root = "/content/BUILD_LLM_FROM_SCRATCH"
os.chdir(f"{project_root}/ch07")
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print("Working directory:", os.getcwd())
```

This allows the notebook to import sibling modules such as `ch05`. After a runtime restart, rerun the setup cells. If the clone already exists, skip the `git clone` line. The cloned source reflects GitHub's committed branch, which should match the version of the notebook you intend to run.

## 4. Install missing dependencies

Colab normally includes PyTorch, TensorFlow and Jupyter. Install the tokenizer if needed:

```python
%pip install -q tiktoken
```

Avoid installing the full local `requirements.txt` unless packages are missing: it can replace Colab's preinstalled Jupyter or PyTorch versions. Recheck CUDA after changing PyTorch dependencies.

## 5. Mount Google Drive

Run this before training and approve the Google sign-in prompt:

```python
from google.colab import drive
drive.mount("/content/drive")
```

## 6. Run the notebook

Run the remaining cells in order. The notebook selects GPT-2 medium (355M) and trains for two epochs. Instruction data and pretrained weights download when needed; the first run can take time before training starts.

For a quick smoke test, temporarily set `num_epochs = 1`. To check GPU usage, run `!nvidia-smi` in a cell. If training runs out of GPU memory, reduce `batch_size` from `8` to `4` or `2`, then recreate the data loaders.

## 7. Save the trained weights to Drive

Immediately after the training cell completes, run:

```python
from pathlib import Path
from datetime import datetime
import torch

checkpoint_dir = Path("/content/drive/MyDrive/llm-checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

checkpoint_path = checkpoint_dir / (
    f"gpt2-medium-sft-{datetime.now():%Y%m%d-%H%M%S}.pth"
)

torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "config": BASE_CONFIG,
    "model_name": CHOOSE_MODEL,
    "epochs_completed": num_epochs,
}, checkpoint_path)

print("Saved:", checkpoint_path)
print("Size:", checkpoint_path.stat().st_size / 1024**2, "MiB")
```

The notebook's existing final save cell writes to the temporary Colab runtime; the cell above writes a checkpoint to Drive. Free sessions can disconnect, so save as soon as training finishes. This is a final checkpoint, not a periodic checkpoint during training.
