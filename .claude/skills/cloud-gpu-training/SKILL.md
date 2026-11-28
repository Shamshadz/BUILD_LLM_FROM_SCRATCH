---
name: cloud-gpu-training
description: Prepare, run, or troubleshoot this project's PyTorch notebooks and training jobs on free Colab or Kaggle GPUs, with checkpoints preserved on Google Drive.
---

# Cloud GPU training

Use Colab free GPU first, with Kaggle free GPU as a fallback. The user edits locally in VS Code and uses Git/GitHub for code. Keep costs at ₹0 within available free quotas; do not promise GPU access, fixed quotas, or uninterrupted sessions. Verify current provider limitations if they affect the proposed workflow.

1. Inspect the actual notebook, dependencies, data paths, model size, and working tree before recommending or making changes. Preserve unsaved and uncommitted work. Run notebooks directly in Colab or Kaggle, according to the user's chosen workflow.
2. Ensure code selects `torch.device("cuda" if torch.cuda.is_available() else "cpu")`, moves the model and batches consistently, and reports the device. For an explicitly requested GPU run, fail clearly before training if CUDA is unavailable; do not silently spend hours on CPU.
3. Make imports and data paths work in the remote notebook's working directory. Upload only needed source and data; avoid uploading local environments, model caches, credentials, and unnecessary large files. Do not overwrite Colab's pinned Jupyter stack or reinstall PyTorch unnecessarily; verify CUDA compatibility after any dependency change.
4. Save checkpoints periodically and after training. Include model and optimizer state, training progress, and configuration when resuming is required. Write to a user-approved Google Drive location on Colab after mounting Drive interactively, and verify the checkpoint exists. Protect existing checkpoints from accidental overwrite. Keep `.pth` files out of Git.
5. On Kaggle, save checkpoints in persistent notebook outputs and explicitly transfer or download them to Google Drive; do not assume a Drive mount or credentials. Avoid exposing credentials in notebooks, logs, or repositories.
6. Run a small smoke test before a long job, report actual GPU and memory, monitor progress and failures, and explain how to retrieve results before the runtime ends. Only claim a job ran or an artifact was saved after verifying it. Runtime sessions can expire, so document the recovery and resume path.

