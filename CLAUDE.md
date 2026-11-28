# Project guidance

This project builds and fine-tunes language models from scratch with PyTorch. The primary editor is VS Code. Use Google Colab's free GPU as the primary cloud compute option and Kaggle's free GPU as the fallback. Keep usage within free quotas; availability and limits can change, so do not assume a GPU or uninterrupted runtime is guaranteed.

Use Git and GitHub for source control. Keep datasets, model weights, checkpoints, credentials, and other large or private artifacts out of Git unless the user explicitly requests otherwise. Store training checkpoints on Google Drive, with a local copy when requested. Never commit Drive credentials or access tokens.

For cloud execution, consult `.claude/skills/cloud-gpu-training/SKILL.md`. Preserve local notebook work, check imports and data paths in the remote environment, and verify `torch.cuda.is_available()` before starting training. Colab and Kaggle sessions are ephemeral: save checkpoints periodically and support resuming when practical. Google Drive is not automatically available on Kaggle; arrange an explicit transfer or use Kaggle output artifacts.

Run notebooks directly in Colab or Kaggle. Avoid replacing Colab's preinstalled Jupyter or CUDA-enabled PyTorch packages indiscriminately.
