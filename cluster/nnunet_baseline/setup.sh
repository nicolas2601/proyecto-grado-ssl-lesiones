#!/usr/bin/env bash
# Environment and data for the nnU-Net baseline (docs/66) on UNABIA. Idempotent: rerun at will.
set -euo pipefail
BASE=${BASE:-/home/jovyan/work/nnunet_baseline_v1}
cd "$BASE"

# Project convention: never git clone on UNABIA. The code arrives as a snapshot of one commit
# (git archive from the local machine) with SOURCE_COMMIT inside; see memory "v8 canonical clone".
[ -f repo/SOURCE_COMMIT ] || { echo "missing code snapshot in $BASE/repo (send it with git archive)"; exit 1; }
echo "code snapshot of commit $(cat repo/SOURCE_COMMIT)"

[ -x venv/bin/python ] || /opt/conda/bin/python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/python -c "import torch" 2>/dev/null || \
  venv/bin/pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install -q nnunetv2==2.8.1 huggingface_hub scipy pandas matplotlib safetensors
venv/bin/python -c "import torch, nnunetv2; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

mkdir -p raw isic2018
SRC=/home/jovyan/work/isic2018_task1
for z in ISIC2018_Task1-2_Training_Input ISIC2018_Task1_Training_GroundTruth; do
  [ -d "isic2018/$z" ] || unzip -q "$SRC/$z.zip" -d isic2018
done
( cd "$SRC" && echo "80f98572347a2d7a376227fa9eb2e4f7459d317cb619865b8b9910c81446675f  ISIC2018_Task1-2_Training_Input.zip
99f8b2bb3c4d6af483362010715f7e7d5d122d9f6c02cac0e0d15bef77c7604c  ISIC2018_Task1_Training_GroundTruth.zip" | sha256sum -c - )

if [ ! -f raw/lesion_masks.zip ]; then
  curl -fL --retry 3 -sS -o raw/lesion_masks.zip "https://zenodo.org/records/16535327/files/lesion_masks.zip?download=1"
fi
echo "d7b5458e3b71a270b785f6046f64ec3d  raw/lesion_masks.zip" | md5sum -c -
[ -d pad_masks ] || unzip -q raw/lesion_masks.zip -d pad_masks

venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='SalmaneExploring/pad-ufes-20', repo_type='dataset', local_dir='raw/pad_ufes_20_hf')"
echo "setup complete"
