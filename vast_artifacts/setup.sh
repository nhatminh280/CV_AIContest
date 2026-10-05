#!/bin/bash
# Run ON the Vast instance to prepare env + data for the CV trial.
set -e
cd /workspace 2>/dev/null || cd /root

echo "===== 1. deps ====="
pip -q install decord opencv-contrib-python scikit-learn pandas tqdm gdown 2>&1 | tail -2

echo "===== 2. dataset (gdown from BTC Google Drive) ====="
# BTC dataset.zip file id (from DeThi-CV.pdf embedded link)
DATA_ID="10byGVO66go1kNjjFgi1uXEZT_AET-bNp"
if [ ! -d cv-aicontest/train ]; then
  gdown "$DATA_ID" -O dataset.zip || echo "GDOWN_FAILED"
  if [ -f dataset.zip ]; then
    mkdir -p cv-aicontest
    unzip -q -o dataset.zip -d cv-aicontest
    # normalize: if zip extracted a nested top dir, flatten
    if [ ! -d cv-aicontest/train ] && [ -d cv-aicontest/*/train ]; then
      inner=$(ls -d cv-aicontest/*/ | head -1); mv "$inner"* cv-aicontest/
    fi
  fi
fi
echo "train classes: $(ls cv-aicontest/train 2>/dev/null | wc -l)"
echo "train videos : $(find cv-aicontest/train -name '*.mp4' 2>/dev/null | wc -l)"
echo "test videos  : $(find cv-aicontest/public_test -name '*.mp4' 2>/dev/null | wc -l)"

echo "===== 3. gpu check ====="
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
echo "SETUP_DONE"
