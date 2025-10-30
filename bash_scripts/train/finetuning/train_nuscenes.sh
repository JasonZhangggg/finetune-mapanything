#!/usr/bin/env bash

# NuScenes fine-tuning launcher (Hydra-style), similar to main scripts.
# Usage:
#   bash bash_scripts/train/finetuning/train_nuscenes.sh <NUM_GPUS> <NU_ROOT> <VERSION> <EXP_NAME>
#   e.g. 
# bash bash_scripts/train/finetuning/train_nuscenes.sh 4 /fs/scratch/PAS2099/Jiacheng/data/nuscenes v1.0-trainval fine_tune
set -euo pipefail

NUM_GPUS=${1:-1}
NU_ROOT=${2:-"/data/nuscenes"}
NU_VERSION=${3:-"v1.0-trainval"}
EXP_NAME=${4:-"nuscenes_finetune"}

# Logging and perf
export HYDRA_FULL_ERROR=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_DIR="${PWD}/outputs/${EXP_NAME}"
mkdir -p "${OUT_DIR}"

# Reasonable defaults; adjust if OOM
MAX_IMGS_PER_GPU=${MAX_IMGS_PER_GPU:-24}
LR=${LR:-1e-5}
EPOCHS=${EPOCHS:-10}
ACCUM=${ACCUM:-2}
AMP_DTYPE=${AMP_DTYPE:-bf16}

# Resolve pretrained checkpoint (required for fine-tuning)
PRETRAINED=${PRETRAINED:-"/users/PAS2099/jasonzhangggg/map-anything/checkpoints/facebook_map-anything.pth"}

torchrun --nproc_per_node ${NUM_GPUS} \
  scripts/train.py \
  machine=aws \
  dataset=nuscenes dataset.num_workers=8 \
  dataset.nu_root=${NU_ROOT} dataset.version=${NU_VERSION} \
  loss=overall_loss \
  model=mapanything model/task=aug_training model.encoder.gradient_checkpointing=true \
  model.encoder.uses_torch_hub=false \
  train_params=lower_encoder_lr \
  train_params.epochs=${EPOCHS} train_params.warmup_epochs=2 \
  train_params.max_num_of_imgs_per_gpu=${MAX_IMGS_PER_GPU} \
  train_params.accum_iter=${ACCUM} \
  train_params.amp=1 train_params.amp_dtype=${AMP_DTYPE} \
  model.pretrained=${PRETRAINED} \
  hydra.run.dir=${OUT_DIR} \
  output_dir=${OUT_DIR}
