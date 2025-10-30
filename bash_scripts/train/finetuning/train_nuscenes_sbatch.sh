#!/bin/bash
#SBATCH --job-name=mapanything_finetune
#SBATCH --account=PAS2099
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=28
#SBATCH --gpus-per-node=4
#SBATCH --time=10:00:00
#SBATCH --output=/users/PAS2099/jasonzhangggg/map-anything/outputs/logs/mapanything_finetune.out
#SBATCH --error=/users/PAS2099/jasonzhangggg/map-anything/outputs/logs/mapanything_finetune.err

# Load your environment (adjust if using conda or modules)
module load miniconda3/24.1.2-py310
conda activate mapanything
module load cuda/11.8.0

# Run your finetuning script
bash /users/PAS2099/jasonzhangggg/map-anything/bash_scripts/train/finetuning/train_nuscenes.sh \
    4 \
    /fs/scratch/PAS2099/Jiacheng/data/nuscenes \
    v1.0-trainval \
    fine_tune_2 \