#!/bin/bash
#
#SBATCH --job-name=pretraining_point_net
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=15
#SBATCH --time=03:00:00
#SBATCH --partition=earth-5
#SBATCH --constraint=rhel8
#SBATCH --gres=gpu:a100:1
module load USS/2022
module load gcc/9.4.0-pe5.34
module load lsfm-init-miniconda/1.0.0

cd /cfs/earth/scratch/duerieti/Experiment_2

conda activate PA1_tensorflow

python pretrain_and_finetune.py > pretraining.out 2>&1
