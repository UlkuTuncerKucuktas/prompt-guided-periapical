#!/bin/bash
#SBATCH -p kolyoz-cuda
#SBATCH -C H200
#SBATCH --exclude=kolyoz39
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH -J periapical_train
#SBATCH --no-requeue
#SBATCH --array=0-54%2
#SBATCH --output=%x-%A_%a.out
regimes=(real egs gpt gpt_pasted dentex ellipse bank bank_plain gpt_bank gpt_pasted_37 dentex_37)
i=$SLURM_ARRAY_TASK_ID
apptainer exec --nv periapical.sif python train.py $1 ${regimes[$((i / 5))]} $((i % 5))
