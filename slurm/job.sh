#!/bin/bash
#SBATCH -p kolyoz-cuda
#SBATCH -C H200
#SBATCH --exclude=kolyoz39
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH --time=0:30:00
#SBATCH -J periapical_job
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
apptainer exec periapical.sif python "$@"
