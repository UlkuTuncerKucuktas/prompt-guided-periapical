#!/bin/bash
#SBATCH -p kolyoz-cuda
#SBATCH -C H200
#SBATCH --exclude=kolyoz39
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH --time=0:40:00
#SBATCH -J periapical_build
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
export APPTAINER_TMPDIR=/tmp/$USER-$SLURM_JOB_ID APPTAINER_CACHEDIR=/tmp/$USER-$SLURM_JOB_ID/cache
mkdir -p $APPTAINER_CACHEDIR
apptainer build periapical.sif periapical.def
rm -rf /tmp/$USER-$SLURM_JOB_ID
