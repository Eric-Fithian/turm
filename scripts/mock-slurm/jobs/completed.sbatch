#!/usr/bin/env bash
#SBATCH --job-name=completed-train

python train.py --epochs 10
