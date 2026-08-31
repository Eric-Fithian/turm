#!/usr/bin/env bash
#SBATCH --job-name=train-model

python train.py --epochs 50
