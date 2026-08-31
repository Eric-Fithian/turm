#!/usr/bin/env bash
#SBATCH --job-name=eval-suite

python eval.py --dataset validation
