#!/bin/bash
#PBS -N check_vvf_sigma
#PBS -l select=1:ncpus=5:mem=32gb
#PBS -l walltime=02:00:00

ulimit -s 10240
cd "$PBS_O_WORKDIR"

mkdir -p logs

exec > logs/check_vvf_sigma.out 2> logs/check_vvf_sigma.err

PYTHON_EXE="/mnt/home/project/csatsangi.chetan/.conda/envs/halo_env/bin/python"

echo "Starting VVF sigma diagnostic"
echo "Working directory: $(pwd)"

$PYTHON_EXE -u validation.py

echo "Diagnostic completed."
