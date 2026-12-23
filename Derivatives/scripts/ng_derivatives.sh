#!/bin/bash
#PBS -N ng_deriv_cosmo
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -l walltime=02:00:00
#PBS -J 0-3

ulimit -s 10240
cd $PBS_O_WORKDIR

mkdir -p logs

PARAMS=("Om" "ns" "h" "As")
CURRENT_PARAM=${PARAMS[$PBS_ARRAY_INDEX]}

exec > logs/deriv_cosmo_ng_${CURRENT_PARAM}.out 2> logs/deriv_cosmo_ng_${CURRENT_PARAM}.err

echo "Starting array job $PBS_ARRAY_INDEX"
echo "Computing number-density derivative for: ${CURRENT_PARAM}"

PYTHON_EXE="/mnt/home/project/csatsangi.chetan/.conda/envs/halo_env/bin/python"

$PYTHON_EXE ng_derivatives_cosmo.py $CURRENT_PARAM True

echo "Array job $PBS_ARRAY_INDEX completed."