#!/bin/bash -l
#SBATCH --job-name=ltc_fit
#SBATCH --partition=defq-64core,defq-48core
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node331,node342,node350
#SBATCH --output=/work/rchevva/LTC_BTE/runs/dft_ols/logs/fit_%j.log
eval "$(conda shell.bash hook)"; conda activate ltc_bte; unset PYTHONPATH
export PROJ="$HOME/projects/LTC_BTE"; export OMP_NUM_THREADS=$SLURM_CPUS_ON_NODE
cd /work/rchevva/LTC_BTE/runs/dft_ols
echo "host $(hostname) | cores $OMP_NUM_THREADS"
for s in $STRUCTS; do
  n=${s%%:*}; m=${s##*:}
  echo "== $n $m"; python $PROJ/scripts/fit_ols_curve.py $n $m
done
column -s, -t fd_controls.csv
