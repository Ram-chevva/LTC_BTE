#!/bin/bash
#SBATCH -J ltc_refit
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --mem=60G
#SBATCH -t 03:00:00
set -e
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES=
PY=/home/rchevva/miniconda3/envs/ltc_bte/bin/python
S=$HOME/projects/LTC_BTE/scripts/refit_fixed.py
R=/work/rchevva/LTC_BTE/runs/mlip/results64
cd $R
echo "node $(hostname) | cores $SLURM_CPUS_PER_TASK | task $T/$NT"
ALL=($($PY -c "import glob,json
js=[x for x in sorted(glob.glob('$R/*.json')) if 'cutoffs' not in x]
print(' '.join(json.load(open(x))['mp_id'] for x in js))"))
MY=()
for ((i=T; i<${#ALL[@]}; i+=NT)); do MY+=("${ALL[$i]}"); done
echo "== task $T: ${#MY[@]} of ${#ALL[@]} structures, n=50"
NS=50 CSV=$R/fixed_budget_t$T.csv $PY $S "${MY[@]}"
echo "== done task $T: $(($(wc -l < $R/fixed_budget_t$T.csv) - 1)) rows"
