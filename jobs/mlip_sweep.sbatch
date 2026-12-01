#!/bin/bash -l
#SBATCH --job-name=ltc_mlip
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --output=/work/rchevva/LTC_BTE/runs/mlip/logs/sweep_%j.log
eval "$(conda shell.bash hook)"
conda activate ltc_mlip; unset PYTHONPATH
export PROJ="$HOME/projects/LTC_BTE"
export OMP_NUM_THREADS=$SLURM_CPUS_ON_NODE
export CUDA_VISIBLE_DEVICES=
OUT=${MLIP_OUT:-/work/rchevva/LTC_BTE/runs/mlip/results}
MPS=$(python - <<'PY'
import os
from ase.io import read
f = os.environ["PROJ"] + "/data/ksrme/data/phononDB-PBE-structures.extxyz"
s = read(f, ":")
s.sort(key=lambda a: (a.info["symm.no"] != 186, a.info["mp_id"]))
k, n = int(os.environ["CHUNK"]), int(os.environ["NCHUNK"])
print(" ".join(a.info["mp_id"] for a in s[k::n]))
PY
)
echo "host $(hostname) | cores $OMP_NUM_THREADS | chunk $CHUNK/$NCHUNK"
echo "structures: $MPS"
for mp in $MPS; do
  if ls $OUT/*_${mp}.json >/dev/null 2>&1; then
    echo "skip $mp (done)"; continue
  fi
  python $PROJ/scripts/mlip_kappa.py $mp || echo "FAILED $mp"
done
echo "chunk $CHUNK finished"
