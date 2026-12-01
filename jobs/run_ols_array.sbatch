#!/bin/bash -l
#SBATCH --job-name=ltc_ols
#SBATCH --partition=defq-64core,defq-48core
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node342,node331,node350
#SBATCH --output=/work/rchevva/LTC_BTE/runs/dft_ols/logs/ols_%A_%a.log

RUN=/work/rchevva/LTC_BTE/runs/dft_ols
PY=$HOME/miniconda3/envs/ltc_bte/bin/python
STAGE=${STAGE:-r2}
NAME=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $RUN/ready.txt)
D=$RUN/$NAME
NP=${SLURM_CPUS_ON_NODE:-$(nproc)}
col=$(head -1 $RUN/stages.csv | tr ',' '\n' | grep -nx "$STAGE" | cut -d: -f1)
N=$(awk -F, -v d="$NAME" -v c="$col" '$1==d{print $c}' $RUN/stages.csv)
NAT=$(sed -n 7p $D/POSCAR.ref | awk '{s=0; for(i=1;i<=NF;i++) s+=$i; print s}')
echo "host $(hostname) | partition $SLURM_JOB_PARTITION | cores $NP | $NAME | stage $STAGE -> snapshots 1..$N | atoms $NAT"
[ -s $D/POTCAR ] || { echo "no POTCAR for $NAME"; exit 1; }
[ -n "$N" ] || { echo "stage $STAGE not found in stages.csv"; exit 1; }

S=${TMPDIR:-/tmp}/ltc_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $S
PYTHONPATH= $PY - "$D" "$S" "$N" <<'PY'
import sys, phono3py
from phonopy.interface.vasp import write_vasp
d, s, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ph = phono3py.load(f"{d}/phono3py_disp_ols.yaml", produce_fc=False, log_level=0)
for i, sc in enumerate(ph.supercells_with_displacements[:n], 1):
    write_vasp(f"{s}/POSCAR-{i:05d}", sc)
PY
touch $D/forces.dat
[ -s $D/timing.csv ] || echo "snapshot,host,partition,cores,elapsed_s,scf_steps,converged,cpu_s" > $D/timing.csv

module load intel/compiler/64/16.0.4/2016.4.258 intel/mkl/64/11.3.4/2016.4.258 intel/mpi/64/5.1.3/2016.4.258
VASP=/work/rongzhid/vasp5.4/vasp.5.4.4.pl2/bin/vasp_std
for i in $(seq 1 $N); do
  tag=$(printf "%05d" $i)
  grep -q "^# snapshot $tag" $D/forces.dat && continue
  W=$S/run_$tag; mkdir -p $W; cd $W
  cp $S/POSCAR-$tag POSCAR; cp $D/KPOINTS $D/POTCAR .
  { cat $D/INCAR.base; echo "      KPAR = 4"; echo "     NCORE = 4"; } > INCAR
  mpirun -np $NP $VASP > vasp.out 2>&1
  if grep -q "Elapsed time" OUTCAR; then
    nscf=$(grep -c "^DAV:" OSZICAR); conv=$([ "$nscf" -lt 60 ] && echo yes || echo no)
    el=$(grep "Elapsed time" OUTCAR | awk '{print $4}')
    cpu=$(sed -n "s/.*Total CPU time used (sec): *//p" OUTCAR)
    { echo "# snapshot $tag"; awk -v n=$NAT '/TOTAL-FORCE/{f=1;c=0;getline;next} f&&c<n{print $4,$5,$6;c++}' OUTCAR; } >> $D/forces.dat
    echo "$tag,$(hostname),$SLURM_JOB_PARTITION,$NP,$el,$nscf,$conv,$cpu" >> $D/timing.csv
    echo "snapshot $tag done: ${el} s, $nscf SCF steps, converged=$conv"
  else
    echo "snapshot $tag FAILED"; tail -5 vasp.out
  fi
  cd $S; rm -rf $W
done
rm -rf $S
echo "finished $NAME stage $STAGE"
