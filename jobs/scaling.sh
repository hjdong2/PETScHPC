#!/bin/bash
#$ -N poisson_strscaling          # job name (shows in qstat)
#$ -q hpc@d32cepyc097       # your group's queue
#$ -pe smp 64         # ask for 64 cores = 1 full node
#$ -cwd                     # run in the directory where you called qsub
#$ -j y                     # stdout and stderr in one file
#$ -o poisson_strscaling.$JOB_ID.out   # output file name; $JOB_ID is filled in by SGE

module load petsc/3.24.1
set -euo pipefail

MPIEXEC=mpiexec
EXE=./build/poisson

OUT=results/strong_${JOB_ID:-local}.csv

run_case() {
    local ksp=$1 pc=$2 np=$3 M=$4 rep=$5
    out=$($MPIEXEC -n $np $EXE -M $M -ksp_type $ksp -pc_type $pc \
        -ksp_rtol 1e-8 -ksp_norm_type unpreconditioned -random_rhs -log_view)

    its=$(echo "$out" | grep -o 'its= [0-9]*' | awk '{print $2}')
    reason=$(echo "$out" | grep -o 'reason= [A-Z_]*' | awk '{print $2}')
    t_setup=$(echo "$out" | awk '/^PCSetUp /{print $4}')
    t_solve=$(echo "$out" | awk '/^KSPSolve /{print $4}')

    echo "$ksp,$pc,$np,$M,$rep,$its,$reason,$t_setup,$t_solve"

}
echo "Running strong scaling on $(hostname) with $NSLOTS slots"
{
echo "ksp,pc,np,M,rep,its,reason,t_setup,t_solve"
for np in 1 2 4 8 16 32 64; do
    for rep in 1 2 3; do
        run_case cg gamg $np 2049 $rep
    done
done
} > "$OUT"
