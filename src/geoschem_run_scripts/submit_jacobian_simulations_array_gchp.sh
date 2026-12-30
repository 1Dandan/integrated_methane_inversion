#!/bin/bash
echo "running {END} jacobian simulations" >> {RunDirs}/imi_output.log

# remove error status file if present
rm -f .error_status_file.txt

# --requeue: rerun a task whose node is lost (e.g. spot reclaim)
sbatch --array={START}-{END}{JOBS} --mem $RequestedMemory \
--requeue \
-c 1 \
-N $NUM_NODES \
-n $TOTAL_CORES \
-t $RequestedTime \
-p $SchedulerPartition \
-o imi_output.tmp \
--open-mode=append \
-W run_jacobian_simulations.sh

cat imi_output.tmp >> {RunDirs}/imi_output.log
rm imi_output.tmp
