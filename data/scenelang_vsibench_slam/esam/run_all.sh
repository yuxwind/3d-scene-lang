#!/bin/bash
# (Written by Claude.) ESAM + SAM 3 on every VSI-Bench scene with a SAM 3 file, then the 3D box evaluation.
#   CKPT=ESAM-E_CA GPUS="5 5 6" nohup setsid ./run_all.sh > logs/run_all_<ckpt>.log 2>&1 &
# One worker per entry of GPUS; worker i takes every n-th scene. Finished scenes are skipped, so it can be rerun.
cd "$(dirname "$0")"
CKPT=${CKPT:-ESAM-E_CA}; GPUS=(${GPUS:-5 5 6}); N=${#GPUS[@]}
E=/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects; O=$E/esam/${CKPT}_gt
ls $E/all/sam3q_*.npz | sed -E 's|.*/sam3q_(.*)\.npz|\1|' | while read s; do [ -f $E/all/s3qbox_$s.json ] && echo $s; done | sort > logs/all_scenes.txt
echo "$(date) $CKPT: $(wc -l < logs/all_scenes.txt) scenes, $N workers on GPUs ${GPUS[*]}"
pids=()
for i in $(seq 0 $((N - 1))); do
  L=$(awk -v i=$i -v n=$N 'NR % n == i' logs/all_scenes.txt | tr '\n' ' ')
  CKPT=$CKPT CUDA_VISIBLE_DEVICES=${GPUS[$i]} ./run.sh esam_s3.py $L > logs/${CKPT}_gt_all_w$i.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo "$(date) done: $(cat logs/${CKPT}_gt_all_w*.log | grep -c 'esam instances') scenes run now, $(cat logs/${CKPT}_gt_all_w*.log | grep -c FAILED) failed, $(ls $O | wc -l) files in $O"
/scr/xinyu/envs/vggt_slam/bin/python eval_esam.py $O 2>&1 | grep -v "^list " | tee logs/eval_all_${CKPT}.txt
echo "$(date) eval written to logs/eval_all_${CKPT}.txt"
