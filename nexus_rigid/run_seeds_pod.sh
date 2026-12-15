#!/bin/bash
# three seeds of one contact-head variant in parallel, then zero-shot vs learned on all test splits (mj_scenes_v2)
# Usage on the pod: TAG=corr_agn EXTRA="--mode corr --feat agnostic" bash run_seeds_pod.sh   (expects /root/nexus)
cd /root/nexus
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # pod CPU quota ~13 cores, 3 runs
mkdir -p runs/$TAG
for s in 0 1 2; do
  python train_rigid.py --data data/mj_scenes_v2 --out runs/$TAG/seed$s $EXTRA --seed $s --batch 256 --steps 1500 \
    --h_sched 0:6,400:12,900:24 --eval_every 150 --n_eval 150 > runs/${TAG}_seed$s.log 2>&1 &
done
wait
python eval_rigid.py --data data/mj_scenes_v2 --ckpt runs/$TAG/seed0/best.pt --ckpt runs/$TAG/seed1/best.pt \
  --ckpt runs/$TAG/seed2/best.pt --out runs/eval_$TAG.json > runs/eval_$TAG.log 2>&1
echo DONE > runs/DONE
