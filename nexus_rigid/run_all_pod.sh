#!/bin/bash
# two seeds of the learned contact head in parallel, then zero-shot vs learned on all test splits
cd /root/nexus
export OMP_NUM_THREADS=8
for s in 0 1; do
  python train_rigid.py --data data/mj_scenes --out runs/seed$s --seed $s --batch 256 --steps 1500 \
    --h_sched 0:6,400:12,900:24 --eval_every 150 --n_eval 150 > runs/seed$s.log 2>&1 &
done
wait
python eval_rigid.py --data data/mj_scenes --ckpt runs/seed0/best.pt --ckpt runs/seed1/best.pt --out runs/eval_all.json > runs/eval.log 2>&1
echo DONE > runs/DONE
