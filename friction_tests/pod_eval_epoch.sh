#!/bin/bash
# eval epoch E of the three models of seed SEED at 8 and 16 substeps (NEXUS's own eval; held-out groups)
cd /root/w/NEXUS_fric
export OMP_NUM_THREADS=2
for TAG in none_mu0 none_mu1 prox_mu1; do
  CK=$(ls -d nexus/checkpoints_multi_object/full_${TAG}_s${SEED}_*/ | head -1)epoch_$(printf %04d $E).pth
  for NS in 8 16; do
    python -m nexus.eval_multi_object_rollout --data "/root/w/data/fric2/shard_*/*.npz" --ckpt $CK --out /root/w/runs/eval_${TAG}_s${SEED}_sub$NS \
      --split valid --train_split 0.9 --split_by group_index --max_per_k_tuple 0 --horizons 6 12 24 48 --require_full_horizon --n_substeps $NS \
      > /root/w/runs/eval_${TAG}_s${SEED}_sub$NS.log 2>&1 &
  done
done
wait
touch /root/w/runs/EVAL_DONE
