#!/usr/bin/env bash
# Full friction experiment on one pod: data from the real PhysCtrl shapes (2-object, NEXUS's own builder settings,
# plus floor_mu per episode), then three models trained side by side for one SEED: original NEXUS, original + mu input
# (control), NEXUS + friction + mu input. Paper schedule (20 epochs: rollouts 6 -> 12 -> 24 at epochs 0/4/12) at 8
# substeps for all; then NEXUS's own eval at 8 (matched) and 16 substeps.
# Usage on the pod: SEED=0 bash pod_full_run.sh   (expects /root/w/NEXUS_fric and /root/w/friction_tests)
set -euo pipefail
SEED=${SEED:-0}
W=${W:-/root/w}; D=$W/data; R=$W/runs; mkdir -p $D $R
PY=${PY:-python}
N_SHARDS=${N_SHARDS:-100}; N_GROUPS=${N_GROUPS:-6};   # not GROUPS: that is a read-only bash variable
 EPOCHS=${EPOCHS:-20}; SCHEDULE=${SCHEDULE:-0:6,4:12,12:24}
TRAIN_SAMPLES=${TRAIN_SAMPLES:-3072}; VALID_SAMPLES=${VALID_SAMPLES:-256}; SCALE_SAMPLES=${SCALE_SAMPLES:-64}
cd $W
[ "${SKIP_PIP:-0}" = 1 ] || $PY -m pip install -q --break-system-packages numpy scipy h5py tqdm psutil 2>&1 | grep -v WARNING || true
# 1) PhysCtrl shapes (public subset, 200 files)
if [ ! -d $D/physctrl_h5 ]; then
  mkdir -p $D/physctrl_h5 && cd $D
  for f in sample.zip testset.zip; do curl -sL -o $f https://huggingface.co/datasets/chenwang/physctrl/resolve/main/$f; unzip -q -j -o $f '*.h5' -d physctrl_h5/; rm $f; done
  cd $W
fi
echo "[shapes] $(ls $D/physctrl_h5 | wc -l) h5 files"
# 2) data: NEXUS 2-object builder settings (600 groups x 2 repeats x 12 k-tuples = 14,400 episodes), 100 shards x 6 groups,
#    same seeds on every pod -> identical data; mu sampled per episode
if [ ! -f $D/fric2/DONE ]; then
  cd $W/NEXUS_fric
  for i in $(seq 0 $((N_SHARDS - 1))); do
    OMP_NUM_THREADS=1 $PY scripts/build_multi_object_springmass_from_physctrl_h5.py --src_h5_dir $D/physctrl_h5 --dst_dir $D/fric2/shard_$(printf %03d $i) \
      --n_objects 2 --max_files 400 --max_groups $N_GROUPS --repeat_per_group 2 --group_offset $((N_GROUPS * i)) --target_n_obj_each 128 --target_n_env 1024 \
      --T 49 --dt 0.0416667 --substeps 64 --k_values "10,10;10,100;100,10;20,200;200,20;50,50;100,100;200,50;50,200;500,100;100,500;500,500" \
      --floor_mu_values "0,0.15,0.3,0.5,0.8" --layout ring --graph_preset solid --long_strategy random --normalize_diameter 1.0 --particle_radius 0.04 \
      --relative_speed_min 1.0 --relative_speed_max 1.8 --contact_time_min 0.25 --contact_time_max 0.45 --floor_mode grid --floor_height 0.0 --floor_lift 0.35 \
      --gravity_mode always --gravity_y -4.0 --force_mode one_of_objects --force_prob 0.5 --force_direction push_towards_center --force_mask_mode local_patch \
      --force_mask_fraction 0.10 --force_mag_min 2.0 --force_mag_max 8.0 --k_pair_contact_stiffness 60000 --pair_contact_damping_ratio 0.20 --pair_contact_k 4 \
      --k_floor 80000 --floor_contact_damping_ratio 0.20 --episodes_per_npz 64 --seed $((2026 + 101 * i)) > /dev/null 2>&1 &
  done
  wait
  touch $D/fric2/DONE
  cd $W
fi
echo "[data] $(ls $D/fric2/shard_*/*.npz | wc -l) npz files"
# 3) train the three models for this seed, in parallel. MODEL = friction:mu_feature
MODELS="none:0 none:1 prox:1"
for MODEL in $MODELS; do
  F=${MODEL%%:*}; MUF=${MODEL##*:}; TAG=${F}_mu${MUF}; EXTRA=""; [ "$MUF" = 1 ] && EXTRA="--mu_feature"
  ( cd $W/NEXUS_fric && OMP_NUM_THREADS=8 $PY -m nexus.train_multi_object --data "$D/fric2/shard_*/*.npz" --n_objects 2 --device cuda --epochs $EPOCHS --lr 1e-4 \
      --hidden 128 --mlp_depth 2 --encoder_type simple --split 0.9 --split_by group_index --min_stored_states 49 --file_load_workers 2 \
      --num_workers_train 3 --num_workers_valid 1 --epoch_train_samples $TRAIN_SAMPLES --epoch_valid_samples $VALID_SAMPLES --scale_samples $SCALE_SAMPLES --rollout_steps 6 \
      --rollout_schedule $SCHEDULE --val_rollout_steps 24 --rollout_decay 0.97 --rollout_x_weight 1.0 --rollout_v_weight 0.25 \
      --rollout_strain_weight 0.10 --detach_rollout_state --oversample_contact 6 --contact_oversample_mode metadata --contact_window_radius 6 \
      --struct_graph_preset solid --struct_add_mst --struct_long_k 8 --struct_long_start_rank 12 --struct_long_end_rank 96 --struct_long_strategy random \
      --edge_coef_mode inv_rest --edge_coef_clip_max 100 --k_obj 18 --k_knn 12 --k_pair_contact 4 --k_floor_contact 8 --model_family nexus \
      --struct_mode learned_times_k --struct_scale 100 --pair_contact_scale 60000 --floor_contact_scale 80000 --pair_contact_damping_scale 150 \
      --floor_contact_damping_scale 150 --n_substeps 8 --acc_clip 100 --grad_clip 0.5 --tf32 --seed $SEED --floor_friction $F $EXTRA \
      --exp_name full_${TAG}_s$SEED > $R/train_${TAG}_s$SEED.log 2>&1 ) &
done
wait
# 4) eval each final checkpoint at 8 (matched) and 16 substeps
for MODEL in $MODELS; do
  F=${MODEL%%:*}; MUF=${MODEL##*:}; TAG=${F}_mu${MUF}
  CK=$(ls -d $W/NEXUS_fric/nexus/checkpoints_multi_object/full_${TAG}_s${SEED}_*/ | head -1)
  for NS in 8 16; do
    ( cd $W/NEXUS_fric && $PY -m nexus.eval_multi_object_rollout --data "$D/fric2/shard_*/*.npz" --ckpt ${CK}last.pth --out $R/eval_${TAG}_s${SEED}_sub$NS \
        --split valid --train_split 0.9 --split_by group_index --max_per_k_tuple 0 --horizons 6 12 24 48 --require_full_horizon --n_substeps $NS \
        > $R/eval_${TAG}_s${SEED}_sub$NS.log 2>&1 ) &
  done
done
wait
mkdir -p $R/ckpt && for MODEL in $MODELS; do F=${MODEL%%:*}; MUF=${MODEL##*:}; cp -r $(ls -d $W/NEXUS_fric/nexus/checkpoints_multi_object/full_${F}_mu${MUF}_s${SEED}_*/ | head -1) $R/ckpt/; done
touch $R/DONE
echo "[done] seed $SEED"
