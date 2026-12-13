#!/usr/bin/env bash
# Train NEXUS (patched copy) on the frictional dataset. Same arguments as their scripts/train_multiobj_base.sh
# except: epochs/schedule shortened (EPOCHS, SCHEDULE), and --floor_friction FRIC (none = original NEXUS).
set -euo pipefail
DATA=${DATA:-"/media/raghav/HardDrive1/NEXUS_Friction/data_fric/shard_*/*.npz"}
FRIC=${FRIC:?none|prox|smooth}
EXP=${EXP:-nexus2_$FRIC}
cd /home/raghav/workspace/research-vault-projects/NEXUS_Friction/NEXUS_fric
export OMP_NUM_THREADS=${CPU_THREADS:-2} MKL_NUM_THREADS=${CPU_THREADS:-2}
exec /home/raghav/miniconda3/bin/python3 -m nexus.train_multi_object \
  --data "$DATA" --n_objects 2 --device cuda --epochs ${EPOCHS:-12} --lr 1e-4 --hidden 128 --mlp_depth 2 \
  --encoder_type simple --split ${SPLIT:-0.9} --split_by ${SPLIT_BY:-group_index} --min_stored_states 49 \
  --file_load_workers 2 --num_workers_train ${NWT:-3} --num_workers_valid 1 \
  --epoch_train_samples ${TRAIN_SAMPLES:-3072} --epoch_valid_samples ${VALID_SAMPLES:-256} --scale_samples ${SCALE_SAMPLES:-64} \
  --rollout_steps 6 --rollout_schedule ${SCHEDULE:-0:6,4:12,8:24} --val_rollout_steps 24 --rollout_decay 0.97 \
  --rollout_x_weight 1.0 --rollout_v_weight 0.25 --rollout_strain_weight 0.10 --detach_rollout_state \
  --oversample_contact 6 --contact_oversample_mode metadata --contact_window_radius 6 \
  --struct_graph_preset solid --struct_add_mst --struct_long_k 8 --struct_long_start_rank 12 --struct_long_end_rank 96 \
  --struct_long_strategy random --edge_coef_mode inv_rest --edge_coef_clip_max 100 \
  --k_obj 18 --k_knn 12 --k_pair_contact 4 --k_floor_contact 8 --model_family nexus \
  --struct_mode learned_times_k --struct_scale 100 --pair_contact_scale 60000 --floor_contact_scale 80000 \
  --pair_contact_damping_scale 150 --floor_contact_damping_scale 150 --n_substeps 4 --acc_clip 100 --grad_clip 0.5 \
  --tf32 --seed ${SEED:-0} --floor_friction "$FRIC" --exp_name "$EXP" "$@"
