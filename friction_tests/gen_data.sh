#!/usr/bin/env bash
# Frictional 2-object dataset with the patched simulator (NEXUS_fric). Same scene settings as their
# scripts/build_2object_floor_gravity_force.sh, except: stand-in shapes, 6 k-tuples, 11 groups x 1 repeat
# per shard, and mu sampled per episode from FLOOR_MU. 28 shards in parallel -> 28*11*6 = 1848 episodes.
set -euo pipefail
ROOT=/media/raghav/HardDrive1/NEXUS_Friction
OUT=${OUT:-$ROOT/data_fric}
SHARDS=${SHARDS:-28}
GROUPS_PER_SHARD=${GROUPS_PER_SHARD:-11}
FLOOR_MU=${FLOOR_MU:-0,0.15,0.3,0.5,0.8}
PY=/home/raghav/miniconda3/bin/python3
cd /home/raghav/workspace/research-vault-projects/NEXUS_Friction/NEXUS_fric
mkdir -p "$OUT/logs"
for i in $(seq 0 $((SHARDS - 1))); do
  OMP_NUM_THREADS=1 setsid nohup $PY scripts/build_multi_object_springmass_from_physctrl_h5.py \
    --src_h5_dir $ROOT/shapes_h5 --dst_dir "$OUT/shard_$(printf %02d $i)" --n_objects 2 \
    --max_files 400 --max_groups $GROUPS_PER_SHARD --repeat_per_group 1 \
    --target_n_obj_each 128 --target_n_env 1024 --T 49 --dt 0.0416667 --substeps 64 \
    --k_values "10,10;100,100;500,500;20,200;200,20;100,500" --floor_mu_values "$FLOOR_MU" \
    --layout ring --graph_preset solid --long_strategy random --normalize_diameter 1.0 --particle_radius 0.04 \
    --relative_speed_min 1.0 --relative_speed_max 1.8 --contact_time_min 0.25 --contact_time_max 0.45 \
    --floor_mode grid --floor_height 0.0 --floor_lift 0.35 --gravity_mode always --gravity_y -4.0 \
    --force_mode one_of_objects --force_prob 0.5 --force_direction push_towards_center \
    --force_mask_mode local_patch --force_mask_fraction 0.10 --force_mag_min 2.0 --force_mag_max 8.0 \
    --k_pair_contact_stiffness 60000 --pair_contact_damping_ratio 0.20 --pair_contact_k 4 \
    --k_floor 80000 --floor_contact_damping_ratio 0.20 --episodes_per_npz 64 --seed $((3000 + 17 * i)) \
    > "$OUT/logs/shard_$(printf %02d $i).log" 2>&1 < /dev/null &
done
echo "launched $SHARDS shards -> $OUT"
