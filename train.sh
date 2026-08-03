# CUDA_VISIBLE_DEVICES=0,1 python -u main.py \
# --learning_rate 0.000004 \
# --batch_size  16 \
# --database BASICS \
# --img_length_read 6 \
# --data_dir_color ./dataset/BASICS_maps/6view \
# --data_dir_depth ./dataset/BASICS_maps/6view_depth \
# --num_epochs 50 \
# --k_fold_num 5 \
# >> logs/BASICS.log

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_DIR="${SCRIPT_DIR}/dataset"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" python -u "${SCRIPT_DIR}/main.py" \
  --learning_rate 0.000004 \
  --batch_size 4 \
  --database SJTU \
  --img_length_read 6 \
  --data_dir_color "${DATASET_DIR}/SJTU-PCQA_maps/6view" \
  --data_dir_depth "${DATASET_DIR}/SJTU-PCQA_maps/6view_depth" \
  --use_geometry \
  --data_dir_pc "${DATASET_DIR}/SJTU-PCQA_points" \
  --geom_num_points 2048 \
  --num_epochs 50 \
  --k_fold_num 9 \
  2>&1 | tee -a "${LOG_DIR}/SJTU-PCQA.log"
# --learning_rate 0.000004 \
# --batch_size 16 \
# --database SJTU  \
# --img_length_read 6 \
# --data_dir_color ./dataset/SJTU-PCQA_maps/6view \
# --data_dir_depth ./dataset/SJTU-PCQA_maps/6view_depth \
# --num_epochs 50 \
# --k_fold_num 9 \

# CUDA_VISIBLE_DEVICES=0,1 python -u main.py \
# --learning_rate 0.000004 \
# --batch_size  16 \
# --database LS_PCQA_part  \
# --img_length_read 6 \
# --data_dir_color ./dataset/LS-PCQA_maps/6view \
# --data_dir_depth ./dataset/LS-PCQA_maps/6view_depth \
# --num_epochs 50 \
# --k_fold_num 5 \
# >> logs/LS_PCQA_part.log

# CUDA_VISIBLE_DEVICES=0,1 python -u main.py \
# --learning_rate 0.000004 \
# --batch_size  16 \
# --database WPC  \
# --img_length_read 6 \
# --data_dir_2d ./dataset/WPC_maps/6view \
# --data_dir_depth ./dataset/WPC_maps/6view_depth \
# --num_epochs 50 \
# --k_fold_num 5 \
# >> logs/WPC.log
