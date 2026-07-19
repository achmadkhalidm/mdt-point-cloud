# Repository Guidelines

## Project Structure & Module Organization

`main.py` trains and evaluates CLIP-PCQA with k-fold splits. `train_total.py` trains on complete datasets, while `cross_validation.py` evaluates pretrained checkpoints across databases. `get_projections.py` generates color/depth projection maps from point clouds and requires `pytorch3d`.

Core model code lives in `models/CLIPPCQA_Net.py`. Dataset loading and loss utilities are in `utils/CLIPPCQA_Dataset.py` and `utils/loss.py`. The local CLIP implementation is under `clip/`, including tokenizer and model definitions. Dataset split CSVs are organized in `csvfiles/<dataset>_data_info/`, and experiment logs are stored in `logs/`.

## Build, Test, and Development Commands

Install dependencies in a Python 3.8 CUDA environment:

```bash
pip install -r requirements.txt
```

Run k-fold training, adapting dataset paths first:

```bash
bash train.sh
```

Train on full database metadata:

```bash
bash train_total.sh
```

Run one explicit experiment:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -u main.py \
  --database LS_PCQA_part \
  --data_dir_color ./dataset/LS-PCQA_maps/6view \
  --data_dir_depth ./dataset/LS-PCQA_maps/6view_depth \
  --img_length_read 6 --batch_size 16 --num_epochs 50 --k_fold_num 5
```

## Coding Style & Naming Conventions

Use Python with 4-space indentation and keep argument names consistent with existing scripts, such as `data_dir_color`, `data_dir_depth`, `img_length_read`, and `k_fold_num`. Prefer dataset names already used in scripts: `SJTU`, `WPC`, `LS_PCQA_part`, and `BASICS`. Keep new model modules in `models/` and reusable data/loss helpers in `utils/`.

## Testing Guidelines

There is no formal unit-test suite. Validate changes by running a short training or evaluation pass on one fold, then confirm metrics and logs are written under `logs/`. For projection changes, inspect generated `6view` and `6view_depth` images before training.

## Commit & Pull Request Guidelines

Recent commits use short imperative summaries such as `Add v4` and `Ignore sif`. Keep commits focused and mention the affected component, for example `Update CLIP-PCQA data loader`. Pull requests should include the dataset used, command run, key metric changes, and any required path or checkpoint assumptions.

## Security & Configuration Tips

Do not commit downloaded datasets, pretrained checkpoints, or generated large logs. Keep local paths configurable through command-line arguments, and avoid hard-coding machine-specific dataset locations.
