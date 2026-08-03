# CLIP-PCQA Geometry HPC Run Guide

This guide runs the SJTU geometry-enabled CLIP-PCQA training job on the TU Berlin HPC with Singularity/Apptainer and Slurm.

## Login

Connect to the gateway:

```bash
ssh maithanhhungt@gateway.hpc.tu-berlin.de
```

Work from the scratch project root:

```bash
cd /beegfs/scratch/maithanhhung5/mdt-point-cloud
```

Expected files:

```bash
ls CLIP-PCQA/train.sh
ls CLIP-PCQA/slurm_train_sjtu_geom.sh
ls clip-pcqa-geom.sif
```

## Expected Dataset Layout

`train.sh` expects the SJTU data under the bound `CLIP-PCQA/dataset` folder:

```text
CLIP-PCQA/dataset/SJTU-PCQA_maps/6view
CLIP-PCQA/dataset/SJTU-PCQA_maps/6view_depth
CLIP-PCQA/dataset/SJTU-PCQA_points
CLIP-PCQA/csvfiles/sjtu_data_info/train_1.csv
CLIP-PCQA/csvfiles/sjtu_data_info/test_1.csv
```

The geometry branch resolves distorted names such as `statue_16.ply` to the reference point cloud `statue.ply`.

## Interactive Container Test

Before submitting a long job, open the container once:

```bash
singularity shell --nv \
  --bind /beegfs/scratch/maithanhhung5/mdt-point-cloud/CLIP-PCQA:/workspace/mdt-point-cloud/CLIP-PCQA \
  /beegfs/scratch/maithanhhung5/mdt-point-cloud/clip-pcqa-geom.sif
```

Inside the container:

```bash
bash /workspace/mdt-point-cloud/CLIP-PCQA/train.sh
```

Training output is printed to the terminal and appended to:

```text
CLIP-PCQA/logs/SJTU-PCQA.log
```

## Submit With Slurm

From the project root:

```bash
cd /beegfs/scratch/maithanhhung5/mdt-point-cloud
sbatch CLIP-PCQA/slurm_train_sjtu_geom.sh
```

The default batch script uses the same resource shape as the valid interactive command: `--partition=gpu --gres=gpu:2 --cpus-per-task=8 --mem=64G --time=24:00:00`. `train.sh` respects Slurm's `CUDA_VISIBLE_DEVICES`; if Slurm assigns two GPUs, the code uses those two GPUs.

Equivalent interactive allocation:

```bash
srun --partition=gpu --gres=gpu:2 --cpus-per-task=8 --mem=64G --time=24:00:00 --pty bash
```

Monitor the job:

```bash
squeue -u maithanhhung5
tail -f CLIP-PCQA/logs/SJTU-PCQA.log
```

Slurm stdout and stderr are written in the submit directory as:

```text
slurm-clip-pcqa-sjtu-geom-<jobid>.out
slurm-clip-pcqa-sjtu-geom-<jobid>.err
```

## Custom Paths

If the image or bind path differs, override variables at submit time:

```bash
sbatch \
  --export=ALL,SIF_IMAGE=/path/to/clip-pcqa-geom.sif,HOST_CLIP_DIR=/beegfs/scratch/maithanhhung5/mdt-point-cloud/CLIP-PCQA \
  CLIP-PCQA/slurm_train_sjtu_geom.sh
```

If your cluster requires a partition or account, add it to the submit command:

```bash
sbatch --account=<account_name> CLIP-PCQA/slurm_train_sjtu_geom.sh
```

## Outputs

Model checkpoints are saved to:

```text
CLIP-PCQA/ckpts/SJTU_<fold>_best_model.pth
```

Logs are saved to:

```text
CLIP-PCQA/logs/SJTU-PCQA.log
```

## Slurm Path Note

Slurm may execute a copied batch script from an internal directory such as `/var/tmp/slurmd_spool/job<id>`. The provided `slurm_train_sjtu_geom.sh` avoids that path by using `SLURM_SUBMIT_DIR` as the project root. Submit from `/beegfs/scratch/maithanhhung5/mdt-point-cloud` unless you override `REPO_ROOT` manually.
