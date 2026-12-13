# CLIP-PCQA + Geometry

An extension of **CLIP-PCQA** (Liu et al., AAAI 2025) for No-Reference Point Cloud Quality Assessment (NR-PCQA). A geometry branch computes 22 hand-crafted descriptors from the raw point cloud and fuses them with the CLIP color/depth features before the vision-language quality prediction.

> **Credit:** This repository is built on top of the original
> [CLIP-PCQA](https://github.com/Olivialyt/CLIP-PCQA) by Yating Liu, Yujie Zhang, Ziyu Shan and Yiling Xu (Shanghai Jiao Tong University).
> The CLIP-PCQA architecture, training pipeline, loss functions, data splits (`csvfiles/`) and the CLIP implementation (`clip/`) originate from their work.
> Paper: [AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/32607) · [arXiv:2501.10071](https://arxiv.org/abs/2501.10071)
> If you use this code, please cite the original paper (see [Citation](#citation)).

## Repository structure

```
.
├── main.py                       # k-fold training and evaluation
├── train_total.py                # training on the complete dataset
├── cross_validation.py           # original cross-dataset evaluation
├── cross_validation_geom.py      # cross-dataset evaluation with geometry
├── get_projections.py            # color/depth map generation (needs pytorch3d)
├── models/CLIPPCQA_Net.py        # network incl. geometry branch
├── utils/                        # dataset, loss, geometry features
├── clip/                         # CLIP implementation
├── csvfiles/                     # k-fold splits and scores
├── logs/                         # training and ablation logs
└── run_*.sh, train*.sh           # experiment scripts
```

## Our additions

| Component | Description |
|---|---|
| `utils/geometry_features.py` | `compute_geom_features()` returns 22 geometric descriptors per point cloud patch (density, radial spread, bounding box, covariance eigenvalues, linearity, planarity, scattering, curvature, anisotropy, omnivariance, eigenentropy, surface variation, unsigned normal) |
| `models/CLIPPCQA_Net.py` | `geom_mlp` (22 → 256 → 512) and `geom_fusion` fuse geometry features with the CLIP image features before the text-quality logits. Fully backward compatible: without `--use_geometry` the model is the original CLIP-PCQA |
| `utils/CLIPPCQA_Dataset.py` | Loads point clouds (`.ply`, `.xyz`, `.txt`, `.npy`, `.pt`) and resolves distorted sample names to their files or reference point clouds. Falls back to the MOS as raw score for samples without raw opinion scores (64 WPC samples) |
| `main.py` | New arguments `--use_geometry`, `--data_dir_pc`, `--geom_num_points`, `--ablation_mask`; NaN-loss guard, NaN-safe evaluation and gradient clipping (max norm 1.0) |
| `run_ablation.sh`, `run_ablation_hierarchical.sh` | Leave-one-group-out and hierarchical feature-selection ablation studies |
| `cross_validation_geom.py`, `run_cross_validation_geom.sh` | Cross-dataset evaluation of the geometry model |
| `GEOMETRY_BRANCH.md`, `HPC_README.md`, `AGENTS.md` | Notes on the geometry branch, running on a Slurm/Singularity HPC cluster, and repository conventions |

## Architecture

```
Color maps (6 views) ── CLIP ViT-B/16 ──┐
Depth maps (6 views) ── CLIP ViT-B/16 ──┼─► image feature ──┐
                                        │                   ├─► geom_fusion ─► cosine similarity with
Point cloud (2048 pts) ─► 22 descriptors ─► geom_mlp ───────┘                   5 quality prompts
                                                                                 ("bad" … "excellent")
                                                                                 ─► softmax ─► OSD ─► score
```

The predicted Opinion Score Distribution (OSD) is converted to a quality score as the probability-weighted mean of the quality levels.

## Results

Mean over k-fold cross-validation (9 folds for SJTU-PCQA, 5 folds for the others). LS-PCQA refers to Part I.

| Dataset | Model | PLCC | SRCC | RMSE |
|---|---|---|---|---|
| SJTU-PCQA | CLIP-PCQA | 0.956 | 0.936 | 0.693 |
| SJTU-PCQA | **+ Geometry** | **0.960** | **0.944** | **0.659** |
| LS-PCQA | CLIP-PCQA | 0.755 | 0.736 | 0.533 |
| LS-PCQA | **+ Geometry** | **0.776** | **0.757** | **0.515** |
| BASICS | CLIP-PCQA | 0.932 | 0.872 | 0.382 |
| BASICS | **+ Geometry** | **0.934** | **0.878** | **0.375** |
| WPC | CLIP-PCQA | 0.888 | 0.886 | 10.450 |
| WPC | **+ Geometry** | **0.891** | **0.892** | **10.278** |

Notes:
- SRCC is the primary metric; PLCC and RMSE are computed after a four-parameter logistic fit.
- The SJTU-PCQA, LS-PCQA and BASICS baseline numbers are those reported by the original paper (batch size 16). The WPC baseline was reproduced by us. The original paper reports 0.894 / 0.890 / 10.112 for WPC. Our geometry models were trained with batch size 4.
- In cross-dataset evaluation (train on one dataset, test on another), the geometry features did **not** consistently improve generalization.

## Ablation study

The 22 descriptors are grouped into six feature groups, selectable with `--ablation_mask` (groups to zero out):

| Group | Feature indices | Features |
|---|---|---|
| `density` | 0 | points per bounding-box volume |
| `radial` | 1–3 | mean / std / max distance to centroid |
| `bbox` | 4–7 | normalized box sides, box diagonal |
| `eigenvalues` | 8–10 | normalized PCA eigenvalues |
| `shape` | 11–18 | linearity, planarity, scattering, curvature, anisotropy, omnivariance, eigenentropy, surface variation |
| `normal` | 19–21 | unsigned normal components |

Two studies are provided:

- **Leave-one-group-out** (`run_ablation.sh`): removes one group at a time from the full 22-feature model (7 runs per dataset, full k-fold).
- **Hierarchical feature selection** (`run_ablation_hierarchical.sh`): forward selection from the CLIP-PCQA baseline. The groups are paired as (eigenvalues, shape), (density, bbox) and (radial, normal). Phase 1 tests a, b and a+b within each pair, Phase 2 combines the best of each pair (13 runs per dataset, fold 1 only).

Main findings:
- The usefulness of geometric features depends strongly on the distortion types of the dataset. Eigenvalue-based features help on compression/geometry-dominated data (BASICS, SJTU-PCQA) and can hurt on color-distortion-heavy data (LS-PCQA, WPC).
- Eigenvalues and shape descriptors are mathematically coupled (shape descriptors are derived from the eigenvalues). Activating both together can add redundant, collinear signals.
- Smaller, focused feature subsets outperformed larger combinations in the hierarchical study. The full 22-feature model was never the worst configuration.
- The hierarchical study uses a single fold, so its results have high variance and should be interpreted with care.

All ablation logs are in `logs/`.

## Installation

The original project used Python 3.8 and CUDA 12.4 on Ubuntu 20.04. Our experiments ran inside a Singularity container with Python 3.10 and PyTorch on NVIDIA Tesla P100 GPUs.

```bash
git clone https://github.com/achmadkhalidm/<this-repository>.git
cd <this-repository>
pip install -r requirements.txt
```

A `Dockerfile` is included for container-based setups. `get_projections.py` additionally requires `pytorch3d`.

## Data preparation

**Projected maps.** Download the projected color and depth maps from the links in the [original CLIP-PCQA README](https://github.com/Olivialyt/CLIP-PCQA#-data-preparation), or generate them with `get_projections.py`. Expected layout:

```
dataset/
├── LS-PCQA_maps/{6view,6view_depth}
├── SJTU-PCQA_maps/{6view,6view_depth}
├── BASICS_maps/{6view,6view_depth}
└── WPC_maps/{6view,6view_depth}
```

**Point clouds (needed for the geometry branch).** Download the point clouds of the respective datasets (SJTU-PCQA, LS-PCQA, BASICS, WPC) and pass their folder with `--data_dir_pc`. The folder is searched recursively. If a distorted sample such as `statue_16.ply` or `Duck_GammaNoise_3.ply` is not found, the loader falls back to the reference point cloud (`statue.ply`, `Duck.ply`).

**Splits.** The k-fold train/test CSVs (split by reference content) are in `csvfiles/`.

## Training

CLIP-PCQA + Geometry on LS-PCQA (Part I):

```bash
python -u main.py \
  --database LS_PCQA_part \
  --k_fold_num 5 \
  --learning_rate 0.000004 \
  --batch_size 4 \
  --img_length_read 6 \
  --num_epochs 50 \
  --use_geometry \
  --geom_num_points 2048 \
  --data_dir_color ./dataset/LS-PCQA_maps/6view \
  --data_dir_depth ./dataset/LS-PCQA_maps/6view_depth \
  --data_dir_pc ./dataset/LS-PCQA_pc \
  2>&1 | tee logs/LS_PCQA_part_geom.log
```

Original CLIP-PCQA (no geometry): omit `--use_geometry` and `--data_dir_pc`.

Supported values for `--database`: `SJTU` (use `--k_fold_num 9`), `LS_PCQA_part`, `BASICS`, `WPC` (use `--k_fold_num 5`).

The best model of each fold (lowest training loss) is saved to `ckpts/<database>_<fold>_best_model.pth`.

Ablation example (zero out the density and normal groups):

```bash
python -u main.py --database LS_PCQA_part --k_fold_num 1 --use_geometry \
  --ablation_mask density,normal \
  --data_dir_color ./dataset/LS-PCQA_maps/6view \
  --data_dir_depth ./dataset/LS-PCQA_maps/6view_depth \
  --data_dir_pc ./dataset/LS-PCQA_pc
```

Training on a complete dataset (for cross-dataset evaluation) is done with `train_total.py` / `train_total.sh`, which saves to `total_ckpts/`. `cross_validation_geom.py` then evaluates the models across datasets.


## Acknowledgements

**Foundation**
- [CLIP-PCQA](https://github.com/Olivialyt/CLIP-PCQA) (Liu et al., AAAI 2025) is the foundation of this repository: architecture, training pipeline, losses, data splits and CLIP implementation.
- The original CLIP-PCQA in turn builds on [MM-PCQA](https://github.com/zzc-1998/MM-PCQA) (Zhang et al.), [CoOp](https://github.com/KaiyangZhou/CoOp) and [CLIP](https://github.com/openai/CLIP) (Radford et al., 2021). Please acknowledge these projects as well.

**Datasets**
- SJTU-PCQA: Yang et al., *Predicting the Perceptual Quality of Point Cloud: A 3D-to-2D Projection-Based Exploration*, IEEE TMM 2021.
- WPC: Liu et al., *Perceptual Quality Assessment of Colored 3D Point Clouds*, IEEE TVCG 2023.
- LS-PCQA: Liu et al., *Point Cloud Quality Assessment: Dataset Construction and Learning-based No-Reference Metric*, 2022 ([arXiv:2012.11895](https://arxiv.org/abs/2012.11895)).
- BASICS: Ak et al., *BASICS: Broad Quality Assessment of Static Point Clouds in a Compression Scenario*, IEEE TMM 2024.

**Geometry features**
- The covariance-eigenvalue descriptors (linearity, planarity, scattering, anisotropy, omnivariance, eigenentropy, surface variation) follow Weinmann et al., *Semantic Point Cloud Interpretation Based on Optimal Neighborhoods, Relevant Features and Efficient Classifiers*, ISPRS J. Photogramm. Remote Sens. 2015.
- The general feature set is informed by the survey of Otepka et al., *Georeferenced Point Clouds: A Survey of Features and Point Cloud Management*, ISPRS Int. J. Geo-Inf. 2013.

**Training and formats**
- Optimizer: Adam (Kingma & Ba, 2014). Point cloud format: PLY (Turk, 1994).

**Further reading**
- Porcu et al., *No-Reference Objective Quality Metrics for 3D Point Clouds: A Review*, Sensors 2024, is a good overview of the NR-PCQA field.

**People**
- Geometry branch developed together with Thanh Hung Mai (@maithanhhung5).
- Developed as part of a project at TU Berlin.


## License

This repository is derived from CLIP-PCQA. For now, please refer to the [original repository](https://github.com/Olivialyt/CLIP-PCQA) for licensing terms.

## Citation

For now, if you use this code, please cite the original CLIP-PCQA paper:

```bibtex
@article{liu2025clip,
  title={CLIP-PCQA: Exploring Subjective-Aligned Vision-Language Modeling for Point Cloud Quality Assessment},
  journal={Proceedings of the AAAI Conference on Artificial Intelligence},
  author={Liu, Yating and Zhang, Yujie and Shan, Ziyu and Xu, Yiling},
  url={https://ojs.aaai.org/index.php/AAAI/article/view/32607},
  year={2025},
  month={Apr.},
  volume={39},
  number={6},
  pages={5694-5702}
}
```

<details>
<summary>BibTeX of all cited works</summary>

```bibtex
@misc{liu2025,
      title={CLIP-PCQA: Exploring Subjective-Aligned Vision-Language Modeling for Point Cloud Quality Assessment}, 
      author={Yating Liu and Yujie Zhang and Ziyu Shan and Yiling Xu},
      year={2025},
      eprint={2501.10071},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2501.10071}, 
}

@article{radford2021clip,
  title   = {Learning Transferable Visual Models From Natural Language Supervision},
  author  = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
  year    = {2021},
  journal = {arXiv preprint arXiv:2103.00020},
  doi     = {10.48550/arXiv.2103.00020}
}

@article{mmpcqa,
  title={MM-PCQA: Multi-modal learning for no-reference point cloud quality assessment}, 
  author={Zicheng Zhang and Wei Sun and Xiongkuo Min and Quan Zhou and Jun He and Qiyuan Wang and Guangtao Zhai},
  year={2023},
  eprint={2209.00244},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2209.00244}, 
}

@article{weinmann2015semantic,
  title   = {Semantic Point Cloud Interpretation Based on Optimal Neighborhoods, Relevant Features and Efficient Classifiers},
  author  = {Weinmann, Martin and Jutzi, Boris and Hinz, Stefan and Mallet, Clément},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume  = {105},
  pages   = {286--304},
  year    = {2015},
  doi     = {10.1016/j.isprsjprs.2015.01.016}
}

@article{Otepka2013GeoreferencedPointClouds,
  author    = {Johannes Otepka and Sajid Ghuffar and Christoph Waldhauser and Ronald Hochreiter and Norbert Pfeifer},
  title     = {Georeferenced Point Clouds: A Survey of Features and Point Cloud Management},
  journal   = {ISPRS International Journal of Geo-Information},
  volume    = {2},
  number    = {4},
  pages     = {1038--1065},
  year      = {2013},
  doi       = {10.3390/ijgi2041038},
  url       = {https://www.mdpi.com/2220-9964/2/4/1038}
}

@ARTICLE{sjtupaper,
  author={Yang, Qi and Chen, Hao and Ma, Zhan and Xu, Yiling and Tang, Rongjun and Sun, Jun},
  journal={IEEE Transactions on Multimedia}, 
  title={Predicting the Perceptual Quality of Point Cloud: A 3D-to-2D Projection-Based Exploration}, 
  year={2021},
  volume={23},
  number={},
  pages={3877-3891},
  keywords={Three-dimensional displays;Distortion;Image color analysis;Indexes;Distortion measurement;Image edge detection;3D-to-2D projection;point cloud;image features;quality assessment},
  doi={10.1109/TMM.2020.3033117}}

@ARTICLE{wpcpaper,
  author={Liu, Qi and Su, Honglei and Duanmu, Zhengfang and Liu, Wentao and Wang, Zhou},
  journal={IEEE Transactions on Visualization and Computer Graphics}, 
  title={Perceptual Quality Assessment of Colored 3D Point Clouds}, 
  year={2023},
  volume={29},
  number={8},
  pages={3642-3655},
  keywords={Point cloud compression;Monitoring;Color;Databases;Colored noise;Three-dimensional displays;Quality assessment;Point cloud;subjective quality assessment;attention model;objective quality assessment},
  doi={10.1109/TVCG.2022.3167151}}

@misc{lspaper,
      title={Point Cloud Quality Assessment: Dataset Construction and Learning-based No-Reference Metric}, 
      author={Yipeng Liu and Qi Yang and Yiling Xu and Le Yang},
      year={2022},
      eprint={2012.11895},
      archivePrefix={arXiv},
      primaryClass={eess.IV},
      url={https://arxiv.org/abs/2012.11895}, 
}

@article{basicspaper,
   title={BASICS: Broad Quality Assessment of Static Point Clouds in a Compression Scenario},
   volume={26},
   ISSN={1941-0077},
   url={http://dx.doi.org/10.1109/TMM.2024.3355642},
   DOI={10.1109/tmm.2024.3355642},
   journal={IEEE Transactions on Multimedia},
   publisher={Institute of Electrical and Electronics Engineers (IEEE)},
   author={Ak, Ali and Zerman, Emin and Quach, Maurice and Chetouani, Aladine and Smolic, Aljosa and Valenzise, Giuseppe and Le Callet, Patrick},
   year={2024},
   pages={6730–6742} }

@article{adam,
  title={Adam: A Method for Stochastic Optimization}, 
  author={Diederik P. Kingma, Jimmy Ba},
  year={2014},
  eprint={1412.6980},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/1412.6980}, 
}

@misc{turk1994ply,
  author       = {Greg Turk},
  title        = {The PLY Polygon File Format},
  year         = {1994},
  howpublished = {\url{http://www.paulbourke.net/dataformats/ply/}},
  note         = {Stanford University, Computer Graphics Laboratory}
}

@article{lavado2024nrpcqa,
AUTHOR = {Porcu, Simone and Marche, Claudio and Floris, Alessandro},
TITLE = {No-Reference Objective Quality Metrics for 3D Point Clouds: A Review},
JOURNAL = {Sensors},
VOLUME = {24},
YEAR = {2024},
NUMBER = {22},
ARTICLE-NUMBER = {7383},
URL = {https://www.mdpi.com/1424-8220/24/22/7383},
PubMedID = {39599159},
ISSN = {1424-8220},
DOI = {10.3390/s24227383}
}
```

</details>
