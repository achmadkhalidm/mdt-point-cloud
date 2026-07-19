# Geometry Branch

CLIP-PCQA now includes an optional geometry stream `G` for fusing point-cloud descriptors with CLIP color/depth features.

## Descriptor Function

`utils/geometry_features.py` provides:

```python
compute_geom_features(points)
```

Input shapes:

- `[N, 3]`: one point cloud patch.
- `[B, N, 3]`: batched patches.

Output shape:

- `[22]` or `[B, 22]`.

The descriptors include density, radial spread, bounding-box statistics, covariance eigenvalues, linearity, planarity, scattering, curvature, anisotropy, omnivariance, eigenentropy, surface variation, and dominant normal direction.

## Model Integration

`models/CLIPPCQA_Net.py` adds:

- `geom_mlp`: projects 22 geometry descriptors to CLIP feature dimension.
- `geom_fusion`: fuses CLIP image features and geometry features before text-quality logits.

The forward method remains backward compatible:

```python
model(texture_imgs, depth_imgs)
```

Geometry-enabled call:

```python
texture_f, depth_f, score, pred_dis, pred_cdf = model(
    texture_imgs,
    depth_imgs,
    point_patches=points,  # [B, N, 3] or [B, P, N, 3]
)
```

## Training

Enable geometry with point-cloud files stored as `.xyz`, `.txt`, `.npy`, or `.pt`:

```bash
python -u main.py \
  --use_geometry \
  --data_dir_pc ./dataset/SJTU-PCQA_points \
  --geom_num_points 2048 \
  --data_dir_color ./dataset/SJTU-PCQA_maps/6view \
  --data_dir_depth ./dataset/SJTU-PCQA_maps/6view_depth
```

Point-cloud filenames should match CSV `name` stems, for example `cube.ply` in CSV maps to `cube.xyz`.
