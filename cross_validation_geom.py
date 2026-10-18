import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from scipy.optimize import curve_fit
from scipy import stats
from types import SimpleNamespace

from utils.CLIPPCQA_Dataset import CLIPPCQA_Dataset
from models.CLIPPCQA_Net import CLIPPCQA_Net


# Keep the original CLIP-PCQA logistic fitting and metric procedure.
def logistic_func(X, bayta1, bayta2, bayta3, bayta4):
    logisticPart = 1 + np.exp(
        np.negative(np.divide(X - bayta3, np.abs(bayta4)))
    )
    yhat = bayta2 + np.divide(bayta1 - bayta2, logisticPart)
    return yhat


def fit_function(y_label, y_output):
    beta = [
        np.max(y_label),
        np.min(y_label),
        np.mean(y_output),
        0.5,
    ]
    popt, _ = curve_fit(
        logistic_func,
        y_output,
        y_label,
        p0=beta,
        maxfev=100000000,
    )
    return logistic_func(y_output, *popt)


# Dataset configuration: paths are inside the Singularity container.
DATASETS = {
    "SJTU": {
        "csv": "csvfiles/sjtu_data_info/total.csv",
        "raw": "csvfiles/sjtu_data_info/total_raw_score.csv",
        "color": "/mdt-point-cloud/dataset/SJTU-PCQA_maps/6view",
        "depth": "/mdt-point-cloud/dataset/SJTU-PCQA_maps/6view_depth",
        "pc": "/sjtu-points",
        "scores": [2.0, 4.0, 6.0, 8.0, 10.0],
        "checkpoint": "SJTU_best_model.pth",
    },
    "LS_PCQA_part": {
        "csv": "csvfiles/ls_pcqa_data_info/total.csv",
        "raw": "csvfiles/ls_pcqa_data_info/total_raw_score.csv",
        "color": "/mdt-point-cloud/dataset/LS-PCQA_maps/6view",
        "depth": "/mdt-point-cloud/dataset/LS-PCQA_maps/6view_depth",
        "pc": "/mdt-point-cloud/dataset/LS-PCQA_pc",
        "scores": [1.0, 2.0, 3.0, 4.0, 5.0],
        "checkpoint": "LS_PCQA_part_best_model.pth",
    },
    "BASICS": {
        "csv": "csvfiles/basics_data_info/total.csv",
        "raw": "csvfiles/basics_data_info/total_raw_score.csv",
        "color": "/mdt-point-cloud/dataset/BASICS_maps/6view",
        "depth": "/mdt-point-cloud/dataset/BASICS_maps/6view_depth",
        "pc": "/mdt-point-cloud/dataset/BASICS_pc",
        "scores": [0.0, 1.0, 2.0, 3.0, 4.0],
        "checkpoint": "BASICS_best_model.pth",
    },
}

QUALITY_CLASSES = ["bad", "poor", "fair", "good", "excellent"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Geometry-enabled cross-dataset evaluation for CLIP-PCQA"
    )
    parser.add_argument(
        "--train_dataset",
        required=True,
        choices=list(DATASETS.keys()),
        help="Dataset used to train the checkpoint",
    )
    parser.add_argument(
        "--test_dataset",
        required=True,
        choices=list(DATASETS.keys()),
        help="Dataset used for evaluation",
    )
    parser.add_argument("--geom_num_points", default=2048, type=int)
    parser.add_argument("--img_length_read", default=6, type=int)
    parser.add_argument("--batch_size", default=1, type=int)
    return parser.parse_args()


def main():
    cli_args = parse_args()

    train_name = cli_args.train_dataset
    test_name = cli_args.test_dataset

    if train_name == test_name:
        raise ValueError(
            "Choose different training and test datasets for cross-dataset evaluation."
        )

    # Run from the CLIP-PCQA project directory.
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)

    train_config = DATASETS[train_name]
    test_config = DATASETS[test_name]

    checkpoint_path = os.path.join(
        project_dir, "total_ckpts", train_config["checkpoint"]
    )

    for path in [
        checkpoint_path,
        test_config["csv"],
        test_config["raw"],
        test_config["color"],
        test_config["depth"],
        test_config["pc"],
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file or directory not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(f"Training dataset: {train_name}")
    print(f"Testing dataset:  {test_name}")
    print(f"Checkpoint:       {checkpoint_path}")
    print(f"Geometry enabled: True")
    print(f"Geometry points:  {cli_args.geom_num_points}")
    print(f"Device:           {device}")
    print("=" * 70)

    # Keep the original CLIP-PCQA model configuration.
    model_args = SimpleNamespace(
        n_ctx=16,
        class_token_position="middle",
        csc=True,
        ctx_init="",
        prec="fp32",
        subsample_classes="all",
        use_geometry=True,
    )

    # As in the original cross_validation.py, construct the model with
    # the score scale of the TEST dataset.
    model = CLIPPCQA_Net(
        device,
        model_args,
        test_config["scores"],
        QUALITY_CLASSES,
    )

    state_dict = torch.load(checkpoint_path, map_location="cpu")
    state_dict = {
        key.replace("module.", ""): value
        for key, value in state_dict.items()
    }
    load_info = model.load_state_dict(state_dict, strict=False)

    print(f"Missing checkpoint keys: {len(load_info.missing_keys)}")
    if load_info.missing_keys:
        print("Missing key examples:", load_info.missing_keys[:10])

    print(f"Unexpected checkpoint keys: {len(load_info.unexpected_keys)}")
    if load_info.unexpected_keys:
        print("Unexpected key examples:", load_info.unexpected_keys[:10])

    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    test_dataset = CLIPPCQA_Dataset(
        data_dir_color=test_config["color"],
        data_dir_depth=test_config["depth"],
        datainfo_path=test_config["csv"],
        raw_score_path=test_config["raw"],
        transform=transform,
        crop_size=224,
        img_length_read=cli_args.img_length_read,
        is_train=False,
        data_dir_pc=test_config["pc"],
        use_geometry=True,
        geom_num_points=cli_args.geom_num_points,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cli_args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    y_true = []
    y_pre = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            imgs, depth_imgs, point_patches, mos, original_scores = batch

            imgs = imgs.to(device)
            depth_imgs = depth_imgs.to(device)
            point_patches = point_patches.to(device)

            # Geometry-enabled forward pass used in train_total.py.
            texture_f, depth_f, quality_score, pred_dis, pred_CDF = model(
                imgs,
                depth_imgs,
                point_patches=point_patches,
            )

            y_true.extend(mos.detach().cpu().numpy().reshape(-1).tolist())
            y_pre.extend(
                quality_score.detach().cpu().numpy().reshape(-1).tolist()
            )

            if (batch_idx + 1) % 100 == 0:
                print(f"Evaluated {batch_idx + 1}/{len(test_loader)} batches")

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pre = np.asarray(y_pre, dtype=np.float64)

    if len(y_true) != len(test_dataset):
        raise RuntimeError(
            f"Prediction count ({len(y_true)}) does not match "
            f"test dataset size ({len(test_dataset)})."
        )

    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pre)):
        raise ValueError("Ground-truth MOS or predictions contain NaN/Inf values.")

    # Same metric procedure as the original script:
    # logistic-mapped predictions for PLCC/RMSE; raw predictions for
    # SROCC/KROCC.
    y_output_logistic = fit_function(y_true, y_pre)

    test_PLCC = stats.pearsonr(y_output_logistic, y_true)[0]
    test_SROCC = stats.spearmanr(y_pre, y_true)[0]
    test_RMSE = np.sqrt(((y_output_logistic - y_true) ** 2).mean())
    test_KROCC = stats.kendalltau(y_pre, y_true)[0]

    print("\nCross-dataset evaluation results")
    print(f"Train dataset: {train_name}")
    print(f"Test dataset:  {test_name}")
    print(
        "PLCC={:.4f}, SROCC={:.4f}, RMSE={:.4f}, KROCC={:.4f}".format(
            test_PLCC, test_SROCC, test_RMSE, test_KROCC
        )
    )

    results_dir = os.path.join(project_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    result_name = f"geom_{train_name}_to_{test_name}"
    metrics_path = os.path.join(results_dir, result_name + ".csv")
    predictions_path = os.path.join(results_dir, result_name + "_predictions.csv")

    pd.DataFrame([{
        "train_dataset": train_name,
        "test_dataset": test_name,
        "checkpoint": os.path.basename(checkpoint_path),
        "geometry_enabled": True,
        "geom_num_points": cli_args.geom_num_points,
        "num_test_samples": len(y_true),
        "PLCC": test_PLCC,
        "SROCC": test_SROCC,
        "RMSE": test_RMSE,
        "KROCC": test_KROCC,
    }]).to_csv(metrics_path, index=False)

    test_info = pd.read_csv(
        test_config["csv"],
        header=0,
        sep=",",
        index_col=False,
        encoding="utf-8-sig",
    )

    predictions_df = pd.DataFrame({
        "name": test_info["name"].iloc[:len(y_true)].to_list(),
        "mos": y_true,
        "prediction": y_pre,
        "prediction_logistic": y_output_logistic,
    })
    predictions_df.to_csv(predictions_path, index=False)

    print(f"\nMetrics saved to:     {metrics_path}")
    print(f"Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()
