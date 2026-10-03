import os
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data.dataset import Dataset
import random
from torchvision import transforms
from torch.utils import data
from PIL import Image

class CLIPPCQA_Dataset(data.Dataset):
    """Read data from the original dataset for feature extraction"""
    def __init__(
        self,
        data_dir_color,
        data_dir_depth,
        datainfo_path,
        raw_score_path,
        transform,
        crop_size = 224,
        img_length_read = 6,
        is_train = True,
        data_dir_pc = "",
        use_geometry = False,
        geom_num_points = 2048,
    ):
        super(CLIPPCQA_Dataset, self).__init__()
        dataInfo = pd.read_csv(datainfo_path, header = 0, sep=',', index_col=False, encoding="utf-8-sig")
        self.dataInfo = dataInfo
        self.raw_score = pd.read_csv(raw_score_path, header = 0, sep=',', index_col=False, encoding="utf-8-sig")
        self.ply_name = dataInfo[['name']]
        self.ply_mos = dataInfo['mos']
        self.crop_size = crop_size
        self.data_dir_color = data_dir_color
        self.data_dir_depth = data_dir_depth
        self.transform = transform
        self.img_length_read = img_length_read
        self.length = len(self.ply_name)
        self.is_train = is_train
        self.data_dir_pc = data_dir_pc
        self.use_geometry = use_geometry
        self.geom_num_points = geom_num_points
        self.geom_path_columns = ["pointcloud", "point_cloud", "pc_path", "path", "name"]
        self.pc_file_index = self._build_point_cloud_index() if self.use_geometry and self.data_dir_pc else {}

    def _build_point_cloud_index(self):
        index = {}
        supported_exts = (".ply", ".xyz", ".txt", ".npy", ".pt")
        for root, _, files in os.walk(self.data_dir_pc):
            for filename in files:
                if filename.lower().endswith(supported_exts):
                    stem = os.path.splitext(filename)[0]
                    path = os.path.join(root, filename)
                    index.setdefault(stem, path)
                    index.setdefault(stem.lower(), path)
        return index

    def _candidate_point_cloud_stems(self, key):
        stem = os.path.splitext(os.path.basename(str(key)))[0]
        candidates = [stem]

        # SJTU distorted samples can be named statue_16.ply while the
        # corresponding reference point cloud is statue.ply.
        candidates.append(re.sub(r"_\d+$", "", stem))

        # WPC-style samples keep the reference object before these distortion tags.
        candidates.append(re.sub(r"_(gQP|gsigma|level|pqs|tsl)_.*$", "", stem))

        # LS-PCQA/BASICS-style samples keep the object before the distortion token.
        for token in [
            "Octree",
            "GammaNoise",
            "MultiplicativeGaussianNoise",
            "reconstruction",
            "limitlossyG-lossyA",
            "LumaNoise",
            "lossless-geom-lossy-attrs",
        ]:
            marker = "_" + token
            if marker in stem:
                candidates.append(stem.split(marker)[0])

        prefix_matches = [
            indexed_stem for indexed_stem in self.pc_file_index
            if stem.startswith(indexed_stem + "_")
        ]
        candidates.extend(sorted(prefix_matches, key=len, reverse=True))

        unique_candidates = []
        for candidate in candidates:
            if candidate and candidate not in unique_candidates:
                unique_candidates.append(candidate)
        return unique_candidates

    def _read_ply_xyz(self, pc_path):
        try:
            import open3d as o3d
            return np.asarray(o3d.io.read_point_cloud(pc_path).points, dtype=np.float32)
        except Exception:
            pass

        with open(pc_path, "rb") as f:
            header_lines = []
            while True:
                line = f.readline()
                if not line:
                    raise ValueError(f"Invalid PLY header: {pc_path}")
                decoded = line.decode("ascii", errors="ignore").strip()
                header_lines.append(decoded)
                if decoded == "end_header":
                    break

            fmt = next(line for line in header_lines if line.startswith("format ")).split()[1]
            vertex_count = 0
            vertex_props = []
            in_vertex = False
            for line in header_lines:
                parts = line.split()
                if len(parts) >= 3 and parts[0] == "element":
                    in_vertex = parts[1] == "vertex"
                    if in_vertex:
                        vertex_count = int(parts[2])
                elif in_vertex and len(parts) >= 3 and parts[0] == "property" and parts[1] != "list":
                    vertex_props.append((parts[2], parts[1]))

            prop_names = [name for name, _ in vertex_props]
            if not all(axis in prop_names for axis in ["x", "y", "z"]):
                raise ValueError(f"PLY file does not contain x/y/z properties: {pc_path}")

            if fmt == "ascii":
                data = np.loadtxt(f, max_rows=vertex_count)
                cols = [prop_names.index(axis) for axis in ["x", "y", "z"]]
                return data[:, cols].astype(np.float32)

            if fmt != "binary_little_endian":
                raise ValueError(f"Unsupported PLY format '{fmt}' in {pc_path}")

            dtype_map = {
                "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
                "short": "<i2", "ushort": "<u2", "int16": "<i2", "uint16": "<u2",
                "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4",
                "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
            }
            dtype = np.dtype([(name, dtype_map[prop_type]) for name, prop_type in vertex_props])
            data = np.frombuffer(f.read(vertex_count * dtype.itemsize), dtype=dtype, count=vertex_count)
            return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)

    def _resolve_point_cloud_path(self, idx, img_name):
        row = self.dataInfo.iloc[idx]

        keys = []
        for column in self.geom_path_columns:
            if column in row and pd.notna(row[column]):
                keys.append(str(row[column]))

        keys.append(img_name)

        for key in keys:
            if key in self.pc_file_index:
                return self.pc_file_index[key]
            if str(key).lower() in self.pc_file_index:
                return self.pc_file_index[str(key).lower()]

            # try absolute or relative paths
            key_path = key if os.path.isabs(key) else os.path.join(self.data_dir_pc, key)
            if os.path.exists(key_path):
                return key_path

            for stem in self._candidate_point_cloud_stems(key):
                if stem in self.pc_file_index:
                    return self.pc_file_index[stem]
                if stem.lower() in self.pc_file_index:
                    return self.pc_file_index[stem.lower()]

                for ext in [".ply", ".xyz", ".txt", ".npy", ".pt"]:
                    candidate = os.path.join(self.data_dir_pc, stem + ext)
                    if os.path.exists(candidate):
                        return candidate

        examples = list(self.pc_file_index.keys())[:10]
        raise FileNotFoundError(
            f"Point cloud file not found for {img_name} in {self.data_dir_pc}. "
            f"Tried exact sample names and reference-name fallbacks. Indexed examples: {examples}"
        )


    def _load_point_cloud(self, idx, img_name):
        pc_path = self._resolve_point_cloud_path(idx, img_name)
        if pc_path.endswith(".npy"):
            points = np.load(pc_path)
        elif pc_path.endswith(".pt"):
            points = torch.load(pc_path)
            if torch.is_tensor(points):
                points = points.detach().cpu().numpy()
        elif pc_path.endswith(".ply"):
            points = self._read_ply_xyz(pc_path)
        else:
            points = np.loadtxt(pc_path)

        points = np.asarray(points, dtype=np.float32)[:, :3]
        if points.shape[0] >= self.geom_num_points:
            indices = np.linspace(0, points.shape[0] - 1, self.geom_num_points).astype(np.int64)
            points = points[indices]
        else:
            pad_count = self.geom_num_points - points.shape[0]
            pad = np.repeat(points[-1:, :], pad_count, axis=0)
            points = np.concatenate([points, pad], axis=0)
        return torch.from_numpy(points)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):

        img_name = self.ply_name.iloc[idx,0] 
        img_channel = 3
        img_height_crop = self.crop_size
        img_width_crop = self.crop_size
       
        img_length_read = self.img_length_read       
        projected_img = torch.zeros([img_length_read, img_channel, img_height_crop, img_width_crop])
        depth_img = torch.zeros([img_length_read, img_channel, img_height_crop, img_width_crop])

        # read images
        img_read_index = 0
        for i in range(img_length_read):
            # load images
            image_name = os.path.join(self.data_dir_color, img_name.split('.')[0] + '_view_' + str(i) + '.png')
            depth_name = os.path.join(self.data_dir_depth, img_name.split('.')[0] + '_view_' + str(i) + '.png')
            if os.path.exists(image_name) and os.path.exists(depth_name):
                read_frame = Image.open(image_name)
                read_frame = read_frame.convert('RGB')
                depth_frame = Image.open(depth_name)
                depth_frame = depth_frame.convert('RGB')

                width, height = read_frame.size
                if width < self.crop_size and width < height:
                    read_frame = transforms.RandomCrop(width)(read_frame)
                    read_frame = transforms.Resize((self.crop_size, self.crop_size))(read_frame)
                    depth_frame = transforms.RandomCrop(width)(depth_frame)
                    depth_frame = transforms.Resize((self.crop_size, self.crop_size))(depth_frame)
                elif height < self.crop_size:
                    read_frame = transforms.RandomCrop(height)(read_frame)
                    read_frame = transforms.Resize((self.crop_size, self.crop_size))(read_frame)
                    depth_frame = transforms.RandomCrop(height)(depth_frame)
                    depth_frame = transforms.Resize((self.crop_size, self.crop_size))(depth_frame)

                read_frame = self.transform(read_frame)
                projected_img[i] = read_frame
                depth_frame = self.transform(depth_frame)
                depth_img[i] = depth_frame

                img_read_index += 1

            elif os.path.exists(image_name):
                print(depth_name)
                print('Depth_image do not exist!')
            else:
                print(image_name)
                print('Image do not exist!')

        if img_read_index < img_length_read:
            for j in range(img_read_index, img_length_read):
                projected_img[j] = projected_img[img_read_index-1]
                depth_img[j] = depth_img[img_read_index-1]

        y_mos = self.ply_mos.iloc[idx]
        y_label = torch.FloatTensor(np.array(y_mos))

        raw_score_rows = self.raw_score[self.raw_score['name'] == img_name]
        if len(raw_score_rows) == 0:
            num_raters = self.raw_score.shape[1] - 1
            raw_score_tensor_data = np.full(num_raters, float(y_mos), dtype=np.float32)
        else:
            raw_score_tensor_data = raw_score_rows.iloc[:, 1:].values.flatten().astype(np.float32)

        if self.use_geometry:
            point_patch = self._load_point_cloud(idx, img_name)
            return projected_img, depth_img, point_patch, y_label, raw_score_tensor_data

        return projected_img, depth_img, y_label, raw_score_tensor_data
