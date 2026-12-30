import os
import re
import warnings

import cv2
import numpy as np
import torch
from sklearn.cluster import mean_shift
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Set via environment variable SPECTRUMNET_PATH, --dataset-path CLI arg, configs.DATASET_PATH, or directly here
SpectrumNetDatasetPath = os.environ.get('SPECTRUMNET_PATH', '')

HEIGHT_LIST = [0.15, 3.0, 20.0]  # 1.5m, 30m, 200m in 10m units
FREQUENCIES_LIST = [15, 150, 170, 350, 2200]  # in 10 MHz units
GEOGRAPHIC_ITEMS = {
    'urban': ['05.Suburban', '06.DenseUrban', '07.Rural', '08.OrdinaryUrban'],
    'water': ['03.Ocean', '04.Lake'],
    'nature': ['01.Grassland', '02.Island', '09.Desert', '10.Mountainous', '11.Forest'],
}


def _resolve_dataset_path(dataset_path=None):
    path = dataset_path or SpectrumNetDatasetPath or os.environ.get('SPECTRUMNET_PATH', '')
    if not path:
        raise ValueError(
            "SpectrumNet dataset path is not configured. "
            "Set SPECTRUMNET_PATH, pass --dataset-path, or set SpectrumNetDatasetPath in data_process/dataset.py."
        )
    if not os.path.isdir(path):
        raise FileNotFoundError(f"SpectrumNet dataset directory not found: {path}")
    return path


def _read_index_lines(dataset_path):
    index_file = os.path.join(dataset_path, "index.txt")
    if not os.path.exists(index_file):
        get_index(dataset_path)
    with open(index_file, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def get_index(dataset_path):
    index_path = os.path.join(dataset_path, 'png')
    if not os.path.isdir(index_path):
        raise FileNotFoundError(f"Expected 'png' directory inside dataset path: {index_path}")
    seq = []
    for root, _, files in os.walk(index_path):
        for f in files:
            if 'z00' in f:
                seq.append(os.path.join(root, f))
    with open(os.path.join(dataset_path, "index.txt"), "w") as fo:
        fo.write('\n'.join(sorted(seq)))


def get_info(dataset_path, file_path):
    # Handle index.txt files created on either Linux or Windows
    norm_path = file_path.replace('\\', '/')
    file_name = os.path.basename(norm_path)

    match = re.match(r"T(\d+)C(\d+)D(\d+)_n(\d+)_f(\d+)", file_name)
    if match is None:
        raise ValueError(f"Unexpected SpectrumNet filename format: {file_name}")
    T, C, D, n, f = match.groups()

    paths = [file_path, file_path.replace('z00', 'z01'), file_path.replace('z00', 'z02')]
    maps = []
    for p in paths:
        img = cv2.imread(p, 0)
        if img is None:
            raise FileNotFoundError(f"Failed to read radio map image: {p}")
        maps.append(img)
    radiomap = np.stack(maps)

    npz_path = os.path.join(dataset_path, 'npz', f"T{T}C{C}D{D}_n{n}_bdtr.npz")
    with np.load(npz_path) as mat:
        building, terrain = mat['inBldg_zyx'], mat['terrain_yx']

    frequencies = FREQUENCIES_LIST[int(f)]
    env = int(T)

    return radiomap, building, terrain, frequencies, env


def point_cloud_sample(radiomap, building, sparse_num, point_cloud_height):
    if point_cloud_height not in (0, 1, 2):
        raise ValueError(f"Invalid point_cloud_height: {point_cloud_height}. Expected 0, 1, or 2.")

    p = 1.0 - building[point_cloud_height].reshape(-1)
    p = p / np.sum(p)

    random_point = np.random.choice(128 * 128, sparse_num, replace=False, p=p)
    random_point_x = random_point // 128
    random_point_y = random_point % 128

    radio_ch = radiomap[point_cloud_height, random_point_x, random_point_y]
    height_ch = np.full_like(radio_ch, HEIGHT_LIST[point_cloud_height], dtype=np.float32)

    point_cloud = np.stack([random_point_x, random_point_y, height_ch, radio_ch], axis=1)
    return point_cloud


def mixed_point_cloud_sample(radiomap, building, sparse_num):
    point_cloud_list = []
    for point_cloud_height in range(3):
        pc = point_cloud_sample(radiomap, building, sparse_num, point_cloud_height)
        point_cloud_list.append(torch.as_tensor(pc, dtype=torch.float32))

    point_cloud_pool = torch.cat(point_cloud_list, dim=0)
    idx = np.random.choice(point_cloud_pool.shape[0], sparse_num, replace=False)
    point_cloud_list.append(point_cloud_pool[idx])
    return point_cloud_list


def _mixed_sample_core(radiomap, building, sparse_num):
    if radiomap.shape != (3, 128, 128) or building.shape != (3, 128, 128):
        raise ValueError(
            f"Expected radiomap and building shape (3, 128, 128), got {radiomap.shape} and {building.shape}"
        )
    if sparse_num <= 0:
        raise ValueError(f"sparse_num must be positive, got {sparse_num}")

    sampled_map = np.full_like(radiomap, -1.0, dtype=np.float32)
    free_indices = np.argwhere(building == 0)
    available_points = len(free_indices)
    if available_points < sparse_num:
        raise ValueError(
            f"Available non-building pixels ({available_points}) < requested sparse_num ({sparse_num})"
        )

    selected_indices = np.random.choice(available_points, size=sparse_num, replace=False)
    selected = free_indices[selected_indices]  # (sparse_num, 3): [h, row, col]
    h_idx, row_idx, col_idx = selected[:, 0], selected[:, 1], selected[:, 2]

    radio_vals = radiomap[h_idx, row_idx, col_idx]
    sampled_map[h_idx, row_idx, col_idx] = radio_vals

    height_vals = np.asarray(HEIGHT_LIST, dtype=np.float32)[h_idx]
    point_cloud = np.stack([row_idx, col_idx, height_vals, radio_vals], axis=1).astype(np.float32)
    return point_cloud, sampled_map


def mixed_sample(radiomap, building, sparse_num):
    _, sampled_map = _mixed_sample_core(radiomap, building, sparse_num)
    return sampled_map


def simple_sample(radiomap, building, sparse_num):
    sampled_map = np.full_like(radiomap, -1.0, dtype=np.float32)

    for channel in range(3):
        free_indices = np.argwhere(building[channel] == 0)
        available_points = len(free_indices)
        if available_points < sparse_num:
            raise ValueError(
                f"Channel {channel}: available non-building pixels ({available_points}) < sparse_num ({sparse_num})"
            )

        selected_indices = np.random.choice(available_points, size=sparse_num, replace=False)
        selected = free_indices[selected_indices]
        sampled_map[channel, selected[:, 0], selected[:, 1]] = radiomap[
            channel, selected[:, 0], selected[:, 1]
        ]

    return sampled_map


class SpectrumNetDataset(Dataset):
    def __init__(self, dataset_path, indices, sparse_num, point_cloud_height):
        self.dataset_path = dataset_path
        self.indices = indices
        self.point_cloud_height = point_cloud_height
        self.radio_maps = _read_index_lines(dataset_path)
        self.sparse_num = sparse_num

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        index = self.indices[idx]
        radiomap, building, terrain, frequencies, env = get_info(
            self.dataset_path, self.radio_maps[index]
        )

        # Normalize radio map to [-1, 1] for diffusion training, terrain to ~[0, 1]
        radiomap = radiomap.astype(np.float32) * 2.0 / 255.0 - 1.0
        terrain = (terrain.astype(np.float32) + 2.0) / 190.0

        if self.point_cloud_height != "mix":
            point_cloud = point_cloud_sample(
                radiomap, building, self.sparse_num, self.point_cloud_height
            )
            sampled_map = simple_sample(radiomap, building, self.sparse_num)
        else:
            point_cloud, sampled_map = _mixed_sample_core(radiomap, building, self.sparse_num)

        return (
            torch.as_tensor(point_cloud, dtype=torch.float32),
            torch.as_tensor(sampled_map, dtype=torch.float32).view(3, 128, 128),
            torch.as_tensor(building, dtype=torch.float32).view(3, 128, 128),
            torch.as_tensor(terrain, dtype=torch.float32).view(1, 128, 128),
            torch.tensor(frequencies, dtype=torch.float32),
            torch.tensor(env, dtype=torch.float32),
            torch.as_tensor(radiomap, dtype=torch.float32).view(3, 128, 128),
        )


def random_sample(dense_image, num=500, CHANNEL_SIZE=5):
    random_point = np.random.choice(256 * 256, num, replace=False)
    random_point_x = random_point // 256
    random_point_y = random_point % 256

    sample_mat = np.zeros((CHANNEL_SIZE, 256, 256))
    sample_mat[:, random_point_x, random_point_y] = dense_image[:, random_point_x, random_point_y]
    return sample_mat


def get_transmitter_pos_GT(dataset_path):
    file_list = _read_index_lines(dataset_path)

    seq = []
    for file_path in tqdm(file_list):
        radiomap = cv2.imread(file_path, 0)
        if radiomap is None:
            raise FileNotFoundError(f"Failed to read radio map image: {file_path}")
        X = np.argwhere(radiomap > np.max(radiomap) * 0.8)
        weighted_centers, _ = mean_shift(X, bandwidth=10)
        seq.append(
            ' '.join(map(lambda a: f"{int(np.around(a[0]))},{int(np.around(a[1]))}", weighted_centers))
        )

    with open(os.path.join(dataset_path, "transmitter_pos.txt"), "w") as fo:
        fo.write('\n'.join(seq))


class TPNetDataset(Dataset):
    def __init__(self, dataset_path, indices, sparse_num, point_cloud_height):
        self.dataset_path = dataset_path
        self.indices = indices
        self.point_cloud_height = point_cloud_height
        self.radio_maps = _read_index_lines(dataset_path)

        tx_file = os.path.join(dataset_path, "transmitter_pos.txt")
        if not os.path.exists(tx_file):
            get_transmitter_pos_GT(dataset_path)
        with open(tx_file, 'r') as f:
            self.transmitter_pos = [line.strip() for line in f if line.strip()]
        self.sparse_num = sparse_num

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        index = self.indices[idx]
        radiomap, building, terrain, frequencies, env = get_info(
            self.dataset_path, self.radio_maps[index]
        )

        radiomap = radiomap.astype(np.float32) * 2.0 / 255.0 - 1.0
        terrain = (terrain.astype(np.float32) + 2.0) / 190.0

        point_cloud = point_cloud_sample(radiomap, building, self.sparse_num, self.point_cloud_height)
        transmitter_pos_mat = torch.zeros((128, 128), dtype=torch.float32)

        for p in self.transmitter_pos[index].split(' '):
            if not p:
                continue
            p_x, p_y = p.split(',')
            transmitter_pos_mat[int(p_x), int(p_y)] = 1.0

        return (
            torch.as_tensor(point_cloud, dtype=torch.float32),
            torch.as_tensor(building, dtype=torch.float32).view(3, 128, 128),
            torch.as_tensor(terrain, dtype=torch.float32).view(1, 128, 128),
            torch.tensor(frequencies, dtype=torch.float32),
            torch.tensor(env, dtype=torch.float32),
            transmitter_pos_mat.view(1, 128, 128),
        )


def get_dataloader(type,
                   batch_size,
                   point_cloud_height,
                   sparse_num,
                   channel_num="all",
                   Geographic_type="all",
                   dist_train=False,
                   num_workers=None,
                   prefetch_factor=4,
                   dataset_path=None,
                   shuffle=None,
                   pin_memory=True):
    train_percent = 0.8

    if num_workers is None:
        num_workers = min(8, os.cpu_count() or 1)

    dataset_path = _resolve_dataset_path(dataset_path)
    radio_maps = _read_index_lines(dataset_path)

    all_indices = {}
    for n, item_path in enumerate(radio_maps):
        if channel_num == 'all' or channel_num in item_path:
            norm_path = item_path.replace('\\', '/')
            label = os.path.basename(os.path.dirname(norm_path))
            all_indices.setdefault(label, []).append(n)

    geographic_groups = {'all': list(all_indices.keys()), **GEOGRAPHIC_ITEMS}

    train_indices = []
    test_indices = []

    if Geographic_type in all_indices:
        selected_types = [Geographic_type]
    elif Geographic_type in geographic_groups:
        selected_types = [t for t in geographic_groups[Geographic_type] if t in all_indices]
    else:
        raise ValueError(
            f"Unknown Geographic_type: {Geographic_type!r}. "
            f"Available types: {sorted(all_indices.keys()) + list(geographic_groups.keys())}"
        )

    # Group by scene ID (T*C*D*_n*) so all frequencies of a scene stay in the same split
    for sub_geo in selected_types:
        idx_list = all_indices[sub_geo]
        scene_groups = {}
        for idx in idx_list:
            fname = os.path.basename(radio_maps[idx].replace('\\', '/'))
            match = re.match(r"(T\d+C\d+D\d+_n\d+)", fname)
            scene_id = match.group(1) if match else fname
            scene_groups.setdefault(scene_id, []).append(idx)

        scenes = list(scene_groups.values())
        type_data_size = len(scenes)
        split_offset = int(type_data_size * (train_percent - 0.5))
        for group in scenes[::2]:
            train_indices.extend(group)
        for group in scenes[1::2][:split_offset]:
            train_indices.extend(group)
        for group in scenes[1::2][split_offset:]:
            test_indices.extend(group)

    if type == 'SpectrumNet':
        dataset = SpectrumNetDataset(
            dataset_path=dataset_path,
            indices=train_indices,
            sparse_num=sparse_num,
            point_cloud_height=point_cloud_height,
        )
        default_shuffle = True
    elif type == 'SpectrumNet_test':
        dataset = SpectrumNetDataset(
            dataset_path=dataset_path,
            indices=test_indices,
            sparse_num=sparse_num,
            point_cloud_height=point_cloud_height,
        )
        default_shuffle = False
    else:
        raise ValueError(f"Unknown dataset type: {type!r}. Expected 'SpectrumNet' or 'SpectrumNet_test'.")

    loader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
    }
    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = prefetch_factor
        loader_kwargs['persistent_workers'] = True

    if dist_train:
        sampler = DistributedSampler(dataset, shuffle=default_shuffle if shuffle is None else shuffle)
        dataloader = DataLoader(dataset, sampler=sampler, **loader_kwargs)
        return dataloader, sampler

    dataloader = DataLoader(
        dataset,
        shuffle=default_shuffle if shuffle is None else shuffle,
        **loader_kwargs,
    )
    return dataloader


def getdata(n, sparse_num, point_cloud_height='mix', dataset_path=None):
    dataset_path = _resolve_dataset_path(dataset_path)
    radio_maps = _read_index_lines(dataset_path)

    radiomap, building, terrain, frequencies, env = get_info(dataset_path, radio_maps[n])
    radiomap = radiomap.astype(np.float32) * 2.0 / 255.0 - 1.0
    terrain = (terrain.astype(np.float32) + 2.0) / 190.0

    if point_cloud_height != "mix":
        sampled_map = simple_sample(radiomap, building, sparse_num)
    else:
        sampled_map = mixed_sample(radiomap, building, sparse_num)

    return (
        torch.as_tensor(sampled_map, dtype=torch.float32).view(1, 3, 128, 128),
        torch.as_tensor(building, dtype=torch.float32).view(1, 3, 128, 128),
        torch.as_tensor(terrain, dtype=torch.float32).view(1, 1, 128, 128),
        torch.tensor(frequencies, dtype=torch.float32),
        torch.tensor(env, dtype=torch.float32),
        torch.as_tensor(radiomap, dtype=torch.float32).view(1, 3, 128, 128),
    )
