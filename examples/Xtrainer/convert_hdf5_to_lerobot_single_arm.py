import argparse
from pathlib import Path
import re

import cv2
import h5py
import numpy as np
import torch

try:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset


RAW_TO_LEROBOT_CAM = {
    "top": "observation.images.cam_high",
    "bottom": "observation.images.cam_bottom",
    "right_wrist": "observation.images.cam_right_wrist",
}

# Keep camera row order consistent with the original converter.
COMPRESS_ORDER = ["bottom", "left_wrist", "right_wrist", "top"]

# Right arm + right gripper in the original 14-dim layout: [7:14].
RIGHT_ARM_SLICE = slice(7, 14)

DEFAULT_INPUT_DIR = "/data2/chaijin/Xtrainer_data/grab_leshi"
DEFAULT_OUTPUT_ROOT = "/data2/chaijin/lerobot_v2.1_data"
# Keep the same default behavior as the original script; override via --repo_id when needed.
DEFAULT_REPO_ID = "grab_leshi_rightarm"
DEFAULT_TASK_NAME = "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand"


def decode_compressed_row(padded_row: np.ndarray, valid_len: int | None = None) -> np.ndarray:
    padded = np.asarray(padded_row, dtype=np.uint8)
    candidates = []

    if valid_len is not None and int(valid_len) > 0:
        candidates.append(padded[: int(valid_len)])

    nz = np.flatnonzero(padded)
    if len(nz) > 0:
        candidates.append(padded[: nz[-1] + 1])

    candidates.append(padded)

    for buf in candidates:
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img_bgr is not None:
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    raise RuntimeError(
        f"cv2.imdecode failed, valid_len={valid_len}, prefix={padded[:8].tolist()}"
    )


def get_features(sample_hdf5: Path):
    with h5py.File(sample_hdf5, "r") as f:
        compress_len = f["compress_len"]
        top_row = COMPRESS_ORDER.index("top")
        top_img = decode_compressed_row(
            f["observations/images/top"][0],
            compress_len[top_row, 0],
        )

        chw = top_img.transpose(2, 0, 1)

        action_sample = np.asarray(f["action"][0], dtype=np.float32)[RIGHT_ARM_SLICE]
        state_sample = np.asarray(f["observations/qpos"][0], dtype=np.float32)[RIGHT_ARM_SLICE]
        vel_sample = np.asarray(f["observations/qvel"][0], dtype=np.float32)[RIGHT_ARM_SLICE]

        return {
            "action": {
                "dtype": "float32",
                "shape": tuple(action_sample.shape),
                "names": None,
            },
            "observation.state": {
                "dtype": "float32",
                "shape": tuple(state_sample.shape),
                "names": None,
            },
            "observation.velocity": {
                "dtype": "float32",
                "shape": tuple(vel_sample.shape),
                "names": None,
            },
            "observation.images.cam_high": {
                "dtype": "image",
                "shape": chw.shape,
                "names": None,
            },
            "observation.images.cam_bottom": {
                "dtype": "image",
                "shape": chw.shape,
                "names": None,
            },
            "observation.images.cam_right_wrist": {
                "dtype": "image",
                "shape": chw.shape,
                "names": None,
            },
        }


def build_frame(f, frame_idx: int, task: str):
    frame = {}
    frame["action"] = torch.from_numpy(
        np.asarray(f["action"][frame_idx], dtype=np.float32)[RIGHT_ARM_SLICE]
    )
    frame["observation.state"] = torch.from_numpy(
        np.asarray(f["observations/qpos"][frame_idx], dtype=np.float32)[RIGHT_ARM_SLICE]
    )
    frame["observation.velocity"] = torch.from_numpy(
        np.asarray(f["observations/qvel"][frame_idx], dtype=np.float32)[RIGHT_ARM_SLICE]
    )

    compress_len = f["compress_len"]
    for raw_name, target_name in RAW_TO_LEROBOT_CAM.items():
        cam_row = COMPRESS_ORDER.index(raw_name)
        img = decode_compressed_row(
            f[f"observations/images/{raw_name}"][frame_idx],
            compress_len[cam_row, frame_idx],
        )
        frame[target_name] = torch.from_numpy(img.transpose(2, 0, 1))

    frame["task"] = task
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default=DEFAULT_INPUT_DIR)
    ap.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    ap.add_argument("--repo_id", default=DEFAULT_REPO_ID)
    ap.add_argument("--task", default=DEFAULT_TASK_NAME)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_root = Path(args.output_root)
    dataset_root = output_root / args.repo_id

    if dataset_root.exists():
        raise RuntimeError(f"Target dataset dir already exists: {dataset_root}")

    def episode_index(path: Path) -> int:
        match = re.search(r"episode_init_(\d+)\.hdf5$", path.name)
        if not match:
            raise RuntimeError(f"Unexpected episode filename: {path.name}")
        return int(match.group(1))

    episodes = sorted(input_dir.glob("episode_init_*.hdf5"), key=episode_index)
    if not episodes:
        raise RuntimeError("No .hdf5 files found")

    features = get_features(episodes[0])

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=str(dataset_root),
        fps=args.fps,
        robot_type="aloha-stationary",
        features=features,
        use_videos=True,
        image_writer_threads=4,
    )

    for ep_path in episodes:
        print(f"Converting {ep_path.name}")
        with h5py.File(ep_path, "r") as f:
            n_frames = f["action"].shape[0]
            for i in range(n_frames):
                dataset.add_frame(build_frame(f, i, args.task))
            dataset.save_episode()

    if hasattr(dataset, "consolidate"):
        dataset.consolidate()
    print("Done")


if __name__ == "__main__":
    main()
