import argparse
import json
from pathlib import Path

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

from openpi.training import config as training_config
from openpi.training import data_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a deterministic train/val episode split to JSON.")
    parser.add_argument("--config-name", default="xtrainer_4camera", help="Train config name to read split settings from.")
    parser.add_argument(
        "--output",
        default="examples/Xtrainer/xtrainer_4camera_split.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = training_config.get_config(args.config_name)
    if config.val_data is None:
        raise ValueError(f"Config {args.config_name} does not define val_data.")

    train_data_config = config.data.create(config.assets_dirs, config.model)
    val_data_config = config.val_data.create(config.assets_dirs, config.model)

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(train_data_config.repo_id)
    train_episodes = data_loader.resolve_episode_subset(train_data_config, dataset_meta)
    val_episodes = data_loader.resolve_episode_subset(val_data_config, dataset_meta)

    if train_episodes is None or val_episodes is None:
        raise ValueError("The selected config does not resolve to explicit train/val episode lists.")

    payload = {
        "config_name": args.config_name,
        "repo_id": train_data_config.repo_id,
        "validation_ratio": train_data_config.validation_ratio,
        "split_seed": train_data_config.split_seed,
        "train_count": len(train_episodes),
        "val_count": len(val_episodes),
        "train_episodes": train_episodes,
        "val_episodes": val_episodes,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote split json: {output_path}")
    print(f"train episodes: {len(train_episodes)}")
    print(f"val episodes: {len(val_episodes)}")
    print(f"train first 10: {train_episodes[:10]}")
    print(f"val first 10: {val_episodes[:10]}")


if __name__ == "__main__":
    main()