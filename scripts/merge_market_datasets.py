"""Merge multiple LeRobot v2.1 datasets into one multi-task dataset.

Merges 3 single-task datasets (leshi, kebike, coke) into a unified
multi-task dataset with renumbered episode/task/global indices.

Usage:
    cd ~/openpi && source .venv/bin/activate
    python scripts/merge_market_datasets.py
"""

import json
import math
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# ─── Configuration ───────────────────────────────────────────────────────────

OUTPUT_DIR = Path("/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm")

# (dataset_path, new_task_index, corrected_prompt)
DATASETS = [
    (
        Path("/data2/chaijin/lerobot_v2.1_data/grab_leshi_rightarm"),
        0,
        "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand",
    ),
    (
        Path("/data2/chaijin/lerobot_v2.1_data/grab_kebike_rightarm"),
        1,
        "from snack cabinet grab red kebike chip and put it into the yellow desk with right hand",
    ),
    (
        Path("/data2/chaijin/lerobot_v2.1_data/grab_coke_100-200_rightarm"),
        2,
        "from snack cabinet grab black pepsi coke and put it into the yellow desk with right hand",
    ),
]


def load_info(ds_path: Path) -> dict:
    with open(ds_path / "meta" / "info.json") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def write_jsonl(path: Path, items: list[dict]):
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    if OUTPUT_DIR.exists():
        print(f"[WARN] Output directory already exists: {OUTPUT_DIR}")
        print("       Remove it first if you want to re-run.")
        return

    out_meta = OUTPUT_DIR / "meta"
    out_meta.mkdir(parents=True)

    total_episodes = 0
    total_frames = 0
    global_index = 0
    episode_offset = 0

    merged_tasks = []
    merged_episodes = []
    merged_stats = []

    ref_info = load_info(DATASETS[0][0])

    for ds_path, new_task_idx, prompt in DATASETS:
        info = load_info(ds_path)
        n_episodes = info["total_episodes"]
        n_frames = info["total_frames"]

        print(f"\n{'='*60}")
        print(f"Processing: {ds_path.name}")
        print(f"  Episodes: {n_episodes}, Frames: {n_frames}")
        print(f"  task_index={new_task_idx}, prompt={prompt[:60]}...")

        merged_tasks.append({"task_index": new_task_idx, "task": prompt})

        src_stats = load_jsonl(ds_path / "meta" / "episodes_stats.jsonl")
        stats_by_ep = {s["episode_index"]: s for s in src_stats}

        for i in range(n_episodes):
            old_ep_idx = i
            new_ep_idx = episode_offset + i

            src_file = ds_path / "data" / "chunk-000" / f"episode_{old_ep_idx:06d}.parquet"
            if not src_file.exists():
                raise FileNotFoundError(f"Missing: {src_file}")

            table = pq.read_table(str(src_file))
            n_rows = table.num_rows

            # Update episode_index
            col_ep = table.schema.get_field_index("episode_index")
            table = table.set_column(col_ep, "episode_index", pa.array([new_ep_idx] * n_rows, type=pa.int64()))

            # Update task_index
            col_task = table.schema.get_field_index("task_index")
            table = table.set_column(col_task, "task_index", pa.array([new_task_idx] * n_rows, type=pa.int64()))

            # Update global index
            col_idx = table.schema.get_field_index("index")
            table = table.set_column(col_idx, "index", pa.array(list(range(global_index, global_index + n_rows)), type=pa.int64()))

            # Write parquet
            chunk_idx = new_ep_idx // 1000
            chunk_dir = OUTPUT_DIR / "data" / f"chunk-{chunk_idx:03d}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, str(chunk_dir / f"episode_{new_ep_idx:06d}.parquet"))

            # episodes.jsonl
            merged_episodes.append({"episode_index": new_ep_idx, "tasks": [prompt], "length": n_rows})

            # episodes_stats.jsonl
            if old_ep_idx in stats_by_ep:
                new_stats = json.loads(json.dumps(stats_by_ep[old_ep_idx]))
                new_stats["episode_index"] = new_ep_idx
                s = new_stats.get("stats", {})
                if "episode_index" in s:
                    s["episode_index"] = {"min": [new_ep_idx], "max": [new_ep_idx], "mean": [float(new_ep_idx)], "std": [0.0], "count": s["episode_index"].get("count", [n_rows])}
                if "task_index" in s:
                    s["task_index"] = {"min": [new_task_idx], "max": [new_task_idx], "mean": [float(new_task_idx)], "std": [0.0], "count": s["task_index"].get("count", [n_rows])}
                if "index" in s:
                    s["index"] = {"min": [global_index], "max": [global_index + n_rows - 1], "mean": [float(global_index + (n_rows - 1) / 2)], "std": [math.sqrt((n_rows**2 - 1) / 12) if n_rows > 1 else 0.0], "count": s["index"].get("count", [n_rows])}
                merged_stats.append(new_stats)

            global_index += n_rows
            if (i + 1) % 50 == 0 or i == n_episodes - 1:
                print(f"  {i + 1}/{n_episodes} episodes done")

        total_episodes += n_episodes
        total_frames += n_frames
        episode_offset += n_episodes

    # Write meta
    print(f"\n{'='*60}")
    print("Writing meta files...")
    write_jsonl(out_meta / "tasks.jsonl", merged_tasks)
    write_jsonl(out_meta / "episodes.jsonl", merged_episodes)
    write_jsonl(out_meta / "episodes_stats.jsonl", merged_stats)

    total_chunks = (total_episodes - 1) // 1000 + 1
    merged_info = dict(ref_info)
    merged_info["total_episodes"] = total_episodes
    merged_info["total_frames"] = total_frames
    merged_info["total_tasks"] = len(merged_tasks)
    merged_info["total_chunks"] = total_chunks
    merged_info["splits"] = {"train": f"0:{total_episodes}"}
    with open(out_meta / "info.json", "w") as f:
        json.dump(merged_info, f, indent=2, ensure_ascii=False)

    print(f"\nDone! {OUTPUT_DIR}")
    print(f"  Episodes: {total_episodes}, Frames: {total_frames}, Tasks: {len(merged_tasks)}")


if __name__ == "__main__":
    main()
