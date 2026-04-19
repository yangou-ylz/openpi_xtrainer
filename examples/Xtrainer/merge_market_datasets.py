"""Merge multiple LeRobot v2.1 datasets into one multi-task dataset.

This script merges 3 single-task datasets (leshi, kebike, coke) into a unified
multi-task dataset with renumbered episode indices, task indices, and global indices.

Usage:
    python scripts/merge_market_datasets.py

Output: /data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/
"""

import json
import os
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pyarrow as pa

# ─── Configuration ───────────────────────────────────────────────────────────

OUTPUT_DIR = Path("/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm")

# Each entry: (dataset_path, new_task_index, corrected_prompt)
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
    # ─── 1. Prepare output directory ─────────────────────────────────────────
    if OUTPUT_DIR.exists():
        print(f"[WARN] Output directory already exists: {OUTPUT_DIR}")
        print("       Remove it first if you want to re-run.")
        return

    out_data = OUTPUT_DIR / "data" / "chunk-000"
    out_meta = OUTPUT_DIR / "meta"
    out_data.mkdir(parents=True)
    out_meta.mkdir(parents=True)

    # ─── 2. Collect metadata from all source datasets ────────────────────────
    total_episodes = 0
    total_frames = 0
    global_index = 0  # running global frame index
    episode_offset = 0

    merged_tasks = []       # tasks.jsonl entries
    merged_episodes = []    # episodes.jsonl entries
    merged_stats = []       # episodes_stats.jsonl entries

    # Load reference info.json (use first dataset as template)
    ref_info = load_info(DATASETS[0][0])

    for ds_path, new_task_idx, prompt in DATASETS:
        info = load_info(ds_path)
        n_episodes = info["total_episodes"]
        n_frames = info["total_frames"]

        print(f"\n{'='*60}")
        print(f"Processing: {ds_path.name}")
        print(f"  Episodes: {n_episodes}, Frames: {n_frames}")
        print(f"  New task_index: {new_task_idx}, Prompt: {prompt[:60]}...")

        # Add task entry
        merged_tasks.append({
            "task_index": new_task_idx,
            "task": prompt,
        })

        # Load source episodes and stats
        src_episodes = load_jsonl(ds_path / "meta" / "episodes.jsonl")
        src_stats = load_jsonl(ds_path / "meta" / "episodes_stats.jsonl")

        # Build a lookup: old_episode_index -> stats
        stats_by_ep = {s["episode_index"]: s for s in src_stats}

        for i in range(n_episodes):
            old_ep_idx = i
            new_ep_idx = episode_offset + i

            # ── Read parquet, update indices ──────────────────────────────
            src_file = ds_path / "data" / "chunk-000" / f"episode_{old_ep_idx:06d}.parquet"
            if not src_file.exists():
                raise FileNotFoundError(f"Missing: {src_file}")

            table = pq.read_table(str(src_file))
            n_rows = table.num_rows

            # Replace episode_index column
            new_episode_col = pa.array([new_ep_idx] * n_rows, type=pa.int64())
            col_idx_ep = table.schema.get_field_index("episode_index")
            table = table.set_column(col_idx_ep, "episode_index", new_episode_col)

            # Replace task_index column
            new_task_col = pa.array([new_task_idx] * n_rows, type=pa.int64())
            col_idx_task = table.schema.get_field_index("task_index")
            table = table.set_column(col_idx_task, "task_index", new_task_col)

            # Replace global index column
            new_index_col = pa.array(
                list(range(global_index, global_index + n_rows)), type=pa.int64()
            )
            col_idx_index = table.schema.get_field_index("index")
            table = table.set_column(col_idx_index, "index", new_index_col)

            # Write to output
            # Determine chunk: chunk-000 for first 1000 episodes, chunk-001 for next, etc.
            chunk_idx = new_ep_idx // 1000
            chunk_dir = OUTPUT_DIR / "data" / f"chunk-{chunk_idx:03d}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            dst_file = chunk_dir / f"episode_{new_ep_idx:06d}.parquet"
            pq.write_table(table, str(dst_file))

            # ── Build episodes.jsonl entry ────────────────────────────────
            merged_episodes.append({
                "episode_index": new_ep_idx,
                "tasks": [prompt],
                "length": n_rows,
            })

            # ── Build episodes_stats.jsonl entry ──────────────────────────
            if old_ep_idx in stats_by_ep:
                old_stats = stats_by_ep[old_ep_idx]
                new_stats = dict(old_stats)
                new_stats["episode_index"] = new_ep_idx
                # Update episode_index stats
                if "stats" in new_stats and "episode_index" in new_stats["stats"]:
                    ep_stats = new_stats["stats"]["episode_index"]
                    ep_stats["min"] = [new_ep_idx]
                    ep_stats["max"] = [new_ep_idx]
                    ep_stats["mean"] = [float(new_ep_idx)]
                    ep_stats["std"] = [0.0]
                # Update task_index stats
                if "stats" in new_stats and "task_index" in new_stats["stats"]:
                    ti_stats = new_stats["stats"]["task_index"]
                    ti_stats["min"] = [new_task_idx]
                    ti_stats["max"] = [new_task_idx]
                    ti_stats["mean"] = [float(new_task_idx)]
                    ti_stats["std"] = [0.0]
                # Update index stats
                if "stats" in new_stats and "index" in new_stats["stats"]:
                    idx_stats = new_stats["stats"]["index"]
                    idx_stats["min"] = [global_index]
                    idx_stats["max"] = [global_index + n_rows - 1]
                    idx_stats["mean"] = [float(global_index + (n_rows - 1) / 2)]
                    import math
                    # std of range [0, n-1] = sqrt((n^2-1)/12)
                    idx_stats["std"] = [math.sqrt((n_rows**2 - 1) / 12) if n_rows > 1 else 0.0]
                merged_stats.append(new_stats)

            global_index += n_rows

            if (i + 1) % 50 == 0 or i == n_episodes - 1:
                print(f"  Processed {i + 1}/{n_episodes} episodes")

        total_episodes += n_episodes
        total_frames += n_frames
        episode_offset += n_episodes

    # ─── 3. Write meta files ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Writing meta files...")

    # tasks.jsonl
    write_jsonl(out_meta / "tasks.jsonl", merged_tasks)
    print(f"  tasks.jsonl: {len(merged_tasks)} tasks")

    # episodes.jsonl
    write_jsonl(out_meta / "episodes.jsonl", merged_episodes)
    print(f"  episodes.jsonl: {len(merged_episodes)} episodes")

    # episodes_stats.jsonl
    write_jsonl(out_meta / "episodes_stats.jsonl", merged_stats)
    print(f"  episodes_stats.jsonl: {len(merged_stats)} entries")

    # info.json
    total_chunks = (total_episodes - 1) // 1000 + 1
    merged_info = dict(ref_info)
    merged_info["total_episodes"] = total_episodes
    merged_info["total_frames"] = total_frames
    merged_info["total_tasks"] = len(merged_tasks)
    merged_info["total_chunks"] = total_chunks
    merged_info["splits"] = {"train": f"0:{total_episodes}"}

    with open(out_meta / "info.json", "w") as f:
        json.dump(merged_info, f, indent=2, ensure_ascii=False)
    print(f"  info.json: {total_episodes} episodes, {total_frames} frames, {len(merged_tasks)} tasks")

    print(f"\n{'='*60}")
    print(f"Done! Merged dataset saved to: {OUTPUT_DIR}")
    print(f"  Total episodes: {total_episodes}")
    print(f"  Total frames:   {total_frames}")
    print(f"  Total tasks:    {len(merged_tasks)}")


if __name__ == "__main__":
    main()
