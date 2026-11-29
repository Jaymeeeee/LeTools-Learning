"""Derive a Task 2 LeRobot v3 dataset with one binary SG100 grip per hand."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


WIDTHS = {"observation.state": 36, "action": 39}
THUMBS = [7, 25]  # thumb_j1 inside the original left and right hand blocks
GRIPS = [7, 15]  # left_grip and right_grip in the projected vectors


def keep_indices(width):
    return [*range(8), *range(18, 26), *range(36, width)]


def update_features(info):
    if not info["codebase_version"].startswith("v3."):
        raise ValueError("Expected a LeRobot v3 dataset")
    for key, width in WIDTHS.items():
        feature = info["features"][key]
        name_key = "state_names" if key == "observation.state" else "action_names"
        names = feature["names"]
        old = names[name_key] if isinstance(names, dict) else names
        if feature["shape"] != [width] or len(old) != width:
            raise ValueError(f"Expected {key} to have {width} named dimensions")
        for start, side in zip(THUMBS, ("left", "right"), strict=True):
            expected = [f"{side}_sg100_{i}" for i in range(1, 12)]
            if old[start:start + 11] != expected:
                raise ValueError(f"Unexpected {side} SG100 joint names or ordering in {key}")
        new = [old[i] for i in keep_indices(width)]
        new[GRIPS[0]], new[GRIPS[1]] = "left_grip", "right_grip"
        if isinstance(names, dict):
            names[name_key] = new
        else:
            feature["names"] = new
        feature["shape"] = [len(new)]


def require_materialized(path):
    if path.stat().st_size < 1024:
        with path.open("rb") as f:
            if f.readline().startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"{path} is a Git LFS pointer. Fetch the dataset files with git lfs pull.")


def replace_vectors(table, key, values):
    """Preserve variable/fixed Arrow list storage and any declared HF feature length."""
    idx = table.schema.get_field_index(key)
    field = table.schema.field(idx)
    if pa.types.is_fixed_size_list(field.type):
        array = pa.FixedSizeListArray.from_arrays(
            pa.array(values.ravel(), type=field.type.value_type), values.shape[1]
        )
    else:
        array = pa.array(list(values), type=field.type)
    table = table.set_column(idx, field.with_type(array.type), array)
    metadata = table.schema.metadata or {}
    if b"huggingface" in metadata:
        hf = json.loads(metadata[b"huggingface"])
        feature = hf["info"]["features"].get(key, {})
        if feature.get("length", -1) >= 0:
            feature["length"] = values.shape[1]
            table = table.replace_schema_metadata({**metadata, b"huggingface": json.dumps(hf).encode()})
    return table


def convert_data(table, counts, threshold):
    episodes = table["episode_index"].to_numpy()
    # Runs keep accumulation linear even when episodes span row groups or shards.
    starts = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1]
    lengths = np.diff(np.r_[starts, len(episodes)])
    for key, width in WIDTHS.items():
        original = np.stack(table[key].combine_chunks().to_numpy(zero_copy_only=False))
        if original.shape != (len(episodes), width):
            raise ValueError(f"Unexpected {key} data shape: {original.shape}")
        thumbs = original[:, THUMBS]
        if not np.isfinite(thumbs).all():
            raise ValueError(f"Non-finite SG100 angle in {key}")
        bits = thumbs > threshold
        projected = original[:, keep_indices(width)]
        projected[:, GRIPS] = bits
        table = replace_vectors(table, key, projected)
        closed = np.add.reduceat(bits, starts, axis=0, dtype=np.int64)
        for start, n, (left, right) in zip(starts, lengths, closed, strict=True):
            counts[key][int(episodes[start])] += (n, left, right)
    return table


def project_stat(key, stat, values, counts):
    """Other axes keep their original statistics. The binary axes use actual frame counts."""
    n, left, right = counts
    ones = np.array([left, right])
    p = ones / n
    if stat == "min":
        grip_values = ones == n
    elif stat == "max":
        grip_values = ones > 0
    elif stat == "mean":
        grip_values = p
    elif stat == "std":
        grip_values = np.sqrt(p * (1 - p))
    elif stat.startswith("q") and stat[1:].isdigit():
        # Linear empirical quantile for an ordered vector of n-ones zeros then ones.
        rank = (int(stat[1:]) / 100) * (n - 1)
        grip_values = np.clip(rank - (n - ones - 1), 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported {key} statistic {stat}")
    values = np.asarray(values)
    if values.shape != (WIDTHS[key],):
        raise ValueError(f"Invalid {key}/{stat} shape {values.shape}")
    projected = values[keep_indices(WIDTHS[key])].astype(np.float64)
    projected[GRIPS] = grip_values
    return projected


def convert_episodes(table, counts, seen, video_shards):
    episodes = table["episode_index"].to_pylist()
    lengths = table["length"].to_pylist()
    for ep, length in zip(episodes, lengths, strict=True):
        if ep in seen or ep not in counts["action"] or counts["action"][ep][0] != length:
            raise ValueError(f"Episode {ep} has inconsistent metadata or frame count")
        seen.add(ep)
    for camera, shards in video_shards.items():
        chunks = table[f"videos/{camera}/chunk_index"].to_pylist()
        files = table[f"videos/{camera}/file_index"].to_pylist()
        shards.update(zip(chunks, files, strict=True))
    for name in table.column_names:
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == "stats" and parts[1] in WIDTHS and parts[2] != "count":
            _, key, stat = parts
            rows = table[name].to_pylist()
            values = [project_stat(key, stat, row, counts[key][ep]) for ep, row in zip(episodes, rows, strict=True)]
            table = replace_vectors(table, name, np.stack(values))
    return table


def rewrite_parquets(source_dir, target_dir, transform, *args):
    files = sorted(source_dir.rglob("*.parquet"))
    if not files:
        raise ValueError(f"No parquet files in {source_dir}")
    for src in files:
        require_materialized(src)
        dst = target_dir / src.relative_to(source_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with pq.ParquetFile(src) as reader:
            writer = None
            try:
                for batch in reader.iter_batches(batch_size=8192):
                    if not len(batch):
                        continue
                    out = transform(pa.Table.from_batches([batch]), *args)
                    if writer is None:
                        writer = pq.ParquetWriter(dst, out.schema, compression="snappy")
                    writer.write_table(out)
            finally:
                if writer is not None:
                    writer.close()
        if not dst.exists():
            raise ValueError(f"Empty parquet file: {src}")


def convert(source, destination, hand_units="legacy"):
    source = Path(source).resolve(strict=True)
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new destination outside the source dataset")
    # Task 2 box pose thumb_j1 travels 1.0 -> 2.1 rad. Older SG100 datasets store q / 1.57.
    threshold = 1.55 / {"legacy": 1.57, "radians": 1.0}[hand_units]
    meta = source / "meta"
    info = json.loads((meta / "info.json").read_text())
    stats = json.loads((meta / "stats.json").read_text())
    update_features(info)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        out = Path(tmp) / "dataset"
        counts = {key: defaultdict(lambda: np.zeros(3, dtype=np.int64)) for key in WIDTHS}
        rewrite_parquets(source / "data", out / "data", convert_data, counts, threshold)
        seen = set()
        video_shards = {k: set() for k, f in info["features"].items() if f["dtype"] == "video"}
        rewrite_parquets(meta / "episodes", out / "meta/episodes", convert_episodes, counts, seen, video_shards)
        if seen != counts["action"].keys() or len(seen) != info["total_episodes"]:
            raise ValueError("Episode metadata and frame data do not cover the same episodes")
        for key in WIDTHS:
            totals = np.sum(list(counts[key].values()), axis=0)
            if totals[0] != info["total_frames"]:
                raise ValueError(f"Expected {info['total_frames']} frames, found {totals[0]}")
            for stat, values in stats[key].items():
                if stat == "count":
                    stats[key][stat] = [int(totals[0])]
                else:
                    stats[key][stat] = project_stat(key, stat, values, totals).tolist()
        # Camera streams and their episode offsets are unchanged. Linking the video
        # directory avoids copying the largest component and keeps the source read-only.
        for camera, shards in video_shards.items():
            for chunk, file in shards:
                path = source / info["video_path"].format(video_key=camera, chunk_index=chunk, file_index=file)
                if not path.is_file():
                    raise FileNotFoundError(f"Episode metadata references a missing video: {path}")
                require_materialized(path)
        if (source / "videos").is_dir():
            (out / "videos").symlink_to(os.path.relpath(source / "videos", destination), target_is_directory=True)
        for path in meta.iterdir():
            if path.name in {"episodes", "info.json", "stats.json"}:
                continue
            dest = out / "meta" / path.name
            if path.is_dir():
                shutil.copytree(path, dest)
            else:
                require_materialized(path)
                shutil.copy2(path, dest)
        for filename, payload in (("info.json", info), ("stats.json", stats)):
            (out / "meta" / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        out.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Source LeRobot v3 dataset with 11 joints per hand")
    parser.add_argument("destination", type=Path, help="New dataset directory (videos link to the source)")
    parser.add_argument("--hand-units", choices=("legacy", "radians"), default="legacy",
                        help="SG100 units of source actions and observations: legacy = radians / 1.57")
    args = parser.parse_args()
    convert(args.source, args.destination, args.hand_units)
    print(f"Converted Task 2 dataset (state=16, action=19): {args.destination}")


if __name__ == "__main__":
    main()
