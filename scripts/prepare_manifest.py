#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def find_frame(frame_dir: Path, youtube_id: str, start_time) -> Path | None:
    prefix = f"{youtube_id}_{start_time}"
    matches = sorted(frame_dir.glob(f"{prefix}.*"))
    return matches[0] if matches else None


def main():
    parser = argparse.ArgumentParser(description="Match AudioCaps metadata rows to extracted video frames.")
    parser.add_argument("--csv", default="data/raw/train.csv")
    parser.add_argument("--frames", default="data/raw/frames")
    parser.add_argument("--output", default="data/processed/manifest.csv")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    frame_dir = Path(args.frames)
    df = pd.read_csv(args.csv)
    rows = []
    for row in df.itertuples(index=False):
        frame = find_frame(frame_dir, str(row.youtube_id), row.start_time)
        if frame is None:
            continue
        rows.append(
            {
                "id": f"{row.youtube_id}_{row.start_time}",
                "youtube_id": row.youtube_id,
                "start_time": row.start_time,
                "caption": row.caption,
                "frame_path": str(frame),
            }
        )
        if args.limit and len(rows) >= args.limit:
            break

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Matched {len(rows)} rows -> {output}")


if __name__ == "__main__":
    main()
