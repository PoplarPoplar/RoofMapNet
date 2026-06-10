#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roofmapnet.roofline_only.candidate_loader import load_roofline_candidates_from_npz


def parse_args():
    parser = argparse.ArgumentParser(description="Compare raw and postprocessed RoofMapNet candidate counts.")
    parser.add_argument("--npz-dir", type=Path, required=True)
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--max-lines", type=int, default=500)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    for instance_id in args.instance_ids:
        npz_path = args.npz_dir / f"{instance_id}.npz"
        raw, raw_info = load_roofline_candidates_from_npz(npz_path, prefer_raw=True, min_score=args.min_score, max_lines=args.max_lines)
        post, post_info = load_roofline_candidates_from_npz(npz_path, prefer_raw=False, min_score=args.min_score, max_lines=args.max_lines)
        rows.append(
            {
                "instance_id": instance_id,
                "npz_path": str(npz_path),
                "raw_field": raw_info["used_line_field"],
                "raw_count": len(raw),
                "post_field": post_info["used_line_field"],
                "post_count": len(post),
                "min_score": args.min_score,
                "max_lines": args.max_lines,
            }
        )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
