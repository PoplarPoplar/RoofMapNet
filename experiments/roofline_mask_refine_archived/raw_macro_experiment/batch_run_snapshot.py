#!/usr/bin/env python3
import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.roofline_mask_refine.config import DEFAULT_INSTANCES_ROOT, DEFAULT_OUTPUT_ROOT
from experiments.roofline_mask_refine.io_utils import write_json
from experiments.roofline_mask_refine.run_refine_roofprint import process_instance


def parse_args():
    parser = argparse.ArgumentParser(description="Batch run roofline mask-first roofprint refinement.")
    parser.add_argument("--instances-root", type=Path, default=DEFAULT_INSTANCES_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--instance-ids", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--roofline-npz", type=Path)
    parser.add_argument("--npz-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--min-roofline-score", type=float, default=None)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--base-footprint-mode", choices=["regularized", "raw_macro"], default="regularized")
    parser.add_argument("--direction-regularize", choices=["none", "dominant_orthogonal"], default="none")
    return parser.parse_args()


def _instance_ids(args):
    if args.instance_ids:
        ids = args.instance_ids
    else:
        ids = [p.name for p in sorted(args.instances_root.iterdir()) if p.is_dir()]
    if args.limit is not None:
        ids = ids[: int(args.limit)]
    return ids


def main():
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for instance_id in _instance_ids(args):
        instance_dir = args.instances_root / instance_id
        out_dir = args.output_root / instance_id
        if args.skip_existing and (out_dir / "summary.json").exists():
            rows.append({"instance_id": instance_id, "skipped": True, "reason": "summary_exists", "output_dir": str(out_dir)})
            continue
        if args.overwrite and out_dir.exists():
            shutil.rmtree(out_dir)
        run_args = argparse.Namespace(
            instance_id=instance_id,
            instance_dir=instance_dir,
            output_dir=out_dir,
            roofline_npz=args.roofline_npz,
            npz_dir=args.npz_dir,
            overwrite=False,
            min_roofline_score=args.min_roofline_score,
            max_lines=args.max_lines,
            base_footprint_mode=args.base_footprint_mode,
            direction_regularize=args.direction_regularize,
        )
        print(f"Processing {instance_id}...")
        try:
            rows.append(process_instance(run_args))
        except Exception as exc:
            out_dir.mkdir(parents=True, exist_ok=True)
            row = {"instance_id": instance_id, "polygon_valid": False, "error": str(exc), "output_dir": str(out_dir)}
            rows.append(row)
            write_json(out_dir / "summary.json", row)
            print(f"Failed {instance_id}: {exc}")
    write_json(args.output_root / "batch_summary.json", rows)
    print(f"Wrote {args.output_root / 'batch_summary.json'}")


if __name__ == "__main__":
    main()
