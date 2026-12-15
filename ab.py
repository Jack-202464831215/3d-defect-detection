"""Standalone A/B CLI; this is not the unified A–E application."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from features.cache import cached_features
from features.descriptors import FeatureConfig
from features.pilot import run_pilot
from preprocessing.mvtec import SPLITS, discover_scans, load_sample


def write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("inspect", "pilot", "extract"):
        child = commands.add_parser(command)
        child.add_argument("--root", type=Path, required=True)
        child.add_argument("--category", default="cable_gland")
        child.add_argument("--unit", choices=("m", "mm"), required=True)
        child.add_argument("--out", type=Path, required=True)
        child.add_argument("--keep-background", action="store_true",
                           help="Use legacy v1 raw cloud without tabletop plane removal")
        if command == "inspect":
            child.add_argument("--metadata-only", action="store_true",
                               help="List pairs but skip decoding and per-frame checks")
        elif command == "pilot":
            child.add_argument("--limit", type=int, default=3)
        else:
            child.add_argument("--sample-id")
            child.add_argument("--split", choices=SPLITS, default="train")
            child.add_argument("--group", default="good")
            child.add_argument("--method", choices=("xyz", "fpfh"), required=True)
            child.add_argument("--normal-radius-m", type=float)
            child.add_argument("--fpfh-radius-m", type=float)
            child.add_argument("--cache-dir", type=Path, default=Path("outputs/ab/cache"))
    args = parser.parse_args()
    try:
        scans, issues = discover_scans(args.root, args.category)
        if args.command == "inspect":
            records = []
            for scan in scans:
                record = dict(sample_id=scan.sample_id, split=scan.split, group=scan.group,
                              xyz=scan.xyz_path.relative_to(args.root).as_posix(),
                              rgb=scan.rgb_path.relative_to(args.root).as_posix())
                if not args.metadata_only:
                    try:
                        s = load_sample(scan, args.unit, foreground=not args.keep_background)
                        record.update(image_shape=s.image_shape, valid_points=len(s.points),
                                      preprocess_id=s.preprocess_id,
                                      xyz_min_m=s.points.min(axis=0).tolist(),
                                      xyz_max_m=s.points.max(axis=0).tolist())
                    except (ValueError, OSError, RuntimeError) as exc:
                        issues.append(f"{scan.xyz_path}: {exc}")
                records.append(record)
            counts = Counter(s.split for s in scans)
            write_json(args.out, dict(category=args.category, input_unit=args.unit,
                                       counts=dict(counts), issues=issues, samples=records))
            print(f"{dict(counts)} | {len(issues)} issue(s) | {args.out}")
            return int(bool(issues or not scans))

        if issues:
            raise ValueError(f"{len(issues)} pairing/split issue(s); run inspect: {issues[0]}")
        if args.command == "pilot":
            report = run_pilot(scans, args.unit, args.limit, foreground=not args.keep_background)
            write_json(args.out, report)
            for row in report["trials"]:
                print(f"radius={row['config']['fpfh_radius_m']:.6g} m | "
                      f"coverage={row['mean_coverage']:.1%} | {row['median_seconds']:.3f} s")
            return 0

        if args.out.suffix.lower() != ".npz":
            raise ValueError("extract output must end with .npz")
        if args.sample_id:
            matches = [s for s in scans if s.sample_id == args.sample_id]
        else:
            matches = [s for s in scans if (s.split, s.group) == (args.split, args.group)]
        if not matches:
            raise ValueError("No matching sample; run inspect to list IDs and groups")
        sample = load_sample(matches[0], args.unit, foreground=not args.keep_background)
        config = FeatureConfig(args.method, args.normal_radius_m, args.fpfh_radius_m)
        start = perf_counter()
        result, hit = cached_features(sample, config, args.cache_dir)
        elapsed = perf_counter() - start
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **vars(sample), **{
            key: getattr(result, key) for key in ("features", "feature_valid_mask", "feature_id")
        })
        print(f"{result.sample_id} | shape={result.features.shape} | "
              f"valid={result.feature_valid_mask.sum()}/{len(sample.points)} | "
              f"cache={'hit' if hit else 'miss'} | {elapsed:.3f} s")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
