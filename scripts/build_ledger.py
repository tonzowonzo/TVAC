"""Builds the label ledger for every clip.

Usage:
  python scripts/build_ledger.py --data data --rules v1 --out runs/labels/v1
  python scripts/build_ledger.py --data data --rules v2 \
      --animalness runs/fullframe/animalness.parquet --out runs/labels/v2

Writes `ledger.parquet`, `ledger_params.json` and `transition_matrix.csv`.
"""

import argparse
import dataclasses
import hashlib
import json
import multiprocessing
import pathlib
import subprocess

import numpy as np
import pandas as pd

from tvac.data import metadata
from tvac.data import splits
from tvac.labels import ledger
from tvac.labels import repair
from tvac.labels import transfer

OFFICIAL = "splits_official/new-zealand-wildlife-thermal-imaging-splits.json"
RULES = {"v1": transfer.RULES_V1, "v2": transfer.RULES_V2}


def _clip(job: tuple) -> list[dict]:
    data, clip_id, official, ours, rules, trajectories = job
    try:
        meta = metadata.load_clip_metadata(
            data / "full" / "individual-metadata", clip_id
        )
        return ledger.clip_rows(
            meta,
            data / "hdf" / f"{clip_id}.hdf5",
            official,
            ours,
            rules=rules,
            trajectories=trajectories,
        )
    except Exception as e:  # noqa: BLE001 - recorded per clip in the ledger
        return [dict(clip=clip_id, error=repr(e)[:200])]


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _trajectories(path: pathlib.Path) -> dict[int, dict]:
    table = pd.read_parquet(path)
    out: dict[int, dict] = {}
    for (clip_id, k), g in table.groupby(["clip", "k"]):
        g = g.sort_values("tub")
        out.setdefault(int(clip_id), {})[int(k)] = (
            g["tub"].to_numpy(),
            g["p"].to_numpy(),
        )
    return out


def main() -> None:
    """Builds and writes the ledger."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--rules", choices=sorted(RULES), default="v1")
    ap.add_argument("--animalness", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="first N clips only (smoke)")
    ap.add_argument(
        "--only-scored",
        action="store_true",
        help="only clips with animal-ness rows",
    )
    args = ap.parse_args()
    rules = RULES[args.rules]
    if rules.min_animalness is not None and args.animalness is None:
        ap.error(f"--rules {args.rules} needs --animalness")
    if rules.min_animalness is None and args.animalness is not None:
        ap.error(f"--rules {args.rules} does not use --animalness")

    official = splits.official_split(args.data / OFFICIAL)
    ours = splits.our_split_sites()
    md_dir = args.data / "full" / "individual-metadata"
    clip_ids = sorted(
        int(n.removesuffix("_metadata.json"))
        for n in (p.name for p in md_dir.iterdir())
        if n.endswith("_metadata.json")
    )
    trajectories = _trajectories(args.animalness) if args.animalness else {}
    if args.only_scored:
        clip_ids = [c for c in clip_ids if c in trajectories]
    clip_ids = clip_ids[: args.limit]
    sites = {}
    jobs = []
    for c in clip_ids:
        if c not in sites:
            sites[c] = metadata.load_clip_metadata(md_dir, c).get("location")
        jobs.append(
            (
                args.data,
                c,
                official.get(c, "none"),
                ours.get(sites[c], "train"),
                rules,
                trajectories.get(c, {}),
            )
        )
    rows = []
    with multiprocessing.Pool(args.workers) as pool:
        for done, result in enumerate(pool.imap_unordered(_clip, jobs, 32)):
            rows += result
            if done % 10000 == 0:
                print(f"{done}/{len(jobs)} clips", flush=True)

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    table = pd.DataFrame(rows).assign(code_commit=commit)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out / "ledger.parquet")
    params = dict(
        rules=dataclasses.asdict(rules),
        repair=dataclasses.asdict(repair.DEFAULT_PARAMS),
        transfer=dict(
            cover=transfer.COVER,
            iou=transfer.IOU,
            near_px=transfer.NEAR_PX,
            hot_k=transfer.HOT_K,
        ),
        code_commit=commit,
        animalness=(
            dict(path=str(args.animalness), sha256=_sha256(args.animalness))
            if args.animalness
            else None
        ),
    )
    params["rules"] = {
        k: sorted(v) if isinstance(v, frozenset) else v
        for k, v in params["rules"].items()
    }
    (args.out / "ledger_params.json").write_text(json.dumps(params, indent=1))
    ok = table[table["error"].isna()] if "error" in table else table
    pd.crosstab(ok["orig_label"], ok["new_label"]).to_csv(
        args.out / "transition_matrix.csv"
    )
    errors = int(table["error"].notna().sum()) if "error" in table else 0
    print(
        f"{len(ok)} pieces from {ok['clip'].nunique()} clips, {errors} errors; "
        f"changed {int(ok['changed'].sum())} ({ok['changed'].mean():.1%})"
    )
    print(ok["rule"].value_counts().to_string())
    if "animalness" in ok:
        print(f"pieces with animal-ness: {np.isfinite(ok['animalness']).sum()}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
