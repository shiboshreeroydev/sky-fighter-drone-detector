#!/usr/bin/env python3
"""List the real datasets (datasets/registry.json) and merge downloaded
YOLO datasets into one Jet/Drone/Bird training set.

    python tools/download_datasets.py            # list datasets + commands
    python tools/download_datasets.py --merge datasets/raw1 datasets/raw2 \
        --out datasets/merged
Merge expects each source in YOLO layout (images/{train,val},
labels/{train,val}) with its own data.yaml names; every source class
name containing jet/aircraft/plane/F-/Su-/MiG... -> Jet, drone/uav ->
Drone, bird -> Bird. Unmapped classes are dropped and reported.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ["Jet", "Drone", "Bird"]
JET_KEYS = ("jet", "aircraft", "plane", "fighter", "f-", "su-", "mig",
            "rafale", "typhoon", "bomber", "military")
DRONE_KEYS = ("drone", "uav", "quadcopter", "multirotor")


def map_class(name: str) -> int | None:
    n = name.lower()
    if "bird" in n:
        return 2
    if any(k in n for k in DRONE_KEYS):
        return 1
    if any(k in n for k in JET_KEYS):
        return 0
    return None


def list_datasets() -> None:
    registry = json.loads((ROOT / "datasets" / "registry.json")
                          .read_text(encoding="utf-8"))
    for d in registry["datasets"]:
        print(f"\n• {d['name']}\n  {d['task']} — {d['size']}\n"
              f"  {d['url']}\n  download: {d['download']}")


def read_names(data_yaml: Path) -> list[str]:
    names, in_names = [], False
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            in_names = True
            rest = line.split(":", 1)[1].strip()
            if rest.startswith("["):
                return [s.strip(" '\"") for s in rest.strip("[]").split(",")]
            continue
        if in_names:
            stripped = line.strip()
            if ":" in stripped and stripped.split(":")[0].isdigit():
                names.append(stripped.split(":", 1)[1].strip(" '\""))
            elif stripped and not line.startswith(" "):
                break
    return names


def merge(sources: list[Path], out: Path) -> None:
    kept = dropped = 0
    for src in sources:
        names = read_names(src / "data.yaml")
        mapping = {i: map_class(n) for i, n in enumerate(names)}
        print(f"{src}: classes {names} -> "
              f"{ {names[i]: TARGET[m] if m is not None else 'DROP' for i, m in mapping.items()} }")
        for split in ("train", "val"):
            img_src = src / "images" / split
            if not img_src.exists():
                continue
            img_dst = out / "images" / split
            lbl_dst = out / "labels" / split
            img_dst.mkdir(parents=True, exist_ok=True)
            lbl_dst.mkdir(parents=True, exist_ok=True)
            for img in img_src.iterdir():
                if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                lbl = src / "labels" / split / (img.stem + ".txt")
                lines = []
                if lbl.exists():
                    for line in lbl.read_text(encoding="utf-8").splitlines():
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        mapped = mapping.get(int(parts[0]))
                        if mapped is None:
                            dropped += 1
                            continue
                        lines.append(f"{mapped} " + " ".join(parts[1:5]))
                if not lines:
                    continue
                shutil.copy2(img, img_dst / f"{src.name}_{img.name}")
                (lbl_dst / f"{src.name}_{img.stem}.txt").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8")
                kept += 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: Jet\n  1: Drone\n  2: Bird\n", encoding="utf-8")
    print(f"\nMerged {kept} images into {out} (dropped {dropped} unmapped boxes)")
    print(f"Train: python tools/train.py --data {out}/data.yaml --model yolov8l.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merge", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "merged")
    args = ap.parse_args()
    if args.merge:
        merge(args.merge, args.out)
    else:
        list_datasets()
