"""Write <config>_ssd.json next to each given config in this tree: the same JSON with every value equal to the
hard-disk cache root replaced by the SSD copy (paper run, 2026-12-08). Nothing else changes; the script checks it.

    make_ssd_configs.py <tree>/<relative config> ...
"""
import json
import sys
from pathlib import Path

HDD = "/mnt/mydrive/validation-model/cache_v4"
SSD = "/media/sempai/data/validation-model/cache_v4"
DEV = Path(__file__).resolve().parents[1]


def swap(value, hits):
    if isinstance(value, dict):
        return {k: swap(v, hits) for k, v in value.items()}
    if isinstance(value, list):
        return [swap(v, hits) for v in value]
    if value == HDD:
        hits.append(1)
        return SSD
    return value


def unswap(value):
    if isinstance(value, dict):
        return {k: unswap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unswap(v) for v in value]
    return HDD if value == SSD else value


for arg in sys.argv[1:]:
    source = Path(arg)
    tree = next(p for p in source.parents if p.name.startswith("vm-"))
    relative = source.relative_to(tree)
    original = json.loads(source.read_text())
    hits = []
    new = swap(original, hits)
    assert len(hits) == 1, (source, len(hits))
    assert unswap(new) == original
    assert SSD not in json.dumps(original)
    target = DEV / relative.with_name(relative.stem + "_ssd.json")
    target.write_text(json.dumps(new, indent=2) + "\n")
    print(f"{source} -> {target.relative_to(DEV)}")
