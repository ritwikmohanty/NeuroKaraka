"""Measures how much of IndoWordNet's Hindi data has a recorded HYPERNYMY link.

This is the number behind the design decision in ``hypernym_engine.py``:
hypernym-chain traversal alone cannot classify most nouns, because only a
small minority of synsets in the free pyiwn data dump have a hypernym at all,
so the engine falls back to gloss/lemma keyword matching. Run this to
re-derive that figure instead of trusting the comment.

Usage:
    python scripts/ontology_coverage.py
    python scripts/ontology_coverage.py --json-out checkpoints/ontology_coverage.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pyiwn

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.ontology.indowordnet_client import IndoWordNetClient  # noqa: E402


def measure(client: IndoWordNetClient) -> dict:
    totals: Counter = Counter()
    with_hypernym: Counter = Counter()
    for synset in client._iwn.all_synsets():
        pos = str(synset.pos())
        totals[pos] += 1
        if client.hypernyms(synset):
            with_hypernym[pos] += 1

    total = sum(totals.values())
    linked = sum(with_hypernym.values())
    return {
        "total_synsets": total,
        "synsets_with_hypernym": linked,
        "fraction": linked / total if total else 0.0,
        "by_pos": {
            pos: {
                "total": totals[pos],
                "with_hypernym": with_hypernym[pos],
                "fraction": with_hypernym[pos] / totals[pos],
            }
            for pos in sorted(totals)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    result = measure(IndoWordNetClient())
    print(
        f"{result['synsets_with_hypernym']} / {result['total_synsets']} Hindi synsets "
        f"have a HYPERNYMY relation ({result['fraction']:.1%})"
    )
    for pos, stats in result["by_pos"].items():
        print(f"  {pos:>10}: {stats['with_hypernym']:>6} / {stats['total']:>6} ({stats['fraction']:.1%})")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
