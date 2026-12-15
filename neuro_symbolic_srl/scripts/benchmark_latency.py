"""Benchmarks p50/p95/p99 CPU inference latency of the quantized ONNX SRL model.

Measures only the exported neural graph (encoder + role scorer) via
onnxruntime — the piece Section 7 of context.txt's latency target (p95 <=
20ms) is actually about — not the full pipeline's Python-side ontology
masking / Viterbi decode, which are comparatively cheap, or the WSD head's
gloss-embedding lookups, which depend on IndoWordNet I/O rather than model
inference.

Inputs carry the same morphology features the API would compute (case and
clitic ids from ``MorphologyExtractor``), not zeros.

Pass several values to ``--intra-op-threads`` and ``--lengths`` to sweep
thread counts against sentence length: mean latency alone hides the effect
that matters here, where extra threads can lower the mean while raising
p95/p99 on short inputs (thread start-up/synchronisation costs more than it
saves when there is little work to split).

``--rounds N`` splits each configuration's requests into N rounds and
interleaves the configurations round by round, so a burst of background load
on the machine is spread across every configuration instead of landing on
whichever one happened to be running.

Usage:
    python scripts/benchmark_latency.py
    python scripts/benchmark_latency.py --intra-op-threads 1 2 4 --lengths short medium long \
        --rounds 5 --json-out checkpoints/latency.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import yaml
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.data_pipeline.morphology_extractor import MorphologyExtractor  # noqa: E402

_MODEL_CONFIG_PATH = _REPO_ROOT / "config" / "model_config.yaml"

# (tokens, predicate word index)
_SENTENCES: Dict[str, Tuple[List[str], int]] = {
    "short": (["चाबी", "ने", "ताला", "खोला"], 3),
    "medium": (["पुलिस", "ने", "दूरबीन", "से", "चोर", "को", "देखा"], 6),
    "long": (
        "कल सुबह पुलिस ने बाज़ार में दूरबीन से उस चोर को बहुत ध्यान से देखा "
        "जो दुकान से पैसे चुरा रहा था".split(),
        14,
    ),
}


def _build_inputs(
    tokenizer, morphology: MorphologyExtractor, tokens: List[str], predicate_word_index: int
) -> Dict[str, np.ndarray]:
    encoding = tokenizer(tokens, is_split_into_words=True)
    word_ids = encoding.word_ids()
    morph = morphology.extract(tokens)

    def _expand(word_level: List[int]) -> np.ndarray:
        return np.array(
            [[0 if wid is None else word_level[wid] for wid in word_ids]], dtype=np.int64
        )

    return {
        "input_ids": np.array([encoding["input_ids"]], dtype=np.int64),
        "attention_mask": np.array([encoding["attention_mask"]], dtype=np.int64),
        "case_marker_ids": _expand([m.case_marker_id for m in morph]),
        "clitic_ids": _expand([m.clitic_id for m in morph]),
        "predicate_mask": np.array(
            [[1 if wid == predicate_word_index else 0 for wid in word_ids]], dtype=np.int64
        ),
    }


def _make_session(onnx_path: Path, intra_op_threads: int) -> ort.InferenceSession:
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = intra_op_threads
    session_options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(onnx_path), sess_options=session_options, providers=["CPUExecutionProvider"]
    )


def _time_requests(
    session: ort.InferenceSession, feed: Dict[str, np.ndarray], num_requests: int
) -> np.ndarray:
    latencies_ms = np.empty(num_requests, dtype=np.float64)
    for i in range(num_requests):
        start = time.perf_counter()
        session.run(None, feed)
        latencies_ms[i] = (time.perf_counter() - start) * 1000.0
    return latencies_ms


def _summarise(latencies_ms: np.ndarray) -> Dict[str, float]:
    num_requests = len(latencies_ms)
    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    return {
        "num_requests": num_requests,
        "mean_ms": float(latencies_ms.mean()),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "min_ms": float(latencies_ms.min()),
        "max_ms": float(latencies_ms.max()),
    }


def benchmark(
    onnx_path: Path,
    num_requests: int = 1000,
    num_warmup: int = 20,
    intra_op_threads: int = 1,
    length: str = "medium",
) -> Dict[str, float]:
    """Latency stats for one (thread count, sentence length) configuration."""
    return sweep(onnx_path, num_requests, num_warmup, [intra_op_threads], [length])[0]


def sweep(
    onnx_path: Path,
    num_requests: int,
    num_warmup: int,
    thread_counts: List[int],
    lengths: List[str],
    rounds: int = 1,
) -> List[Dict[str, object]]:
    """Time every (threads, length) pair; ``num_requests`` per pair, split over ``rounds``."""
    with open(_MODEL_CONFIG_PATH, encoding="utf-8") as fh:
        model_config = yaml.safe_load(fh)
    tokenizer = AutoTokenizer.from_pretrained(model_config["encoder"]["backbone_name"])
    morphology = MorphologyExtractor()

    feeds = {}
    for length in lengths:
        tokens, predicate_index = _SENTENCES[length]
        feeds[length] = (len(tokens), _build_inputs(tokenizer, morphology, tokens, predicate_index))

    sessions = {threads: _make_session(onnx_path, threads) for threads in thread_counts}
    configs = [(threads, length) for threads in thread_counts for length in lengths]
    for threads, length in configs:
        for _ in range(num_warmup):
            sessions[threads].run(None, feeds[length][1])

    per_round = [num_requests // rounds + (1 if r < num_requests % rounds else 0) for r in range(rounds)]
    samples: Dict[Tuple[int, str], List[np.ndarray]] = {config: [] for config in configs}
    for round_size in per_round:
        for threads, length in configs:
            samples[(threads, length)].append(
                _time_requests(sessions[threads], feeds[length][1], round_size)
            )

    results: List[Dict[str, object]] = []
    for threads, length in configs:
        num_words, feed = feeds[length]
        results.append(
            {
                "intra_op_threads": threads,
                "length": length,
                "num_words": num_words,
                "num_subwords": int(feed["input_ids"].shape[1]),
                **_summarise(np.concatenate(samples[(threads, length)])),
            }
        )
    return results


def _power_source() -> str:
    """"AC power" / "battery" on macOS (where battery mode throttles the CPU), else "unknown"."""
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True,
                                 check=True).stdout
            return "battery" if "Battery Power" in out else "AC power"
        except (OSError, subprocess.CalledProcessError):
            pass
    return "unknown"


def _load_avg() -> float:
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return float("nan")


def _cpu_name() -> str:
    """Human-readable CPU name (e.g. "Apple M1"), best effort."""
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--onnx-model",
        default=str(_REPO_ROOT / "checkpoints" / "srl_net_int8.onnx"),
        help="Path to the (quantized) ONNX model to benchmark.",
    )
    parser.add_argument("--num-requests", type=int, default=1000)
    parser.add_argument("--num-warmup", type=int, default=20)
    parser.add_argument("--intra-op-threads", type=int, nargs="+", default=[1])
    parser.add_argument(
        "--lengths", nargs="+", choices=sorted(_SENTENCES), default=["medium"]
    )
    parser.add_argument(
        "--p95-target-ms",
        type=float,
        default=20.0,
        help="Report pass/fail against this p95 latency target (ms).",
    )
    parser.add_argument(
        "--rounds", type=int, default=1, help="Interleave configurations over this many rounds."
    )
    parser.add_argument("--json-out", default=None, help="Also write raw results as JSON.")
    args = parser.parse_args()

    load_start, power = _load_avg(), _power_source()
    cores = os.cpu_count() or 1
    if power == "battery" or load_start > 0.5 * cores:
        print(
            f"WARNING: noisy conditions (power: {power}, 1-min load average {load_start:.1f} "
            f"on {cores} cores). Tail latencies will reflect the machine, not the model; "
            "plug in and close busy apps for numbers worth reporting.",
            file=sys.stderr,
        )

    results = sweep(
        Path(args.onnx_model),
        args.num_requests,
        args.num_warmup,
        args.intra_op_threads,
        args.lengths,
        args.rounds,
    )
    conditions = {
        "power_source": power,
        "load_avg_1m_start": load_start,
        "load_avg_1m_end": _load_avg(),
        "cpu_count": cores,
    }

    header = f"{'threads':>7} {'length':>7} {'subwords':>8} {'mean':>7} {'p50':>7} {'p95':>7} {'p99':>7}  target"
    print(f"{args.num_requests} requests per row, latencies in ms ({_cpu_name()})")
    print(header)
    print("-" * len(header))
    for row in results:
        verdict = "PASS" if row["p95_ms"] <= args.p95_target_ms else "FAIL"
        print(
            f"{row['intra_op_threads']:>7} {row['length']:>7} {row['num_subwords']:>8} "
            f"{row['mean_ms']:>7.2f} {row['p50_ms']:>7.2f} {row['p95_ms']:>7.2f} "
            f"{row['p99_ms']:>7.2f}  {verdict} (p95 <= {args.p95_target_ms:g})"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "onnx_model": str(args.onnx_model),
                    "machine": platform.platform(),
                    "cpu": _cpu_name(),
                    "conditions": conditions,
                    "onnxruntime": ort.__version__,
                    "num_requests_per_config": args.num_requests,
                    "rounds": args.rounds,
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
