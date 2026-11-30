#!/usr/bin/env python3
"""Compare Ollama models with rowrag's golden-set answer evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ("qwen2.5:7b", "qwen3:8b")
CSV_FIELDS = (
    "model",
    "hit@5",
    "mrr",
    "accuracy",
    "abstain_ok",
    "cited",
    "lang_ok",
    "p50_ms",
    "p95_ms",
    "errors",
)


def _run_rowrag(arguments: list[str], env: dict[str, str]) -> None:
    command = [sys.executable, "-m", "rowrag", *arguments]
    print(f"\n$ {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _summary_row(model: str, stats: dict) -> dict[str, str]:
    latency = stats.get("latency_ms", {})
    return {
        "model": model,
        "hit@5": _rate(stats.get("hit@5")),
        "mrr": f"{stats['mrr']:.3f}" if stats.get("mrr") is not None else "-",
        "accuracy": _rate(stats.get("accuracy")),
        "abstain_ok": _rate(stats.get("abstain_ok")),
        "cited": _rate(stats.get("cited")),
        "lang_ok": _rate(stats.get("lang_ok")),
        "p50_ms": str(latency.get("p50", "-")),
        "p95_ms": str(latency.get("p95", "-")),
        "errors": str(stats.get("errors", "-")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help="Ollama model tags to compare (default: qwen2.5:7b qwen3:8b)")
    parser.add_argument("--index", default="index", help="existing rowrag index (default: index)")
    parser.add_argument("--golden", default="eval/golden_ollama.jsonl",
                        help="golden-set JSONL (default: eval/golden_ollama.jsonl)")
    parser.add_argument("--output-dir", default="benchmark-results",
                        help="directory for JSON reports and comparison CSV")
    args = parser.parse_args()

    index_path = (ROOT / args.index).resolve()
    golden_path = (ROOT / args.golden).resolve()
    output_dir = (ROOT / args.output_dir).resolve()
    if not (index_path / "manifest.json").is_file():
        parser.error(f"index not found at {index_path}; build it with `rowrag ingest` first")
    if not golden_path.is_file():
        parser.error(f"golden set not found: {golden_path}")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not contain duplicate model tags")

    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, str]] = []
    for model in args.models:
        env = os.environ.copy()
        if model.lower().startswith("qwen3"):
            env["ROWRAG_THINK"] = "false"

        try:
            _run_rowrag(["doctor", "--llm-backend", "ollama", "--llm-model", model], env)
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
            report_path = output_dir / f"{safe_name}.json"
            _run_rowrag(
                [
                    "eval",
                    "--llm-backend", "ollama",
                    "--llm-model", model,
                    "--index", str(index_path),
                    "--golden", str(golden_path),
                    "--modes", "full",
                    "--answers",
                    "--out", str(report_path),
                ],
                env,
            )
        except subprocess.CalledProcessError as exc:
            print(f"\nBenchmark detenido para {model}: rowrag salió con código {exc.returncode}.",
                  file=sys.stderr)
            return exc.returncode or 1

        report = json.loads(report_path.read_text(encoding="utf-8"))
        summaries.append(_summary_row(model, report["modes"]["full"]))
        if report["modes"]["full"].get("errors", 0):
            print(f"Advertencia: {model} tuvo errores en algunas preguntas; revisa {report_path}.",
                  file=sys.stderr)

    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)

    widths = {
        field: max(len(field), *(len(row[field]) for row in summaries))
        for field in CSV_FIELDS
    }
    print("\nComparación (modo full, respuestas incluidas):")
    print("  ".join(field.ljust(widths[field]) for field in CSV_FIELDS))
    print("  ".join("-" * widths[field] for field in CSV_FIELDS))
    for row in summaries:
        print("  ".join(row[field].ljust(widths[field]) for field in CSV_FIELDS))
    print(f"\nInformes JSON y CSV guardados en: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
