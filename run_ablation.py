"""Run isolated ablations; --offline never calls the fixed generator."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


VARIANTS = ["B0", "V1", "V2", "V3", "V4", "V5", "V6"]
CHANGES = [
    "naive baseline",
    "table conversion",
    "structural chunking",
    "query parsing + metadata filtering",
    "per-company retrieval",
    "evidence-based abstention",
    "lexical coverage reranking",
]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def truth(value):
    return str(value).lower() == "true"


def offline_run(h, folder, output):
    corpus = h.load_corpus(folder / "corpus")
    questions = h.load_json(folder / "questions.json")
    gold = h.load_json(folder / "ground_truth.json")
    metadata = h.load_json(folder / "docs.json")
    tables = h.load_json(folder / "tables.json")

    if not all([corpus, questions, gold, metadata, tables]):
        raise ValueError(
            "Offline diagnostics require the complete public_test dataset"
        )

    before = h.USAGE.llm_calls
    table_scores = [
        h.table_score(h.table_to_text(t["html"]), t)
        for t in tables
    ]

    chunks, problems = [], {}
    for filename, html in corpus.items():
        result = h.chunk_document(filename, html)
        problems[filename] = h.document_problems(
            result, None, metadata[filename], filename
        )
        chunks.extend(result)

    if h.USAGE.llm_calls != before:
        raise AssertionError("LLM called during Task 1")

    # Match the official runner: parse before building the index.
    # For B0/V1/V2 this independent score does not mean retrieval
    # uses query parsing.
    parsed = {
        qid: h.parse_query(q)
        for qid, q in questions.items()
    }
    index = h.build_index(chunks)
    legal = {id(c) for c in chunks}

    rows = []
    for qid, q in questions.items():
        result = h.retrieve(index, q)
        valid = (
            isinstance(result, list)
            and len(result) <= 5
            and all(id(c) in legal for c in result)
        )
        if not valid:
            raise AssertionError(f"Illegal retrieval: {qid}")

        g = gold[qid]
        rows.append({
            "id": qid,
            "category": g["category"],
            "question": q,
            "parsed": json.dumps(
                parsed[qid], ensure_ascii=False
            ),
            "parse_score": h.parse_score(parsed[qid], g),
            "retrieved": ";".join(sorted({
                c.metadata["source"] for c in result
            })),
            "valid": valid,
            "retrieval_hit": (
                h.retrieval_hit(result, g)
                if g["evidence"] else ""
            ),
            "answer": "",
            "correct": "",
            "expected": "",
        })

    write_csv(output, rows)
    (output.parent / "document_problems.json").write_text(
        json.dumps(problems, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return (
        sum(table_scores) / len(table_scores),
        sum(not p for p in problems.values()) / len(problems),
    )


def worker(args):
    # Import only after the parent sets HW4_VARIANT.
    import hw4 as h

    folder = Path(args.data_folder).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    mode = "offline" if args.offline else "full"
    output = output_dir / (
        "diagnostics.csv" if args.offline else "results.csv"
    )

    if args.offline:
        table_share, document_share = offline_run(
            h, folder, output
        )
    else:
        if not os.environ.get("DEEPSEEK_API_KEY"):
            raise RuntimeError(
                "Set DEEPSEEK_API_KEY in the environment or .env "
                "before a full run"
            )

        sys.argv = [
            str(Path(h.__file__)),
            "--data-folder", str(folder),
            "--output", str(output),
        ]
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):
                # Unmodified official runner and fixed generator.
                h.main()
        finally:
            print(captured.getvalue(), end="")

        text = captured.getvalue()
        if "Generator failed on" in text or "Traceback" in text:
            raise RuntimeError(
                "Run had errors; inspect run.log before reporting results"
            )

        def percentage(pattern):
            match = re.search(pattern, text)
            return float(match.group(1)) / 100 if match else None

        table_share = percentage(
            r"Task 1\.1 table_to_text: ([\d.]+)%"
        )
        document_share = percentage(
            r"Task 1\.2 chunk_document: ([\d.]+)%"
        )

    seconds = time.perf_counter() - start
    if seconds > h.TIME_LIMIT_SECONDS:
        raise RuntimeError("Run exceeded the 30-minute limit")

    with output.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    gold = h.load_json(folder / "ground_truth.json")
    if not gold:
        raise ValueError(
            "Ablations require public ground_truth.json for evaluation"
        )

    answerable = [
        r for r in rows if gold[r["id"]]["evidence"]
    ]
    unanswerable = [
        r for r in rows if not gold[r["id"]]["evidence"]
    ]

    def fraction(items, predicate):
        return (
            sum(predicate(r) for r in items)
            / max(len(items), 1)
        )

    summary = {
        "variant": h.HW_VARIANT,
        "mode": mode,
        "change": CHANGES[VARIANTS.index(h.HW_VARIANT)],
        "table_share": table_share,
        "document_share": document_share,
        "parse_mean": (
            sum(float(r["parse_score"]) for r in rows) / len(rows)
        ),
        "valid_nonempty": fraction(
            answerable,
            lambda r: truth(r["valid"]) and bool(r["retrieved"]),
        ),
        "recall_at_5": fraction(
            answerable,
            lambda r: truth(r["retrieval_hit"]),
        ),
        "kept": fraction(
            answerable,
            lambda r: bool(r["retrieved"]),
        ),
        "rejected": fraction(
            unanswerable,
            lambda r: not r["retrieved"],
        ),
        "accuracy": (
            None if args.offline
            else fraction(rows, lambda r: truth(r["correct"]))
        ),
        "runtime_seconds": round(seconds, 3),
        "retriever_usage": h.USAGE.summary(),
        "generator_usage": h.GENERATOR_USAGE.summary(),
        "code_sha256": hashlib.sha256(
            Path(h.__file__).read_bytes()
        ).hexdigest(),
        "configuration": {
            "chunk_size": 1000,
            "baseline_overlap": 100,
            "top_k": 5,
            "tables": h._LEVEL >= 1,
            "structure": h._LEVEL >= 2,
            "metadata_filter": h._LEVEL >= 3,
            "per_company": h._LEVEL >= 4,
            "abstention": h._LEVEL >= 5,
            "lexical_rerank": h._LEVEL >= 6,
        },
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--output-dir", default="experiments")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=VARIANTS,
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.worker:
        worker(args)
        return

    script = Path(__file__).resolve()
    folder = Path(args.data_folder).resolve()
    base = Path(args.output_dir).resolve() / (
        "offline" if args.offline else "full"
    )

    summaries = []
    for variant in args.variants:
        destination = base / variant
        destination.mkdir(parents=True, exist_ok=True)

        env = {
            **os.environ,
            "HW4_VARIANT": variant,
            "PYTHONUNBUFFERED": "1",
        }
        command = [
            sys.executable,
            str(script),
            "--worker",
            "--data-folder", str(folder),
            "--output-dir", str(destination),
        ]
        if args.offline:
            command.append("--offline")

        print(
            f"Running {variant}; log: {destination / 'run.log'}",
            flush=True,
        )
        with (destination / "run.log").open(
            "w", encoding="utf-8"
        ) as log:
            subprocess.run(
                command,
                env=env,
                cwd=script.parent,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1800,
            )

        summaries.append(json.loads(
            (destination / "summary.json").read_text()
        ))

    (base / "summary.json").write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8",
    )
    flat = [
        {
            k: json.dumps(v) if isinstance(v, dict) else v
            for k, v in row.items()
        }
        for row in summaries
    ]
    write_csv(base / "summary.csv", flat)
    print(f"Finished: {base / 'summary.csv'}")


if __name__ == "__main__":
    main()