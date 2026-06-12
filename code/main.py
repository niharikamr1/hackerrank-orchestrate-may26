"""
main.py — End-to-end pipeline runner for the HackerRank Orchestrate challenge.

Pipeline order per ticket
--------------------------
1. Pre-LLM keyword scan        (validator.pre_llm_escalation_check)
2. BM25 retrieval + company filter  (retriever.Retriever.query)
   - company="None"/blank -> search all companies, take highest-scoring result
3. Confidence gate              (validator.confidence_gate)
4. Ollama LLM call              (agent.call_ollama)
5. Schema validation            (validator.validate_output)
6. Write row to output CSV      (incremental, flushed after every row)

Usage
-----
    python code/main.py                          # full run (default)
    python code/main.py --sample                 # sample CSV only
    python code/main.py --input PATH --output PATH
    python code/main.py --verbose                # print retrieval + LLM details
    python code/main.py --delay 0.5              # sleep 0.5s between tickets

Failure policy
--------------
Any per-ticket exception is caught, written to error.log, and the ticket
receives an escalation fallback — the overall run never crashes mid-stream.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import pathlib
import sys
import time
import traceback
from collections import Counter

from config import (
    ERROR_LOG,
    FULL_CSV,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OUTPUT_CSV,
    SAMPLE_CSV,
)

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------
# Submission columns listed first so evaluators see them before input columns
SUBMISSION_FIELDS = ["status", "product_area", "response", "justification", "request_type"]
OUTPUT_FIELDS     = ["issue", "subject", "company"] + SUBMISSION_FIELDS
REQUIRED_INPUT_COLS = {"Issue", "Subject", "Company"}

# ---------------------------------------------------------------------------
# Escalation fallback written when a per-ticket exception occurs
# ---------------------------------------------------------------------------
_ERROR_FALLBACK: dict[str, str] = {
    "status":        "escalated",
    "product_area":  "processing-error",
    "response":      "An internal error occurred while processing your request. A human agent will follow up.",
    "justification": "Pipeline exception — see error.log for details.",
    "request_type":  "product_issue",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _out(msg: str, **kwargs) -> None:
    """Print with UTF-8-safe stdout."""
    print(msg, **kwargs)


def _normalize_company(raw: str) -> str:
    """Return the canonical company name, or 'None' when blank/unknown."""
    v = raw.strip()
    return "None" if (not v or v.lower() == "none") else v


def _short(text: str, n: int = 52) -> str:
    """Truncate *text* to *n* characters for progress display."""
    text = text.replace("\n", " ").strip()
    return (text[:n] + "…") if len(text) > n else text


def _log_error(log_path: pathlib.Path, idx: int, issue: str, exc: Exception) -> None:
    """Append a structured error record to *log_path*."""
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n[{ts}] ticket #{idx}\n")
        f.write(f"  issue: {issue[:120].replace(chr(10), ' ')}\n")
        f.write(f"  error: {exc}\n")
        f.write(traceback.format_exc())
        f.write("\n")


# ---------------------------------------------------------------------------
# Pre-run verifications
# ---------------------------------------------------------------------------
def verify_prereqs(csv_path: pathlib.Path, retriever) -> None:
    """
    Assert all preconditions before the run begins.

    Checks:
    - Ollama is running and the configured model is pulled.
    - The corpus retriever has at least one chunk loaded.
    - The input CSV exists and contains the three required columns.

    Exits with code 1 if any check fails.
    """
    from agent import check_ollama_health
    check_ollama_health()

    chunk_count = len(retriever.chunks)
    if chunk_count == 0:
        _out("ERROR: Retriever has 0 chunks — corpus not loaded.")
        sys.exit(1)
    _out(f"[check] Corpus OK — {chunk_count} chunks indexed.")

    if not csv_path.exists():
        _out(f"ERROR: Input CSV not found: {csv_path}")
        sys.exit(1)
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
    missing = REQUIRED_INPUT_COLS - fields
    if missing:
        _out(f"ERROR: Input CSV missing columns: {missing}")
        sys.exit(1)
    _out(f"[check] Input CSV OK — columns present: {sorted(fields)}")


# ---------------------------------------------------------------------------
# Post-run verifications
# ---------------------------------------------------------------------------
def verify_output(csv_path: pathlib.Path, expected_rows: int) -> bool:
    """
    Check output.csv integrity after the run.

    Verifies:
    - Row count matches the input CSV.
    - All five submission columns are present.
    - No submission column cell is empty.

    Returns True when all checks pass.
    """
    _out("\n" + "=" * 60)
    _out("OUTPUT VERIFICATION")
    _out("=" * 60)
    all_ok = True

    if not csv_path.exists():
        _out("  FAIL  output.csv does not exist.")
        return False

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows   = list(reader)
        fields = set(reader.fieldnames or [])

    count_ok = len(rows) == expected_rows
    _out(f"  {'PASS' if count_ok else 'FAIL'}  Row count: {len(rows)} (expected {expected_rows})")
    if not count_ok:
        all_ok = False

    for col in SUBMISSION_FIELDS:
        col_ok = col in fields
        _out(f"  {'PASS' if col_ok else 'FAIL'}  Column '{col}' present")
        if not col_ok:
            all_ok = False

    blank_cells = [
        (i + 1, col)
        for i, row in enumerate(rows)
        for col in SUBMISSION_FIELDS
        if not row.get(col, "").strip()
    ]
    if blank_cells:
        all_ok = False
        _out(f"  FAIL  Blank cells found ({len(blank_cells)}):")
        for r, c in blank_cells[:10]:
            _out(f"         row {r}, column '{c}'")
    else:
        _out("  PASS  No blank values in any submission column")

    _out(f"\nOutput verification: {'PASSED' if all_ok else 'FAILED'}")
    return all_ok


# ---------------------------------------------------------------------------
# Final stats
# ---------------------------------------------------------------------------
def print_stats(results: list[dict[str, str]], total_input: int) -> None:
    """Print a summary table of status and request_type distributions."""
    _out("\n" + "=" * 60)
    _out("FINAL STATS")
    _out("=" * 60)
    n         = len(results)
    replied   = sum(1 for r in results if r["status"] == "replied")
    escalated = sum(1 for r in results if r["status"] == "escalated")
    rt_counts = Counter(r["request_type"] for r in results)

    _out(f"  Tickets processed : {n} / {total_input}")
    _out(f"  Replied           : {replied}  ({100 * replied // n if n else 0}%)")
    _out(f"  Escalated         : {escalated}  ({100 * escalated // n if n else 0}%)")
    _out("\n  Breakdown by request_type:")
    for rt, count in sorted(rt_counts.items(), key=lambda x: -x[1]):
        _out(f"    {rt:<20} {count}")


# ---------------------------------------------------------------------------
# Output preview
# ---------------------------------------------------------------------------
def print_preview(csv_path: pathlib.Path, n: int = 5) -> None:
    """Print the first *n* rows of *csv_path* in a human-readable format."""
    _out(f"\n{'=' * 60}")
    _out(f"FIRST {n} ROWS OF output.csv")
    _out("=" * 60)
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for i, row in enumerate(rows[:n], 1):
        _out(f"\n--- Row {i} ---")
        for col in SUBMISSION_FIELDS:
            val = row.get(col, "").replace("\n", " ")
            _out(f"  {col:<15}: {val[:120]}")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python code/main.py",
        description="HackerRank Orchestrate — Support Triage Pipeline",
    )
    p.add_argument(
        "--input", metavar="PATH", default=None,
        help="Path to input CSV (default: support_tickets/support_tickets.csv)",
    )
    p.add_argument(
        "--output", metavar="PATH", default=None,
        help="Path to output CSV (default: support_tickets/output.csv)",
    )
    p.add_argument(
        "--sample", action="store_true",
        help="Use sample_support_tickets.csv as input (overrides --input)",
    )
    p.add_argument(
        "--verbose", action="store_true",
        help="Print per-ticket retrieval results and raw LLM output",
    )
    p.add_argument(
        "--delay", type=float, default=0.0, metavar="SECONDS",
        help="Sleep this many seconds between tickets (default: 0.0)",
    )
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    """
    Entry point for the full triage pipeline.

    Reads the input CSV row-by-row, runs each ticket through the five-step
    safety + retrieval + LLM pipeline, and writes results incrementally to
    the output CSV. Prints final stats and verifies the output after completion.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _build_parser().parse_args(argv)

    # Resolve paths
    if args.sample:
        csv_path = SAMPLE_CSV
    elif args.input:
        csv_path = pathlib.Path(args.input)
    else:
        csv_path = FULL_CSV

    out_path = pathlib.Path(args.output) if args.output else OUTPUT_CSV
    model    = OLLAMA_MODEL
    base_url = OLLAMA_BASE_URL

    # ── Pre-run checks ───────────────────────────────────────────────────────
    _out("\n" + "=" * 60)
    _out("PRE-RUN CHECKS")
    _out("=" * 60)

    _out("Loading corpus and retriever …")
    from retriever import Retriever
    retriever = Retriever()

    verify_prereqs(csv_path, retriever)

    # ── Read input ───────────────────────────────────────────────────────────
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    label = "SAMPLE" if args.sample else ("CUSTOM" if args.input else "FULL")
    _out(f"\nRunning {label} pipeline — {total} tickets -> {out_path}\n")

    ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(ERROR_LOG, "w", encoding="utf-8") as f:
        f.write(f"Error log — {datetime.datetime.now().isoformat()}\n")

    # ── Open output CSV ──────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_f  = open(out_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_f, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
    writer.writeheader()
    out_f.flush()

    results: list[dict[str, str]] = []
    errors:  list[int]            = []

    # ── Process tickets ──────────────────────────────────────────────────────
    try:
        from agent import resolve_ticket
        for idx, row in enumerate(rows, 1):
            issue   = row.get("Issue",   "").strip()
            subject = row.get("Subject", "").strip()
            company = _normalize_company(row.get("Company", ""))

            _out(f"[{idx:>2}/{total}] {_short(issue, 52)} … ", end="", flush=True)

            try:
                result = resolve_ticket(
                    issue=issue,
                    subject=subject,
                    company=company,
                    retriever=retriever,
                    model=model,
                    base_url=base_url,
                    verbose=args.verbose,
                )
            except Exception as exc:
                _log_error(ERROR_LOG, idx, issue, exc)
                errors.append(idx)
                result = dict(_ERROR_FALLBACK)
                _out("ERROR (logged) -> escalated")
            else:
                _out(f"{result['status'].upper()} ({result['request_type']})")

            writer.writerow({
                "issue":         issue,
                "subject":       subject,
                "company":       company,
                "status":        result["status"],
                "product_area":  result["product_area"],
                "response":      result["response"],
                "justification": result["justification"],
                "request_type":  result["request_type"],
            })
            out_f.flush()
            results.append(result)

            if args.delay > 0:
                time.sleep(args.delay)

    finally:
        out_f.close()

    if errors:
        _out(f"\nWARNING: {len(errors)} ticket(s) errored (rows {errors}) — see {ERROR_LOG}")

    # ── Post-run summary ─────────────────────────────────────────────────────
    print_stats(results, total)
    verify_output(out_path, total)
    print_preview(out_path, n=5)

    _out(f"\nDone. Output: {out_path}")


if __name__ == "__main__":
    main()
