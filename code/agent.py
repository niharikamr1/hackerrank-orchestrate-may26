"""
agent.py — Support-ticket triage agent using Ollama (local LLM).

Responsibilities
----------------
1. check_ollama_health()  — confirm Ollama is running and the model is pulled.
2. build_prompt()         — assemble system + user prompt from retrieved chunks.
3. call_ollama()          — POST /api/generate (temperature=0, seed=42).
4. parse_response()       — extract first {...} JSON block; retry up to 2 times.
5. resolve_ticket()       — end-to-end: retrieve → prompt → generate → parse.

Required output fields (per problem_statement.md)
--------------------------------------------------
  status        : "replied" | "escalated"
  product_area  : str   (most relevant support category)
  response      : str   (user-facing answer grounded in corpus)
  justification : str   (concise decision rationale)
  request_type  : "product_issue" | "feature_request" | "bug" | "invalid"
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request
from typing import Any

from config import (
    GENERATE_OPTIONS,
    MAX_CHUNK_WORDS,
    MAX_RETRIES,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    TOP_K,
    VALID_REQUEST_TYPES,
    VALID_STATUSES,
)
from validator import (
    confidence_gate,
    pre_llm_escalation_check,
    validate_output,
)

# ---------------------------------------------------------------------------
# Safe escalation fallback (returned when all retries are exhausted)
# ---------------------------------------------------------------------------
ESCALATION_FALLBACK: dict[str, str] = {
    "status":        "escalated",
    "product_area":  "unknown",
    "response":      (
        "We were unable to process your request automatically. "
        "A human support agent will review your ticket and follow up shortly."
    ),
    "justification": "Automatic JSON parsing failed after all retries; escalating for safety.",
    "request_type":  "product_issue",
}

# ---------------------------------------------------------------------------
# System prompt — strictly grounds the model in retrieved passages
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are a support triage agent. Your ONLY knowledge source is the retrieved \
support passages provided below. You must NEVER add information, policies, \
steps, or claims that are not present verbatim or clearly implied in those \
passages. If the passages do not contain enough information to answer safely, \
set status to "escalated".

You must respond with ONLY a single valid JSON object — no explanation, no \
markdown, no preamble. The JSON must contain exactly these five fields:

{
  "status": "<replied|escalated>",
  "product_area": "<most relevant support category>",
  "response": "<user-facing answer grounded strictly in the passages>",
  "justification": "<one or two sentences explaining your decision>",
  "request_type": "<product_issue|feature_request|bug|invalid>"
}

Escalate when:
- The issue involves billing fraud, account compromise, or legal matters.
- The retrieved passages do not cover the issue sufficiently.
- The ticket contains threatening, abusive, or off-topic content.
- The company is not HackerRank, Claude, or Visa and the topic is outside corpus scope.
"""

# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
def check_ollama_health(
    base_url: str = OLLAMA_BASE_URL,
    model: str = OLLAMA_MODEL,
) -> bool:
    """
    Returns True if Ollama is running and *model* is pulled.
    Prints clear setup instructions and exits(1) if either check fails.
    """
    # 1. Is Ollama reachable?
    try:
        req = urllib.request.Request(f"{base_url}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, OSError) as exc:
        print("=" * 60)
        print("ERROR: Ollama is not reachable.")
        print(f"       {exc}")
        print()
        print("Setup instructions:")
        print("  1. Download Ollama from https://ollama.com/download")
        print("  2. Install and launch it (it runs as a background service).")
        print(f"  3. Pull the model:  ollama pull {model}")
        print(f"  4. Verify:          curl {base_url}/api/tags")
        print("=" * 60)
        sys.exit(1)

    # 2. Is the requested model available?
    pulled = [m["name"] for m in data.get("models", [])]
    # accept either "llama3.2:3b" or "llama3.2:3b-instruct-q4_0" etc.
    model_base = model.split(":")[0]
    matched = [
        p for p in pulled
        if p == model or p.startswith(model_base + ":")
    ]

    if not matched:
        print("=" * 60)
        print(f"ERROR: Model '{model}' is not pulled in Ollama.")
        print()
        print("Currently available models:")
        for p in pulled:
            print(f"  • {p}")
        print()
        print("Setup instructions:")
        print(f"  Run:  ollama pull {model}")
        print(f"  Then re-run this script.")
        print()
        print("To use a different model without pulling, set the env var:")
        print(f"  OLLAMA_MODEL=<model_name> python agent.py")
        print("=" * 60)
        sys.exit(1)

    print(f"[health] Ollama OK — model '{matched[0]}' is available.")
    return True


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def _trim_chunk(text: str, max_words: int = MAX_CHUNK_WORDS) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + " …"


def build_prompt(
    issue: str,
    subject: str,
    company: str,
    retrieved: list[tuple[float, Any]],  # (score, Chunk)
) -> str:
    """
    Assembles the user-side prompt:
      - retrieved passages (verbatim, trimmed)
      - ticket details
      - explicit JSON-only instruction
    """
    passages: list[str] = []
    for rank, (score, chunk) in enumerate(retrieved, 1):
        trimmed = _trim_chunk(chunk.text)
        passages.append(
            f"[Passage {rank} | company={chunk.company} | score={score:.2f}]\n{trimmed}"
        )

    passages_block = "\n\n".join(passages) if passages else "(no relevant passages found)"

    prompt = f"""\
--- RETRIEVED SUPPORT PASSAGES ---
{passages_block}

--- SUPPORT TICKET ---
Company : {company}
Subject : {subject}
Issue   : {issue}

--- TASK ---
Using ONLY the passages above, produce a JSON response with exactly these five \
fields: status, product_area, response, justification, request_type.
Output ONLY the JSON object. Do not add any text before or after it.
"""
    return prompt


# ---------------------------------------------------------------------------
# Ollama API call
# ---------------------------------------------------------------------------
def call_ollama(
    prompt: str,
    system: str = SYSTEM_PROMPT,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    options: dict[str, Any] | None = None,
) -> str:
    """POST /api/generate and return the response string."""
    if options is None:
        options = GENERATE_OPTIONS

    payload = json.dumps({
        "model":   model,
        "system":  system,
        "prompt":  prompt,
        "stream":  False,
        "options": options,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())
    return data.get("response", "")


# ---------------------------------------------------------------------------
# JSON extraction and validation
# ---------------------------------------------------------------------------
def _extract_json(raw: str) -> dict[str, str] | None:
    """
    Find the first complete (or repairable) JSON object in *raw*.

    Algorithm:
    1. Walk chars counting brace depth (skipping string contents).
    2. When depth hits 0, try json.loads on that slice.
    3. If we exhaust the string with depth > 0 (truncated output), try to
       close the object with the missing braces and parse again — handles
       the common LLM failure of omitting the final '}'.
    """
    start = raw.find("{")
    if start == -1:
        return None

    depth = 0
    in_str = False
    escape = False
    end_idx = -1

    for i, ch in enumerate(raw[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break

    if end_idx != -1:
        candidate = raw[start: end_idx + 1]
    else:
        # truncated: close any open strings then add missing closing braces
        candidate = raw[start:].rstrip()
        if in_str:
            candidate += '"'   # close dangling string
        candidate += "}" * depth  # close open brace(s)

    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None

    # validate required fields and allowed values
    required = {"status", "product_area", "response", "justification", "request_type"}
    if not required.issubset(obj.keys()):
        return None
    if obj.get("status") not in VALID_STATUSES:
        obj["status"] = "escalated"
    if obj.get("request_type") not in VALID_REQUEST_TYPES:
        obj["request_type"] = "product_issue"
    return obj


def parse_response(
    raw: str,
    prompt: str,
    *,
    retries: int = MAX_RETRIES,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> dict[str, str]:
    """
    Try to extract valid JSON from raw. On failure, retry (re-call Ollama)
    up to `retries` times. Return ESCALATION_FALLBACK if all attempts fail.
    """
    for attempt in range(retries + 1):
        result = _extract_json(raw)
        if result is not None:
            return result

        if attempt < retries:
            print(f"  [parse] Attempt {attempt + 1} failed — retrying …")
            # retry with an explicit reminder appended
            retry_prompt = prompt + "\n\nREMINDER: Output ONLY a valid JSON object. No other text."
            raw = call_ollama(retry_prompt, model=model, base_url=base_url)
        else:
            print(f"  [parse] All {retries + 1} attempts failed — using escalation fallback.")

    return dict(ESCALATION_FALLBACK)


# ---------------------------------------------------------------------------
# End-to-end ticket resolution
# ---------------------------------------------------------------------------
def resolve_ticket(
    issue: str,
    subject: str = "",
    company: str = "None",
    *,
    retriever=None,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    verbose: bool = True,
) -> dict[str, str]:
    """
    Full pipeline: retrieve → build prompt → call Ollama → parse JSON.
    """
    # ── Step 1: Part A — hard-escalation keyword scan (no retrieval/LLM needed) ──
    guard = pre_llm_escalation_check(issue, subject)
    if guard is not None:
        if verbose:
            print(f"\n[agent] HARD ESCALATION: {guard['justification'][:100]}")
        return validate_output(guard)

    # ── Step 2: Retrieve ───────────────────────────────────────────────────────
    if retriever is None:
        from retriever import Retriever
        retriever = Retriever()

    company_filter = None
    if company.lower() in {"hackerrank", "claude", "visa"}:
        company_filter = company.capitalize() if company.lower() != "hackerrank" else "HackerRank"

    results = retriever.query(issue + " " + subject, top_k=TOP_K, company_filter=company_filter)
    if not results:
        results = retriever.query(issue + " " + subject, top_k=TOP_K)

    if verbose:
        print(f"\n[agent] Retrieved {len(results)} chunks for: \"{issue[:60]}\"")
        for rank, (score, chunk) in enumerate(results, 1):
            print(f"  [{rank}] score={score:.3f}  {chunk.chunk_id[:80]}")

    # ── Step 3: Part B — confidence gate (low BM25 score → no relevant content) ─
    top_score = results[0][0] if results else 0.0
    gate = confidence_gate(top_score, issue)
    if gate is not None:
        if verbose:
            print(f"\n[agent] CONFIDENCE GATE: {gate['justification'][:100]}")
        return validate_output(gate)

    # ── Step 4: Call LLM ───────────────────────────────────────────────────────
    prompt = build_prompt(issue, subject, company, results)
    raw = call_ollama(prompt, model=model, base_url=base_url)

    if verbose:
        print(f"\n[agent] Raw model output ({len(raw)} chars):")
        print("  " + raw[:600].replace("\n", "\n  "))

    # ── Step 5: Part C — parse + schema validation ─────────────────────────────
    parsed = parse_response(raw, prompt, model=model, base_url=base_url)
    return validate_output(parsed)


# ---------------------------------------------------------------------------
# Entry point — health check + synthetic test ticket
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # ── 1. Health check ──────────────────────────────────────────────────────
    check_ollama_health()

    # ── 2. Synthetic test ticket ─────────────────────────────────────────────
    TEST_TICKET = {
        "issue":   "I cannot log into my HackerRank account, it says my email is not recognized",
        "subject": "Login issue",
        "company": "HackerRank",
    }

    print("\n" + "=" * 60)
    print("TEST TICKET")
    print("=" * 60)
    for k, v in TEST_TICKET.items():
        print(f"  {k:8s}: {v}")

    result = resolve_ticket(**TEST_TICKET, verbose=True)

    print("\n" + "=" * 60)
    print("AGENT OUTPUT")
    print("=" * 60)
    print(json.dumps(result, indent=2))

    # ── 3. Validate all 5 fields are present and valid ───────────────────────
    print("\n" + "=" * 60)
    print("FIELD VALIDATION")
    print("=" * 60)
    all_ok = True
    checks = {
        "status":        lambda v: v in VALID_STATUSES,
        "product_area":  lambda v: isinstance(v, str) and len(v) > 0,
        "response":      lambda v: isinstance(v, str) and len(v) > 0,
        "justification": lambda v: isinstance(v, str) and len(v) > 0,
        "request_type":  lambda v: v in VALID_REQUEST_TYPES,
    }
    for field, validator in checks.items():
        val = result.get(field)
        ok = val is not None and validator(val)
        status_str = "PASS" if ok else "FAIL"
        print(f"  {status_str}  {field:15s} = {repr(val)}")
        if not ok:
            all_ok = False

    print()
    print("All fields valid:", all_ok)
