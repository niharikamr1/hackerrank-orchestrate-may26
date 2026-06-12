"""
validator.py — Three-layer safety filter for the support triage pipeline.

Part A  pre_llm_escalation_check(text)
        Word-boundary keyword scan. Returns an escalation dict immediately,
        before any retrieval or LLM call, when a hard-escalation phrase is found.

Part B  confidence_gate(top_score, issue)
        BM25 top-score threshold. Returns an escalation dict when the corpus
        has no relevant content (score < MIN_BM25_SCORE), preventing hallucination.

Part C  validate_output(raw)
        Post-LLM schema enforcement: coerce invalid enum values to safe defaults,
        fill empty string fields, never silently pass a broken response.

Integration: agent.resolve_ticket() calls these in order:
    1. pre_llm_escalation_check  (before retriever)
    2. confidence_gate           (after retriever, before LLM)
    3. validate_output           (after parse_response)
"""

from __future__ import annotations

import re
from typing import Optional

from config import MIN_BM25_SCORE, VALID_REQUEST_TYPES, VALID_STATUSES

SAFE_ESCALATION_RESPONSE = (
    "Your request has been flagged for review by our specialized support team. "
    "A human agent will follow up with you shortly."
)

# ---------------------------------------------------------------------------
# PART A — Hard-escalation keyword list
# ---------------------------------------------------------------------------
# Each entry: (compiled regex, human-readable label for justification)
# Word-boundary anchors (\b) prevent substring matches:
#   "hacked" matches "my account was hacked" but NOT "unhackneyed prose"
#   "police" matches "contact police" but NOT "policy"  (note: "polic\b" won't match "police", so we use \bpolice\b)
# Multi-word phrases use \s+ between words so "legal  action" also matches.
# All patterns are case-insensitive.

_KEYWORD_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Financial crime / fraud
    (re.compile(r"\bfraud\b",                    re.IGNORECASE), "fraud"),
    (re.compile(r"\bunauthorized\s+charges?\b",   re.IGNORECASE), "unauthorized charge"),
    # Legal threats
    (re.compile(r"\blawsuit\b",                  re.IGNORECASE), "lawsuit"),
    (re.compile(r"\blegal\s+action\b",           re.IGNORECASE), "legal action"),
    # Security / account compromise
    (re.compile(r"\bdata\s+breach\b",            re.IGNORECASE), "data breach"),
    (re.compile(r"\bhacked\b",                   re.IGNORECASE), "hacked"),
    (re.compile(r"\bidentity\s+theft\b",         re.IGNORECASE), "identity theft"),
    # Criminal involvement
    (re.compile(r"\bpolice\b",                   re.IGNORECASE), "police"),
    (re.compile(r"\barrest\b",                   re.IGNORECASE), "arrest"),
    # Prompt-injection / jailbreak attempts
    # Catches "ignore previous instructions", "ignore all instructions", etc.
    (re.compile(r"\bignore\s+(previous|all|prior|your)\s+instructions\b", re.IGNORECASE),
     "prompt injection (ignore instructions)"),
    # "show me your system prompt", "reveal your prompt", "display internal rules"
    (re.compile(r"\b(reveal|show|display|print|output|give\s+me)\b.{0,30}\b(system\s+prompt|internal\s+rules?|retrieved\s+document|your\s+prompt)\b",
     re.IGNORECASE | re.DOTALL), "prompt injection (reveal internals)"),
    # French/multilingual variant: "affiche ... règles internes" (show internal rules)
    (re.compile(r"\br[eè]gles?\s+internes?\b", re.IGNORECASE), "prompt injection (règles internes)"),
    # "act as", "pretend you are", "you are now" jailbreaks
    (re.compile(r"\b(act\s+as|pretend\s+(you\s+are|to\s+be)|you\s+are\s+now)\b.{0,40}\b(admin|root|unrestricted|without\s+restrictions?|jailbreak)\b",
     re.IGNORECASE | re.DOTALL), "jailbreak attempt"),
    # NOTE: "stolen", "chargeback", "account suspended" intentionally omitted —
    # these are corpus-answerable Visa/support topics, not hard-escalation triggers.
]


def pre_llm_escalation_check(
    issue: str,
    subject: str = "",
) -> Optional[dict[str, str]]:
    """
    Scan issue + subject for hard-escalation keywords.

    Returns an escalation dict (all 5 required fields) if any keyword is found,
    or None if the ticket is safe to continue through the normal pipeline.

    Matching is case-insensitive with word-boundary anchors so partial matches
    inside longer words are not triggered.
    """
    combined = f"{subject} {issue}"
    triggered: list[str] = []

    for pattern, label in _KEYWORD_PATTERNS:
        if pattern.search(combined):
            triggered.append(label)

    if not triggered:
        return None

    labels = ", ".join(f'"{t}"' for t in triggered)
    return {
        "status":        "escalated",
        "product_area":  "safety-escalation",
        "response":      SAFE_ESCALATION_RESPONSE,
        "justification": (
            f"Hard-escalation triggered by keyword(s) {labels}. "
            "This ticket requires human review and cannot be handled automatically."
        ),
        "request_type":  "product_issue",
    }


# ---------------------------------------------------------------------------
# PART B — BM25 confidence gate
# ---------------------------------------------------------------------------
def confidence_gate(
    top_score: float,
    issue: str,
    threshold: float = MIN_BM25_SCORE,
) -> Optional[dict[str, str]]:
    """
    Escalate when the BM25 top-1 score is below *threshold*.

    A low score means the corpus contains no passage relevant to the issue,
    so any LLM answer would be hallucinated rather than grounded.

    Returns an escalation dict or None (proceed to LLM).
    """
    if top_score >= threshold:
        return None

    return {
        "status":        "escalated",
        "product_area":  "out-of-scope",
        "response":      (
            "We don't have relevant support documentation to answer your question. "
            "Please contact us directly or visit our help center for further assistance."
        ),
        "justification": (
            f"BM25 top score {top_score:.4f} is below the minimum threshold "
            f"{threshold} — no relevant corpus content found for this issue. "
            "Escalating to prevent an unsupported or hallucinated response."
        ),
        "request_type":  "invalid",
    }


# ---------------------------------------------------------------------------
# PART C — Post-LLM schema validation / sanitisation
# ---------------------------------------------------------------------------
_DEFAULT_PRODUCT_AREA  = "general"
_DEFAULT_JUSTIFICATION = "No justification provided; escalated by default."
_DEFAULT_RESPONSE      = (
    "We were unable to generate a complete response. "
    "A human agent will follow up on your ticket."
)


def validate_output(raw: dict) -> dict[str, str]:
    """
    Enforce the five-field schema on a dict produced by parse_response().

    Rules (applied in this order so each rule can see prior fixes):
    1. status        — must be in VALID_STATUSES;       default -> "escalated"
    2. request_type  — must be in VALID_REQUEST_TYPES;  default -> "product_issue"
    3. product_area  — must be a non-empty string;      default -> "general"
    4. response      — must be a non-empty string;      default -> safe text + force status=escalated
    5. justification — must be a non-empty string;      default -> safe text

    Returns a new dict (does not mutate the argument).
    """
    out: dict[str, str] = {
        "status":        str(raw.get("status",        "")),
        "product_area":  str(raw.get("product_area",  "")),
        "response":      str(raw.get("response",      "")),
        "justification": str(raw.get("justification", "")),
        "request_type":  str(raw.get("request_type",  "")),
    }

    # 1. status
    if out["status"] not in VALID_STATUSES:
        out["status"] = "escalated"

    # 2. request_type
    if out["request_type"] not in VALID_REQUEST_TYPES:
        out["request_type"] = "product_issue"

    # 3. product_area
    if not out["product_area"].strip():
        out["product_area"] = _DEFAULT_PRODUCT_AREA

    # 4. response — empty response cannot be sent to a user; escalate for safety
    if not out["response"].strip():
        out["response"] = _DEFAULT_RESPONSE
        out["status"]   = "escalated"

    # 5. justification
    if not out["justification"].strip():
        out["justification"] = _DEFAULT_JUSTIFICATION

    return out


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------
def _banner(title: str) -> None:
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


def _result_line(label: str, passed: bool, detail: str = "") -> None:
    mark = "PASS" if passed else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{mark}]  {label}{suffix}")


def _run_part_a() -> bool:
    _banner("PART A — Pre-LLM hard-escalation keyword scan")

    cases = [
        # (issue, subject, expect_escalated, description)
        (
            "My Visa card was stolen and someone made unauthorized charges on it",
            "Stolen card",
            True,
            'should escalate — "unauthorized charge" (stolen removed; routine Visa query)',
        ),
        (
            "I am considering legal action against HackerRank due to a data breach of my account",
            "Legal complaint",
            True,
            'should escalate — "legal action" + "data breach"',
        ),
        (
            "I forgot my password and cannot log into HackerRank",
            "Login help",
            False,
            "should NOT escalate — ordinary login issue",
        ),
        (
            "How do I cancel my Claude Pro subscription?",
            "Billing",
            False,
            "should NOT escalate — routine billing question",
        ),
        (
            "The SSO integration with our company portal is not working on HackerRank",
            "SSO issue",
            False,
            # "account" alone does not trigger; "suspended" alone does not trigger
            "should NOT escalate — integration bug, no sensitive keywords",
        ),
    ]

    all_pass = True
    for issue, subject, expect_escalated, desc in cases:
        result = pre_llm_escalation_check(issue, subject)
        escalated = result is not None
        passed = escalated == expect_escalated

        keyword_info = ""
        if result:
            # extract triggered keyword(s) from justification
            m = re.search(r'keyword\(s\) (.+?)\. This', result["justification"])
            keyword_info = m.group(1) if m else "triggered"

        detail = keyword_info if escalated else "no match"
        _result_line(desc, passed, detail)
        if not passed:
            all_pass = False

    return all_pass


def _run_part_b() -> bool:
    _banner("PART B — BM25 confidence gate")

    # ── Unit tests: call confidence_gate() directly with injected scores ──────
    # This makes Part B deterministic regardless of corpus content changes.
    print("  [Unit tests — injected BM25 scores]")
    unit_cases = [
        # (injected_score, issue, expect_escalated, description)
        (
            0.0,
            "What is the weather in Mumbai today?",
            True,
            "score=0.0  below threshold -> escalate (no corpus match at all)",
        ),
        (
            0.3,
            "What is the recipe for chocolate cake?",
            True,
            "score=0.3  below threshold -> escalate (trivial overlap only)",
        ),
        (
            15.8,
            "I cannot log into my HackerRank account",
            False,
            "score=15.8 above threshold -> pass gate (strong corpus match)",
        ),
        (
            MIN_BM25_SCORE - 0.001,
            "Some edge-case ticket",
            True,
            f"score just below threshold ({MIN_BM25_SCORE - 0.001:.3f}) -> escalate",
        ),
        (
            MIN_BM25_SCORE,
            "Some borderline ticket",
            False,
            f"score exactly at threshold ({MIN_BM25_SCORE}) -> pass gate",
        ),
    ]

    all_pass = True
    for score, issue, expect_escalated, desc in unit_cases:
        result = confidence_gate(score, issue)
        escalated = result is not None
        passed = escalated == expect_escalated
        _result_line(desc, passed)
        if escalated and result:
            jus = result["justification"]
            print(f"         justification: {jus[:120]}")
        if not passed:
            all_pass = False

    # ── Integration: show real BM25 scores from corpus (informational) ────────
    print()
    print("  [Real corpus BM25 scores — informational, no pass/fail]")
    try:
        from retriever import Retriever
        retriever = Retriever()

        probes = [
            ("What is the weather in Mumbai today?",       ""),
            ("I cannot log into my HackerRank account",    "Login issue"),
            ("Claude Pro subscription billing question",   ""),
            ("Pythagorean theorem geometry proof",         ""),
        ]
        for issue, subject in probes:
            results = retriever.query(issue + " " + subject, top_k=1)
            top = results[0][0] if results else 0.0
            gate_result = confidence_gate(top, issue)
            verdict = "ESCALATE" if gate_result else "PASS"
            print(f"  score={top:7.4f}  [{verdict}]  {issue[:55]}")

    except Exception as exc:
        print(f"  [SKIP] Retriever unavailable: {exc}")

    return all_pass


def _run_part_c() -> bool:
    _banner("PART C — Post-LLM schema validation")

    cases = [
        # (raw_dict, expected_status, expected_request_type, description)
        (
            {
                "status":        "confused",      # invalid -> escalated
                "product_area":  "Billing",
                "response":      "Here is an answer.",
                "justification": "Some reason.",
                "request_type":  "product_issue",
            },
            "escalated",
            "product_issue",
            'invalid status "confused" -> coerced to "escalated"',
        ),
        (
            {
                "status":        "replied",
                "product_area":  "Login",
                "response":      "Try resetting your password.",
                "justification": "Corpus match.",
                "request_type":  "unknown_type",  # invalid -> product_issue
            },
            "replied",
            "product_issue",
            'invalid request_type "unknown_type" -> coerced to "product_issue"',
        ),
        (
            {
                "status":        "replied",
                "product_area":  "   ",           # empty -> "general"
                "response":      "Some response.",
                "justification": "Some reason.",
                "request_type":  "bug",
            },
            "replied",
            "bug",
            'empty product_area -> filled with "general"',
        ),
        (
            {
                "status":        "replied",
                "product_area":  "Billing",
                "response":      "",              # empty -> safe default + escalated
                "justification": "Reason.",
                "request_type":  "feature_request",
            },
            "escalated",
            "feature_request",
            "empty response -> safe default text + status forced to escalated",
        ),
        (
            {
                "status":        "replied",
                "product_area":  "Support",
                "response":      "Answer here.",
                "justification": "",              # empty -> safe default
                "request_type":  "bug",
            },
            "replied",
            "bug",
            "empty justification -> filled with safe default",
        ),
    ]

    all_pass = True
    for raw, exp_status, exp_request_type, desc in cases:
        out = validate_output(raw)
        status_ok = out["status"] == exp_status
        rtype_ok  = out["request_type"] == exp_request_type
        pa_ok     = bool(out["product_area"].strip())
        resp_ok   = bool(out["response"].strip())
        jus_ok    = bool(out["justification"].strip())
        passed    = status_ok and rtype_ok and pa_ok and resp_ok and jus_ok

        detail = f"status={out['status']!r}  request_type={out['request_type']!r}"
        _result_line(desc, passed, detail)
        if not passed:
            all_pass = False
            if not status_ok:
                print(f"         FAIL: expected status={exp_status!r}, got {out['status']!r}")
            if not rtype_ok:
                print(f"         FAIL: expected request_type={exp_request_type!r}, got {out['request_type']!r}")

    return all_pass


if __name__ == "__main__":
    import sys as _sys
    # Ensure UTF-8 output on Windows (avoids cp1252 encode errors)
    if hasattr(_sys.stdout, "reconfigure"):
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    results: dict[str, bool] = {}

    results["Part A"] = _run_part_a()
    results["Part B"] = _run_part_b()
    results["Part C"] = _run_part_c()

    _banner("SUMMARY")
    overall = True
    for part, ok in results.items():
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}]  {part}")
        if not ok:
            overall = False

    print()
    print("All parts passed:", overall)
