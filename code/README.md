# HackerRank Orchestrate — Support Triage Agent

Terminal-based multi-domain support ticket triage agent for HackerRank, Claude, and Visa.
Reads `support_tickets/support_tickets.csv`, routes every ticket through a five-step safety
and retrieval pipeline, and writes `support_tickets/output.csv`.

---

## Architecture

```
support_tickets.csv
        |
        | (issue, subject, company)
        v
+-----------------------------------------------+
| Layer 1 — Pre-LLM Keyword Scan  (validator.py)|
|   13 word-boundary regex patterns             |
|   Catches: fraud, lawsuit, hacked,            |
|   identity theft, prompt injection            |
+--------------------+--------------------------+
     match -> ESCALATED  |  no match
                         v
+-----------------------------------------------+
| BM25 Retrieval          (retriever.py)        |
|   1705 chunks from 774 corpus files           |
|   Company-filtered when company is known      |
|   Falls back to all-corpus if filter empty    |
+--------------------+--------------------------+
                         | top-5 scored passages
                         v
+-----------------------------------------------+
| Layer 2 — BM25 Confidence Gate  (validator.py)|
|   top_score < MIN_BM25_SCORE -> ESCALATED     |
|   Prevents hallucination when corpus has      |
|   no relevant content for this ticket         |
+--------------------+--------------------------+
   low score -> ESCALATED  |  score OK
                           v
+-----------------------------------------------+
| Ollama LLM Call           (agent.py)          |
|   llama3.2:3b, temperature=0, seed=42         |
|   System prompt forbids answering outside     |
|   retrieved passages                          |
|   Passages injected verbatim into prompt      |
|   Brace-balancing JSON repair on truncation   |
|   Up to 2 retries on JSON parse failure       |
+--------------------+--------------------------+
                           | raw JSON string
                           v
+-----------------------------------------------+
| Layer 3 — Schema Validation     (validator.py)|
|   Enforces status in {replied, escalated}     |
|   Enforces request_type in allowed set        |
|   Fills empty fields with safe defaults       |
|   Forces escalation when response is empty    |
+--------------------+--------------------------+
                           |
                           v
                   output.csv
         (status | product_area | response
          justification | request_type)
```

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.11 or newer |
| Ollama | Latest ([ollama.com/download](https://ollama.com/download)) |
| Model | llama3.2:3b (pulled via `ollama pull llama3.2:3b`) |
| RAM | >= 4 GB free (llama3.2:3b needs ~2.2 GB) |

---

## Setup

```bash
# 1. Clone / enter the repo
git clone <repo-url>
cd hackerrank-orchestrate-may26

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download NLTK stopword data (one-time)
python -c "import nltk; nltk.download('stopwords', quiet=True)"

# 4. Copy the env template and edit if needed
cp .env.example .env

# 5. Pull the LLM (one-time, ~2 GB download)
ollama pull llama3.2:3b
```

---

## Running the agent

All commands are run from the **repo root**.

```bash
# Full run — reads support_tickets/support_tickets.csv
python code/main.py

# Sample run — reads support_tickets/sample_support_tickets.csv
python code/main.py --sample

# Custom input/output paths
python code/main.py --input path/to/tickets.csv --output path/to/out.csv

# Verbose mode — prints retrieved passages and raw LLM output per ticket
python code/main.py --verbose

# Add a delay between tickets (useful for shared hardware)
python code/main.py --delay 1.0
```

---

## CLI flags

| Flag | Default | Description |
|---|---|---|
| `--input PATH` | `support_tickets/support_tickets.csv` | Input CSV path |
| `--output PATH` | `support_tickets/output.csv` | Output CSV path |
| `--sample` | off | Use `sample_support_tickets.csv` as input |
| `--verbose` | off | Print retrieval results and raw LLM output per ticket |
| `--delay SECONDS` | `0.0` | Sleep between tickets (local model, no rate limit needed) |

---

## How hallucination is prevented

The agent uses four independent layers that stop hallucination at different stages:

| Layer | Where | Mechanism |
|---|---|---|
| **1. Keyword scan** | Before retrieval | 13 word-boundary regex patterns force-escalate sensitive tickets (fraud, lawsuit, hacked, identity theft, prompt injection) before any LLM call |
| **2. BM25 confidence gate** | After retrieval | If the top BM25 score is below `MIN_BM25_SCORE`, the ticket is escalated without an LLM call — the corpus has nothing relevant, so any answer would be fabricated |
| **3. Strict system prompt** | Inside LLM call | The system prompt explicitly forbids the model from adding facts, policies, or steps not present in the retrieved passages; instructs it to escalate when unsure |
| **4. Schema validation** | After LLM response | Invalid enum values are coerced to safe defaults; empty responses trigger automatic escalation |

---

## How escalation works

A ticket is escalated (status = `escalated`) when **any** of the following is true:

1. **Keyword scan** — issue or subject contains a hard-escalation phrase (fraud, identity theft, prompt injection attempt, etc.)
2. **Confidence gate** — BM25 top-1 score < `MIN_BM25_SCORE` (default 0.5) — corpus has no relevant content
3. **LLM decision** — the model determines the retrieved passages are insufficient or the issue is high-risk/out-of-scope
4. **Parse failure** — after 2 retries the JSON cannot be parsed; the safe escalation fallback is returned
5. **Empty response** — schema validation detects an empty `response` field and forces escalation

Escalated tickets get a safe user-facing message and a `justification` explaining why, so a human agent has full context.

---

## Output format

`output.csv` contains one row per input ticket with these columns:

| Column | Allowed values | Description |
|---|---|---|
| `issue` | (input) | Original ticket body |
| `subject` | (input) | Ticket subject line |
| `company` | (input) | HackerRank / Claude / Visa / None |
| `status` | `replied` \| `escalated` | Whether the agent answered or deferred |
| `product_area` | string | Most relevant support category |
| `response` | string | User-facing answer grounded in corpus |
| `justification` | string | Concise decision rationale |
| `request_type` | `product_issue` \| `feature_request` \| `bug` \| `invalid` | Best-fit classification |

---

## Environment variable reference

All variables can be set in `.env` (copy from `.env.example`) or exported before running.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Model name (must be pulled) |
| `TOP_K` | `5` | Number of passages injected into the prompt |
| `MAX_CHUNK_WORDS` | `150` | Max words per injected passage |
| `MIN_BM25_SCORE` | `0.5` | BM25 confidence gate threshold |
| `CHUNK_SIZE` | `400` | Words per corpus chunk |
| `CHUNK_OVERLAP` | `80` | Overlap words between adjacent chunks |
| `MAX_RETRIES` | `2` | JSON parse retries before fallback |
| `NUM_PREDICT` | `512` | Max tokens the model generates |
| `NUM_CTX` | `4096` | Context window size |

---

## Module overview

| File | Role |
|---|---|
| `config.py` | Central configuration; reads all env vars with defaults |
| `corpus.py` | Walks `data/`, cleans and chunks every `.md/.txt/.html/.json` file |
| `retriever.py` | BM25Okapi index; tokenizes with NLTK stopwords; company-filtered queries |
| `validator.py` | Three-layer safety filter (keyword scan, confidence gate, schema validation) |
| `agent.py` | Ollama health check, prompt construction, LLM call, JSON repair, retry logic |
| `main.py` | CLI entry point; orchestrates the full pipeline; writes output.csv |
