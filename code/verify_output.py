import csv, sys, pathlib
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).parent.parent
OUTPUT = ROOT / "support_tickets" / "output.csv"
FULL   = ROOT / "support_tickets" / "support_tickets.csv"

with open(OUTPUT, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

with open(FULL, newline="", encoding="utf-8") as f:
    input_rows = list(csv.DictReader(f))

SUBMISSION = ["status", "product_area", "response", "justification", "request_type"]

print(f"Input rows    : {len(input_rows)}")
print(f"Output rows   : {len(rows)}")
print(f"Row count OK  : {len(rows) == len(input_rows)}")
print(f"Columns       : {list(rows[0].keys()) if rows else 'empty'}")

blanks = [(i+1, k) for i, row in enumerate(rows)
          for k in SUBMISSION if not row.get(k, "").strip()]
print(f"Blank cells   : {blanks if blanks else 'none'}")

print()
print("Status breakdown    :", dict(Counter(r["status"] for r in rows)))
print("Request type        :", dict(Counter(r["request_type"] for r in rows)))

replied   = sum(1 for r in rows if r["status"] == "replied")
escalated = sum(1 for r in rows if r["status"] == "escalated")
print(f"\nReplied={replied}  Escalated={escalated}  Total={len(rows)}")
print("Submission-ready    :", len(rows) == len(input_rows) and not blanks)
