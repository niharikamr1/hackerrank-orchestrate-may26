import sys, csv, pathlib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO   = pathlib.Path(__file__).parent.parent
SAMPLE = REPO / "support_tickets" / "sample_support_tickets.csv"
OUTPUT = REPO / "support_tickets" / "output.csv"

with open(SAMPLE, newline="", encoding="utf-8") as f:
    sample_rows = list(csv.DictReader(f))
with open(OUTPUT, newline="", encoding="utf-8") as f:
    out_rows = list(csv.DictReader(f))

EXP_STATUS = "Status"; EXP_PA = "Product Area"; EXP_RT = "Request Type"
hits_s = hits_r = hits_p = 0
n = len(sample_rows)

W = 38
print(f"{'#':>2}  {'Issue':{W}}  S {'Exp_status':9} {'Got_status':10}  R {'Exp_rt':14} {'Got_rt':14}  P {'Exp_PA':18} {'Got_PA'}")
print("-" * 145)

for i, (s, o) in enumerate(zip(sample_rows, out_rows)):
    es = s[EXP_STATUS].strip().lower()
    gs = o["status"].strip().lower()
    er = s[EXP_RT].strip().lower()
    gr = o["request_type"].strip().lower()
    ep = s[EXP_PA].strip().lower()
    gp = o["product_area"].strip().lower()

    sm = "OK" if es == gs else "!!"
    rm = "OK" if er == gr else "!!"
    pm = "OK" if ep == gp or ep in gp or gp in ep else "~~"

    if sm == "OK": hits_s += 1
    if rm == "OK": hits_r += 1
    if pm == "OK" or ep in gp or gp in ep: hits_p += 1

    issue = s["Issue"].replace("\n", " ")[:W]
    print(f"{i+1:>2}  {issue:{W}}  {sm} {es:9} {gs:10}  {rm} {er:14} {gr:14}  {pm} {ep:18} {gp[:28]}")

print("-" * 145)
print(f"Accuracy:  status={hits_s}/{n} ({100*hits_s//n}%)  request_type={hits_r}/{n} ({100*hits_r//n}%)  product_area={hits_p}/{n} ({100*hits_p//n}%)")
print()
# List mismatches
mismatches = []
for i, (s, o) in enumerate(zip(sample_rows, out_rows)):
    es = s[EXP_STATUS].strip().lower(); gs = o["status"].strip().lower()
    er = s[EXP_RT].strip().lower();    gr = o["request_type"].strip().lower()
    ep = s[EXP_PA].strip().lower();    gp = o["product_area"].strip().lower()
    if es != gs or er != gr:
        mismatches.append(i + 1)
if mismatches:
    print(f"Status/RequestType mismatches at rows: {mismatches}")
else:
    print("No status or request_type mismatches.")
