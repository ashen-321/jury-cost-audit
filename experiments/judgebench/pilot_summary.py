"""Summarize a raw-output directory: latency, tokens, parse rate, order-averaged accuracy, swap consistency.
usage: python3 -I pilot_summary.py <data_dir> <raw_dir>"""
import json, glob, collections, statistics as st, os, sys
data_dir, raw_dir = sys.argv[1:3]
items = {}
for s in ("gpt", "claude"):
    for l in open(os.path.join(data_dir, f"{s}.jsonl"), encoding="utf-8"):
        r = json.loads(l); items[r["pair_id"]] = r
print(f"{'model':<18}{'n':>5}{'lat_med':>8}{'lat_p90':>8}{'in_avg':>7}{'out_avg':>8}{'unpars':>7}{'acc':>7}{'swap':>6}{'P(1st)':>7}{'%0/100':>7}  errors")
for p in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    tag = os.path.basename(p)[:-6]
    errs = collections.Counter(r["error"][:60] for r in rows if "error" in r)
    rs = [r for r in rows if r["task"] == "critic" and "error" not in r]
    if not rs:
        print(f"{tag:<18}{0:>5}  {dict(errs)}"); continue
    by = collections.defaultdict(dict)
    for r in rs:
        if r.get("p1") is not None: by[r["pair_id"]][r["order"]] = r["p1"]
    ok = n = cons = 0; first = []
    for pid, d in by.items():
        if len(d) < 2: continue
        pa = (d["AB"] + (100 - d["BA"])) / 2; h = items[pid]["label"] == "A>B"
        n += 1; ok += ((pa > 50) == h) if pa != 50 else 0.5
        cons += ((d["AB"] > 50) == ((100 - d["BA"]) > 50)); first += [d["AB"], d["BA"]]
    lat = sorted(r["latency"] for r in rs)
    print(f"{tag:<18}{len(rs):>5}{st.median(lat):>8.1f}{lat[int(.9*len(lat))]:>8.1f}{st.mean(r['in_tok'] for r in rs):>7.0f}"
          f"{st.mean(r['out_tok'] for r in rs):>8.0f}{sum(r.get('p1') is None for r in rs):>7}{ok/max(n,1):>7.2f}{cons/max(n,1):>6.2f}"
          f"{st.mean(first) if first else float('nan'):>7.1f}{sum(v in (0,100) for v in first)/max(len(first),1):>7.2f}  {dict(errs) if errs else ''}")
