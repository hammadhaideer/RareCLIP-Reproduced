"""Parse the authors' RareCLIP logs -> results/metrics.json and tables/summary.csv.

Each run's canonical log is results/logs/<dataset>/seed<k>/log.txt, written by the authors' test.py. Its last table has one row per
category and a 'mean' row (already x100 and rounded to 2 decimals by the authors' code). Columns map to the paper's Table 1 as:
auroc_sp=I-AUROC, f1_sp=I-F1max, ap_sp=I-AP, auroc_px=P-AUROC, f1_px=P-F1max, ap_px=P-AP, aupro=PRO.
The reproduced value is the mean over the seeds found; std is the sample standard deviation over seeds.
"""
import csv, glob, json, os, re, statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MAP = {"I-AUROC": "auroc_sp", "I-F1max": "f1_sp", "I-AP": "ap_sp", "P-AUROC": "auroc_px", "P-F1max": "f1_px", "P-AP": "ap_px", "PRO": "aupro"}


def parse(path):
    head, mean, cats = None, None, {}
    for line in open(path, errors="ignore"):
        if "| objects" in line:
            head = [c.strip() for c in line.split("|")[1:-1]]
        elif head and line.startswith("|") and not set(line.strip()) <= set("|:-"):
            cells = [c.strip() for c in line.split("|")[1:-1]]
            row = dict(zip(head, cells))
            if cells[0] == "mean":
                mean = {k: float(v) for k, v in row.items() if k != "objects"}
            else:
                cats[cells[0]] = {k: float(v) for k, v in row.items() if k != "objects"}
    return mean, cats


def main():
    runs = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "logs", "*", "seed*", "log.txt"))):
        ds, seed = p.split(os.sep)[-3], int(re.search(r"seed(\d+)", p).group(1))
        mean, cats = parse(p)
        if mean:
            runs.setdefault(ds, {})[seed] = {"mean": mean, "categories": cats}
    json.dump(runs, open(os.path.join(ROOT, "results", "metrics.json"), "w"), indent=1)
    paper = json.load(open(os.path.join(ROOT, "paper_values.json")))["zeroshot_table1"]
    rows = []
    for ds, pv in paper.items():
        seeds = runs.get(ds, {})
        for m, (p, ps) in pv.items():
            vals = [r["mean"][MAP[m]] for r in seeds.values()]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            sd = st.stdev(vals) if len(vals) > 1 else ""
            rows.append(dict(setting="0-shot", dataset=ds, metric=m, n_runs=len(vals), mine=round(mean, 2), std="" if sd == "" else round(sd, 2),
                             paper=p, paper_std=ps, diff=round(mean - p, 2)))
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    fields = ["setting", "dataset", "metric", "n_runs", "mine", "std", "paper", "paper_std", "diff"]
    with open(os.path.join(ROOT, "tables", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
