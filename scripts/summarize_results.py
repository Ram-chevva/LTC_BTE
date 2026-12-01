"""Collect the per-compound MLIP results into one CSV.

usage: python scripts/summarize_results.py [json_dir] [out_csv]
"""
import csv
import glob
import json
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "results/mlip/json"
out = sys.argv[2] if len(sys.argv) > 2 else "results/mlip/mlip_summary.csv"
rows = []
for f in sorted(glob.glob(f"{src}/*.json")):
    J = json.load(open(f))
    fd, t = J["mlip_fd"], J["timings"]
    o = J.get("mlip_ols") or {}
    st = o.get("stages") or []
    c = o.get("conv_n")
    s = next((x for x in st if x["n_snap"] == c), st[-1] if st else None)
    rows.append(dict(
        name=J["name"], mp_id=J["mp_id"], sg=J["sg"],
        kappa_dft=J["kappa_ref_dft"], kappa_mlip_fd=fd["kappa"],
        sre_mlip_fd_vs_dft=fd["sre_vs_dft"], n_fd=fd["n_fc3"],
        ols_converged=c is not None,
        n_ols=s["n_snap"] if s else "",
        kappa_mlip_ols=s["kappa"] if s else "",
        sre_ols_vs_mlip_fd=s["sre_vs_mlip_fd"] if s else "",
        mlip_fd_time_s=t["fc2_force_s"] + t["fc3_force_s"] + t["fd_fc_s"] + t["fd_bte_s"]))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows ->", out)
