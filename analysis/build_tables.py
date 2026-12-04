"""Build the report tables (CSV) from the repository results.

Run from the repository root:  python analysis/build_tables.py
Writes analysis/out/*.csv, which analysis/make_figures.py reads.
"""
import json, glob, numpy as np, pandas as pd
import os
R = "."
O = "analysis/out"
os.makedirs(O, exist_ok=True)
sre = lambda a, b: 2 * abs(a - b) / (a + b)
TYPE = {225: "rocksalt", 216: "zincblende", 186: "wurtzite", 111: "C11N4"}
RATIO = [2, 4, 8, 16, 25.6]
# ---------- MLIP (103 + C11N4) ----------
rows = []
for f in sorted(glob.glob(f"{R}/results/mlip/json/*.json")):
    J = json.load(open(f)); fd = J["mlip_fd"]; t = J["timings"]; o = J.get("mlip_ols") or {}
    st = o.get("stages") or []; c = o.get("conv_n")
    r = dict(name=J["name"], mp=J["mp_id"], sg=J["sg"], type=TYPE[J["sg"]], k_dft=J["kappa_ref_dft"],
             k_mfd=fd["kappa"], kxyz=fd["kappa_xyz"], n_fd=fd["n_fc3"], n_fc2=fd["n_fc2"],
             t_mfd=t["fc2_force_s"] + t["fc3_force_s"] + t["fd_fc_s"] + t["fd_bte_s"],
             t_force=t["fc2_force_s"] + t["fc3_force_s"], t_fit_fd=t["fd_fc_s"], t_bte=t["fd_bte_s"], call=t["fc3_call_s_median"])
    if st:
        k = next((i for i, s in enumerate(st) if s["n_snap"] == c), len(st) - 1); n = st[k]["n_snap"]
        base = t["fc2_force_s"] + n * t["ols_call_s_median"]
        r.update(conv=c is not None, n_ols=n, k_mols=st[k]["kappa"], sre_ols_fd=st[k]["sre_vs_mlip_fd"], n_par=o["n_params"],
                 t_ols=base + st[k]["fit_s"] + t["fd_bte_s"],
                 t_ver=base + sum(s["fit_s"] for s in st[:k + 1]) + (k + 1) * t["fd_bte_s"])
    rows.append(r)
M = pd.DataFrame(rows); B = M[M.sg != 111].copy()
B["sre_fd"] = [sre(x, y) for x, y in zip(B.k_mfd, B.k_dft)]; B["rel"] = B.k_mfd / B.k_dft - 1
B["sre_ols_dft"] = [sre(x, y) for x, y in zip(B.k_mols, B.k_dft)]
B.to_csv(f"{O}/mlip_binaries.csv", index=False)
# ---------- DFT-OLS (11) ----------
fc = pd.read_csv(f"{R}/results/dft_ols/fd_controls.csv"); lc = pd.read_csv(f"{R}/results/dft_ols/learning_curves.csv")
out = []
for _, r in fc.iterrows():
    L = lc[lc.mp_id == r.mp_id].reset_index(drop=True)
    conv = not np.isnan(r.conv_n); n = int(r.conv_n) if conv else int(L.n_snap.iloc[-1]); k = L.index[L.n_snap == n][0]
    m = B[B.mp == r.mp_id].iloc[0]
    out.append(dict(name=r["name"], mp=r.mp_id, sg=r.sg, type=TYPE[r.sg], conv=conv, n_fd=int(r.fd_disp), n_ols=n,
        k_dfd=r.kappa_ref, k_ctrl=r.kappa_fd, k_dols=L.kappa.iloc[k], sre_dols=L.sre_vs_fd.iloc[k], scf=r.scf_s_median,
        t_dfd=r.fd_disp * r.scf_s_median + r.fd_fc_s + r.bte_s,
        t_dols=n * r.scf_s_median + L.fit_s.iloc[:k + 1].sum() + (k + 1) * r.bte_s,
        k_mfd=m.k_mfd, k_mols=m.k_mols, mconv=m.conv, n_mols=m.n_ols, t_mfd=m.t_mfd, t_mver=m.t_ver,
        sre_mfd=m.sre_fd, sre_mols=m.sre_ols_dft))
D = pd.DataFrame(out); D.to_csv(f"{O}/four_way.csv", index=False)
lc.to_csv(f"{O}/dft_lc.csv", index=False)
fb = pd.read_csv(f"{R}/results/mlip/fixed_budget_50.csv"); fb = fb[fb.sg != 111]; fb.to_csv(f"{O}/fixed.csv", index=False)
c = M[M.sg == 111].iloc[0]
# ---------- summaries ----------
g = B.groupby("type")
T = pd.DataFrame(dict(n=g.size(), conv=g.conv.sum(), n_fd=g.n_fd.median(), n_ols=g.n_ols.median(), npar=g.n_par.median(),
    sre_fd_mean=g.sre_fd.mean(), sre_ols_fd_med=g.sre_ols_fd.median(), sre_ols_fd_max=g.sre_ols_fd.max(), sre_ols_dft_mean=g.sre_ols_dft.mean(),
    t_fd=g.t_mfd.median(), t_ols=g.t_ols.median(), t_ver=g.t_ver.median(),
    x_conv=(B.t_mfd / B.t_ols).groupby(B.type).median(), x_ver=(B.t_mfd / B.t_ver).groupby(B.type).median(),
    bte_share=(B.t_bte / B.t_mfd).groupby(B.type).median(), force_share=(B.t_force / B.t_mfd).groupby(B.type).median(),
    call=g.call.median()))
T = T.loc[["rocksalt", "zincblende", "wurtzite"]]; T.to_csv(f"{O}/by_type.csv")
fg = fb.groupby("sg"); FB = pd.DataFrame(dict(n=fg.size(), med=fg.sre_ols_fd.median(), w5=fg.sre_ols_fd.apply(lambda x: (x < .05).sum()),
    spd=fg.speedup.median(), tfd=fg.t_fd_s.sum() / 3600, tols=fg.t_ols_s.sum() / 3600)); FB.to_csv(f"{O}/fixed_by_type.csv")
pd.set_option("display.width", 250)
print(T.round(3).to_string()); print(FB.round(3).to_string()); print(D.round(3).to_string())
print("tot FD %.2f h OLS %.2f h VER %.2f h" % (B.t_mfd.sum() / 3600, B.t_ols.sum() / 3600, B.t_ver.sum() / 3600))
print("fixed tot", fb.t_fd_s.sum() / 3600, fb.t_ols_s.sum() / 3600)
print("C11N4", c.n_fd, c.n_fc2, c.kxyz, c.t_force / 3600, c.t_bte, c.call)
