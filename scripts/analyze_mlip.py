import json, glob, pandas as pd
R = "/work/rchevva/LTC_BTE/runs/mlip/results64"
rows = []
for f in [x for x in glob.glob(f"{R}/*.json") if "cutoffs" not in x]:
    d = json.load(open(f))
    o, fd, t = d["mlip_ols"], d["mlip_fd"], d["timings"]
    if d["mp_id"] == "C11N4" or not o or "stages" not in o:
        continue
    st, cv = o["stages"], o["conv_n"]
    k = next((i for i, s in enumerate(st) if s["n_snap"] == cv), len(st) - 1)
    n = st[k]["n_snap"]
    fdc = (t["fc2_force_s"] + t["fc3_force_s"]
           + t["fd_fc_s"] + t["fd_bte_s"]) / 60
    base = t["fc2_force_s"] + n * t["ols_call_s_median"]
    ols = (base + st[k]["fit_s"] + st[k]["bte_s"]) / 60
    ver = (base + sum(s["fit_s"] + s["bte_s"] for s in st[:k + 1])) / 60
    rows.append(dict(sg=d["sg"], err=100 * (fd["kappa"] /
                d["kappa_ref_dft"] - 1), conv=cv is not None,
                calls_x=fd["n_fc3"] / n, fd=fdc, ols=ols, ver=ver,
                bte=t["fd_bte_s"] / 60 / fdc))
df = pd.DataFrame(rows)
e = df.err.abs()
print(f"64-core results: {len(df)} structures")
print(f"MLIP+FD vs DFT: mean |err| {e.mean():.1f}%, median "
      f"{e.median():.1f}%, <=10%: {(e <= 10).sum()}, "
      f"<=20%: {(e <= 20).sum()}, underestimates: {(df.err < 0).sum()}")
g = df.groupby("sg")
print(pd.DataFrame(dict(
    n=g.size(), converged=g.conv.sum(),
    calls_x=g.calls_x.median(), fd_min=g.fd.median(),
    ols_min=g.ols.median(), ols_verified_min=g.ver.median(),
    x_conv=(df.fd / df.ols).groupby(df.sg).median(),
    x_verified=(df.fd / df.ver).groupby(df.sg).median(),
    bte_share_fd=g.bte.median())).round(2))
print("totals (h):", (df[["fd", "ols", "ver"]].sum() / 60).round(2)
      .to_dict())
c = json.load(open(f"{R}/C11N4.json"))
t = c["timings"]
print(f"C11N4: FD disps {c['mlip_fd']['n_fc3']} | kappa xyz "
      f"{[round(x, 1) for x in c['mlip_fd']['kappa_xyz']]} | FD forces "
      f"{(t['fc2_force_s'] + t['fc3_force_s']) / 3600:.2f} h, call "
      f"{t['fc3_call_s_median']:.2f} s, BTE {t['fd_bte_s']:.0f} s")
print("C11N4 OLS:", c["mlip_ols"])
