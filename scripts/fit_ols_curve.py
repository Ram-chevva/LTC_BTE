"""DFT+OLS learning curve against the reference DFT+FD (k_SRME settings: Wigner MS-SMM19, RTA, isotopes, noNAC, 300 K).
usage: python fit_ols_curve.py NAME MP_ID"""
import os, sys, time, numpy as np, pandas as pd, phono3py
PROJ = os.environ.get("PROJ", os.path.expanduser("~/projects/LTC_BTE"))
RUN = "/work/rchevva/LTC_BTE/runs/dft_ols"
name, mp = sys.argv[1], sys.argv[2]; tag = f"{name}_{mp}"
REF, D = f"{PROJ}/data/phonondb/{tag}/phono3py_params.yaml", f"{RUN}/{tag}"
sel = pd.read_csv(f"{PROJ}/results/dft_ols_selection.csv").set_index("mp_id").loc[mp]
mesh, kref = [int(x) for x in str(sel.q_mesh).split("x")], float(sel.kappa_noNAC)
st = pd.read_csv(f"{RUN}/stages.csv").set_index("dir").loc[tag]
stages = list(zip(["r2", "r4", "r8", "r16", "r25"], [int(st[c]) for c in ["r2", "r4", "r8", "r16", "r25"]]))
scf_s = float(pd.read_csv(f"{D}/timing.csv").elapsed_s.median())

def read_forces(path, nat):
    blocks, cur = [], None
    for line in open(path):
        if line.startswith("#"):
            if cur is not None: blocks.append(cur)
            cur = []
        elif line.strip(): cur.append([float(x) for x in line.split()])
    if cur: blocks.append(cur)
    return np.array([b for b in blocks if len(b) == nat])

def kappa(ph):
    ph.mesh_numbers = mesh
    ph.init_phph_interaction(symmetrize_fc3q=False)
    ph.run_thermal_conductivity(temperatures=[300], is_isotope=True, boundary_mfp=1e6, transport_type="MS-SMM19")
    return float(np.asarray(ph.thermal_conductivity.get_extra_kappa_output()["kappa_TOT_RTA"])[0, 0, :3].mean())
sre = lambda a, b: 2 * abs(a - b) / (a + b)

# FD control: reference forces through our phono3py
ph = phono3py.load(REF, produce_fc=False, is_nac=False, log_level=0)
fd_disp = sum(len(a["second_atoms"]) for a in ph.dataset["first_atoms"])
t0 = time.time(); ph.produce_fc2(symmetrize_fc2=True); ph.produce_fc3(symmetrize_fc3r=True); t_fc = time.time() - t0
t0 = time.time(); k_fd = kappa(ph); t_bte = time.time() - t0
fd = dict(name=name, mp_id=mp, sg=int(sel.sg), fd_disp=fd_disp, kappa_fd=round(k_fd, 3), kappa_ref=round(kref, 3),
          sre_fd_vs_ref=round(sre(k_fd, kref), 4), scf_s_median=round(scf_s, 1),
          fd_dft_min_est=round(fd_disp * scf_s / 60, 1), fd_fc_s=round(t_fc, 1), bte_s=round(t_bte, 1))

# OLS learning curve
dsp = phono3py.load(f"{D}/phono3py_disp_ols.yaml", produce_fc=False, log_level=0)
u = np.array(dsp.dataset["displacements"]); F = read_forces(f"{D}/forces.dat", u.shape[1])
rows, prev, conv = [], None, None
for lab, n in stages:
    if n > len(F): break
    ph = phono3py.load(REF, produce_fc=False, is_nac=False, log_level=0)
    ph.dataset = {"displacements": u[:n], "forces": F[:n]}
    t0 = time.time(); ph.produce_fc3(fc_calculator="symfc"); t_fit = time.time() - t0
    ph.produce_fc2(symmetrize_fc2=True)
    k = kappa(ph)
    d = None if prev is None else abs(k - prev) / prev
    if conv is None and d is not None and d < 0.01: conv = n
    rows.append(dict(name=name, mp_id=mp, sg=int(sel.sg), stage=lab, n_snap=n, kappa=round(k, 3),
                     rel_change=None if d is None else round(d, 4), sre_vs_fd=round(sre(k, k_fd), 4),
                     sre_vs_ref=round(sre(k, kref), 4), dft_min=round(n * scf_s / 60, 1), fit_s=round(t_fit, 1)))
    prev = k
fd.update(conv_n=conv, speedup_scf=round(fd_disp / conv, 1) if conv else None,
          kappa_ols_conv=next((r["kappa"] for r in rows if r["n_snap"] == conv), None))
for path, data in [(f"{RUN}/learning_curves.csv", rows), (f"{RUN}/fd_controls.csv", [fd])]:
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(old): old = old[old.mp_id != mp]
    pd.concat([old, pd.DataFrame(data)]).to_csv(path, index=False)
print(pd.DataFrame(rows).to_string(index=False))
print(f"FD control {k_fd:.3f} (ref {kref:.3f}) | FD {fd_disp} SCFs ~{fd['fd_dft_min_est']} min | OLS converged at n={conv} -> {fd['speedup_scf']}x fewer SCFs\n")
