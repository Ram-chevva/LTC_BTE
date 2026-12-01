"""Fixed-budget MLIP+OLS refit from saved snapshot forces vs MLIP+FD.

Same protocol as mlip_kappa.py (FC2 from FD, FC3 by symfc, no cutoff;
C11N4 at 3.6 A). Force cost = FC2 force time + N x median FD call time.
usage: NS=50 python refit_fixed.py [MP_ID ...]   (default: all)
"""
import os
import sys
import csv
import glob
import json
import time

import numpy as np
from ase.io import read
from phonopy.interface.vasp import read_vasp
from phonopy.structure.atoms import PhonopyAtoms
from phono3py import Phono3py

HOME = os.path.expanduser("~")
PROJ = os.environ.get("PROJ", f"{HOME}/projects/LTC_BTE")
KS = f"{PROJ}/data/ksrme/data"
R = os.environ.get("MLIP_OUT", "/work/rchevva/LTC_BTE/runs/mlip/results64")
C11N4_DIR = "/work/rchevva/dft_learning/c11n4/fc3"
H, TEMP, CUT_C11N4 = 0.03, 300, 3.6
NS = [int(x) for x in os.environ.get("NS", "50").split(",")]
CSV = os.environ.get("CSV", f"{R}/fixed_budget.csv")
COLS = ["tag", "sg", "n_snap", "n_fd", "k_dft", "k_fd", "k_ols",
        "sre_ols_fd", "sre_fd_dft", "sre_ols_dft", "t_fd_s", "t_ols_s",
        "t_force_ols_s", "fit_s", "bte_s", "speedup", "k_stage_same_n"]


def mat(x):
    if x is None or isinstance(x, str):
        return x
    a = np.array(x, dtype=float)
    return a.reshape(3, 3) if a.size == 9 else np.diag(a)


def sre(a, b):
    return 2 * abs(a - b) / (a + b)


STRUCTS = read(f"{KS}/phononDB-PBE-structures.extxyz", ":")


def setup(mp):
    if mp == "C11N4":
        return (read_vasp(f"{C11N4_DIR}/POSCAR"), None, np.diag([3, 3, 2]),
                np.diag([4, 4, 2]), [17, 17, 9], "C11N4")
    a0 = next(a for a in STRUCTS if a.info["mp_id"] == mp)
    unit = PhonopyAtoms(symbols=a0.get_chemical_symbols(),
                        cell=np.array(a0.cell),
                        scaled_positions=a0.get_scaled_positions())
    return (unit, mat(a0.info.get("primitive_matrix")),
            mat(a0.info["fc3_supercell"]), mat(a0.info["fc2_supercell"]),
            [int(x) for x in np.ravel(a0.info["q_mesh"])],
            f"{a0.info['name']}_{mp}")


def kappa(ph, mesh):
    ph.mesh_numbers = mesh
    ph.init_phph_interaction(symmetrize_fc3q=False)
    ph.run_thermal_conductivity(temperatures=[TEMP], is_isotope=True,
                                boundary_mfp=1e6,
                                transport_type="MS-SMM19")
    e = ph.thermal_conductivity.get_extra_kappa_output()
    k = np.asarray(e["kappa_TOT_RTA"])[0, 0]
    return float(k[:3].mean())


def run(mp, done):
    unit, pm, fc3m, fc2m, mesh, tag = setup(mp)
    J = json.load(open(f"{R}/{tag}.json"))
    t, m = J["timings"], J["mlip_fd"]
    sfx = "_forces_ols_cut.npz" if mp == "C11N4" else "_forces_ols.npz"
    od = np.load(f"{R}/{tag}{sfx}")
    u, F = od["u"], od["F"]

    def new():
        return Phono3py(unit, supercell_matrix=fc3m,
                        phonon_supercell_matrix=fc2m, primitive_matrix=pm)

    fd = new()
    fd.generate_displacements(distance=H)
    fd.phonon_forces = np.load(f"{R}/{tag}_forces_fd.npz")["F2"]
    t_fd = t["fc2_force_s"] + t["fc3_force_s"] + t["fd_fc_s"] + t["fd_bte_s"]
    stg = {s["n_snap"]: s["kappa"]
           for s in ((J.get("mlip_ols") or {}).get("stages") or [])}
    opt = f"cutoff = {CUT_C11N4}" if mp == "C11N4" else None
    rows = []
    for n in NS:
        if (tag, n) in done:
            continue
        if n > len(u):
            print(f"{tag}: only {len(u)} snapshots, skip n={n}", flush=True)
            continue
        ph = new()
        t0 = time.time()
        ph.phonon_dataset = fd.phonon_dataset
        ph.produce_fc2(symmetrize_fc2=True)
        ph.dataset = {"displacements": u[:n], "forces": F[:n]}
        ph.produce_fc3(fc_calculator="symfc", fc_calculator_options=opt)
        tfit = time.time() - t0
        t0 = time.time()
        k = kappa(ph, mesh)
        tb = time.time() - t0
        tf = t["fc2_force_s"] + n * t["fc3_call_s_median"]
        kd, kf = J["kappa_ref_dft"], m["kappa"]
        rows.append(dict(
            tag=tag, sg=J["sg"], n_snap=n, n_fd=m["n_fc3"], k_dft=kd,
            k_fd=kf, k_ols=k, sre_ols_fd=sre(k, kf), sre_fd_dft=sre(kf, kd),
            sre_ols_dft=sre(k, kd), t_fd_s=t_fd, t_ols_s=tf + tfit + tb,
            t_force_ols_s=tf, fit_s=tfit, bte_s=tb,
            speedup=t_fd / (tf + tfit + tb), k_stage_same_n=stg.get(n)))
        r = rows[-1]
        print(f"{tag:22s} n={n:4d} | FD {kf:9.3f} OLS {k:9.3f} "
              f"SRE {r['sre_ols_fd']:.4f} | t FD {t_fd:8.1f}s "
              f"OLS {r['t_ols_s']:8.1f}s x{r['speedup']:.2f} "
              f"| stage {stg.get(n)}", flush=True)
    return rows


done = set()
if os.path.exists(CSV):
    with open(CSV) as fh:
        done = {(r["tag"], int(r["n_snap"])) for r in csv.DictReader(fh)}
if len(sys.argv) > 1:
    mps = sys.argv[1:]
else:
    js = [x for x in sorted(glob.glob(f"{R}/*.json")) if "cutoffs" not in x]
    mps = [json.load(open(x))["mp_id"] for x in js]
for mp in mps:
    try:
        rows = run(mp, done)
    except Exception as err:
        print(f"{mp}: FAILED {type(err).__name__}: {err}", flush=True)
        continue
    new_file = not os.path.exists(CSV)
    with open(CSV, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if new_file:
            w.writeheader()
        w.writerows(rows)
