"""MLIP (NequIP-OAM-L) + FD and + OLS kappa, one protocol for all.

DFT-relaxed cell (no MLIP relax), per-structure supercells / q-mesh,
0.03 A displacements, residual forces removed, Wigner MS-SMM19, RTA,
isotopes, noNAC, 300 K. FC2 from FD; OLS replaces FC3 (symfc, no
cutoff, snapshot stages at 2/4/8/16/25.6 equations per parameter).

usage: python mlip_kappa.py MP_ID      (or C11N4)
"""
import os
import sys
import json
import math
import time
import gzip

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.io import read
from phonopy.interface.vasp import read_vasp
from phonopy.structure.atoms import PhonopyAtoms
from phono3py import Phono3py
from symfc import Symfc
from symfc.utils.utils import SymfcAtoms
from nequip.integrations.ase import NequIPCalculator

HOME = os.path.expanduser("~")
PROJ = os.environ.get("PROJ", f"{HOME}/projects/LTC_BTE")
KS = f"{PROJ}/data/ksrme/data"
WORK = "/work/rchevva/LTC_BTE"
OUT = os.environ.get("MLIP_OUT", f"{WORK}/runs/mlip/results")
MODEL = f"{WORK}/mlip/LTC_share/model/NequIP-OAM-L-0.1.nequip.zip"
C11N4_DIR = "/work/rchevva/dft_learning/c11n4/fc3"
H = 0.03
SEED = 585
RATIOS = [2, 4, 8, 16, 162000 / 6336]
LABELS = ["r2", "r4", "r8", "r16", "r25"]
TEMP = 300

mp = sys.argv[1]
nthr = int(os.environ.get("OMP_NUM_THREADS", os.cpu_count()))
torch.set_num_threads(nthr)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def mat(x):
    if x is None or isinstance(x, str):
        return x
    a = np.array(x, dtype=float)
    return a.reshape(3, 3) if a.size == 9 else np.diag(a)


def sre(a, b):
    return 2 * abs(a - b) / (a + b)

# ---------------- structure and settings ----------------
if mp == "C11N4":
    name, sg = "C11N4", 111
    unit = read_vasp(f"{C11N4_DIR}/POSCAR")
    pm = None
    fc3m, fc2m = np.diag([3, 3, 2]), np.diag([4, 4, 2])
    mesh = [17, 17, 9]
    kref = float("nan")
else:
    structs = read(f"{KS}/phononDB-PBE-structures.extxyz", ":")
    a0 = next(a for a in structs if a.info["mp_id"] == mp)
    name = a0.info["name"]
    sg = int(a0.info["symm.no"])
    pm = mat(a0.info.get("primitive_matrix"))
    fc2m = mat(a0.info["fc2_supercell"])
    fc3m = mat(a0.info["fc3_supercell"])
    mesh = [int(x) for x in np.ravel(a0.info["q_mesh"])]
    with gzip.open(f"{KS}/kappas_phononDB_PBE_noNAC.json.gz", "rt") as f:
        ref = pd.DataFrame(json.load(f))
    row = ref[ref.mp_id == mp].kappa_TOT_ave.iloc[0]
    kref = float(np.ravel(np.array(row, dtype=float))[0])
    unit = PhonopyAtoms(symbols=a0.get_chemical_symbols(),
                        cell=np.array(a0.cell),
                        scaled_positions=a0.get_scaled_positions())
tag = name if mp == "C11N4" else f"{name}_{mp}"


def new_ph3():
    return Phono3py(unit, supercell_matrix=fc3m,
                    phonon_supercell_matrix=fc2m, primitive_matrix=pm)


def save(res):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{tag}.json", "w") as fh:
        json.dump(res, fh, indent=1)


# ---------------- model ----------------
tm = {}
t0 = time.time()
calc = NequIPCalculator._from_saved_model(
    model_path=MODEL, device=dev, chemical_species_to_atom_type_map=True)
tm["model_load_s"] = time.time() - t0


def to_atoms(c):
    a = Atoms(symbols=c.symbols, cell=c.cell,
              scaled_positions=c.scaled_positions, pbc=True)
    a.calc = calc
    return a


def forces(cells, ideal):
    """Forces minus residual forces of the undisplaced supercell."""
    f0 = to_atoms(ideal).get_forces().copy()
    out, dt = [], []
    for c in cells:
        a = to_atoms(c)
        t1 = time.perf_counter()
        out.append(a.get_forces() - f0)
        dt.append(time.perf_counter() - t1)
    return np.array(out), np.array(dt), float(np.abs(f0).max())


def kappa(ph):
    ph.mesh_numbers = mesh
    ph.init_phph_interaction(symmetrize_fc3q=False)
    ph.run_thermal_conductivity(temperatures=[TEMP], is_isotope=True,
                                boundary_mfp=1e6,
                                transport_type="MS-SMM19")
    e = ph.thermal_conductivity.get_extra_kappa_output()
    k = np.asarray(e["kappa_TOT_RTA"])[0, 0]
    kc = np.asarray(e["kappa_C"])[0, 0, :3].mean()
    return float(k[:3].mean()), float(kc), [float(x) for x in k[:3]]

# ---------------- MLIP + FD ----------------
fd = new_ph3()
fd.generate_displacements(distance=H)
F2, dt2, r2 = forces(fd.phonon_supercells_with_displacements,
                     fd.phonon_supercell)
F3, dt3, r3 = forces(fd.supercells_with_displacements, fd.supercell)
fd.phonon_forces = F2
fd.forces = F3
t0 = time.time()
fd.produce_fc2(symmetrize_fc2=True)
fd.produce_fc3(symmetrize_fc3r=True)
tm["fd_fc_s"] = time.time() - t0
t0 = time.time()
k_fd, kc_fd, kxyz_fd = kappa(fd)
tm["fd_bte_s"] = time.time() - t0
tm["fc2_force_s"] = float(dt2.sum())
tm["fc3_force_s"] = float(dt3.sum())
tm["fc3_call_s_median"] = float(np.median(dt3))
sc = fd.supercell
res = dict(name=name, mp_id=mp, sg=sg, device=dev,
           threads=torch.get_num_threads(),
           natoms_sc3=len(sc), natoms_sc2=len(fd.phonon_supercell),
           kappa_ref_dft=kref,
           mlip_fd=dict(n_fc2=len(F2), n_fc3=len(F3), kappa=k_fd,
                        kappa_xyz=kxyz_fd, kappa_C=kc_fd,
                        sre_vs_dft=sre(k_fd, kref),
                        residual_max_eV_A=max(r2, r3)),
           mlip_ols=None, timings=tm)
save(res)
np.savez_compressed(f"{OUT}/{tag}_forces_fd.npz", F2=F2, F3=F3)
print(f"{tag} sg{sg} | DFT ref {kref:.3f} | MLIP+FD {k_fd:.3f}"
      f" | FD disps {len(F3)} | residual {max(r2, r3):.1e}", flush=True)

# ---------------- MLIP + OLS ----------------
try:
    sym = SymfcAtoms(numbers=sc.numbers, cell=sc.cell,
                     scaled_positions=sc.scaled_positions)
    sf = Symfc(sym, cutoff=None, use_mkl=False, log_level=0)
    sf.compute_basis_set(orders=[2, 3])
    npar = int(sf.basis_set[2].basis_set.shape[1]
               + sf.basis_set[3].basis_set.shape[1])
    ns = [math.ceil(r * npar / (3 * len(sc))) for r in RATIOS]
    ols = new_ph3()
    ols.generate_displacements(distance=H, number_of_snapshots=ns[-1],
                               random_seed=SEED)
    u = np.array(ols.dataset["displacements"])
    Fo, dto, _ = forces(ols.supercells_with_displacements, ols.supercell)
    tm["ols_force_s"] = float(dto.sum())
    tm["ols_call_s_median"] = float(np.median(dto))
    np.savez_compressed(f"{OUT}/{tag}_forces_ols.npz", u=u, F=Fo)
    stages, prev, conv = [], None, None
    for lab, n in zip(LABELS, ns):
        ph = new_ph3()
        ph.phonon_dataset = fd.phonon_dataset
        ph.produce_fc2(symmetrize_fc2=True)
        ph.dataset = {"displacements": u[:n], "forces": Fo[:n]}
        t0 = time.time()
        ph.produce_fc3(fc_calculator="symfc")
        tfit = time.time() - t0
        t0 = time.time()
        k, kc, kxyz = kappa(ph)
        tb = time.time() - t0
        d = None if prev is None else abs(k - prev) / prev
        if conv is None and d is not None and d < 0.01:
            conv = n
        stages.append(dict(stage=lab, n_snap=n, kappa=k, kappa_xyz=kxyz,
                           kappa_C=kc, rel_change=d,
                           sre_vs_mlip_fd=sre(k, k_fd),
                           fit_s=tfit, bte_s=tb))
        prev = k
        res["mlip_ols"] = dict(n_params=npar, stages=stages, conv_n=conv)
        save(res)
        print(f"   OLS n={n:5d} kappa={k:8.3f}"
              f" vs MLIP+FD {sre(k, k_fd):.4f}", flush=True)
except Exception as err:
    res["mlip_ols"] = dict(error=f"{type(err).__name__}: {err}")
    save(res)
    print(f"   OLS FAILED: {type(err).__name__}: {err}", flush=True)

tl = ", ".join(f"{a}={b:.2f}" for a, b in tm.items())
print("   timings (s): " + tl)
