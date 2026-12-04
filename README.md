# LTC_BTE

End-to-end cost of lattice thermal conductivity prediction: machine-learned potentials versus DFT.

CSCE 585 · Machine Learning Systems · Fall 2026 · University of South Carolina

## Overview

Lattice thermal conductivity (κ) needs second- and third-order force constants (FC2, FC3), which take hundreds to tens of thousands of force calculations per material. There are two ways to cut that cost: replace DFT with a machine-learned interatomic potential (MLIP), or replace finite displacement (FD) with a least-squares fit to random-displacement snapshots (OLS). We measured cost and κ accuracy for all four combinations under one protocol.

| | Finite displacement | OLS regression |
|---|---|---|
| **DFT** | phononDB reference, 103 compounds | 11 binaries |
| **MLIP (NequIP-OAM-L)** | 103 compounds + C₁₁N₄ | 103 compounds + C₁₁N₄ |

## Results

- **DFT + OLS** (11 binaries): κ within 1.1% of DFT + FD on average (worst 3.1%), with 4.4–8.5× fewer DFT calls for rocksalt, 4.3× for wurtzite and about 1× for zincblende.
- **MLIP + FD** (103 compounds): mean κ error 8.1% against DFT; 75 of 103 within 10%; 77 of 103 underestimated.
- **MLIP + OLS** (103 compounds): matches MLIP + FD to a median 0.6% and converges at the same snapshot counts as DFT + OLS. Counting the stage that verifies convergence, it takes 4.99 h in total against 4.54 h for MLIP + FD; only rocksalt gains (1.5×).
- **All four pipelines on MgO:** 8× (DFT + OLS), 38× (MLIP + FD) and about 140× (MLIP + OLS) faster than DFT + FD. The savings do not multiply, because the BTE solve and the force-constant fit do not get cheaper with the force source.
- **Fixed budget of 50 MLIP snapshots:** rocksalt 37 of 37 within 5% of MLIP + FD at 1.8×; zincblende median error 9.5% at 2.5×; wurtzite median error 55% at 4.8×.

## Report, slides and video

- Report: [report/CSCE585_Final_Report.pdf](report/CSCE585_Final_Report.pdf)
- Slides: [slides/](slides/) (idea, mid-progress and final presentations, PPTX and PDF)
- Video: https://youtu.be/K-EnBPPw7bg

## Protocol

- k_SRME settings: phono3py Wigner BTE (κ_P + κ_C), RTA, isotope scattering, 300 K, no NAC.
- Supercells: FC3 2×2×2 (rocksalt, zincblende) and 3×3×2 (wurtzite); FC2 4×4×4 and 5×5×3. Displacement 0.03 Å. No FC3 cutoff.
- OLS: random-displacement snapshots fitted with symfc. Snapshot stages at 2, 4, 8, 16 and 25.6 equations per unknown; converged when κ changes by less than 1% between stages.
- DFT: VASP 5.4.4, PBE, phononDB settings (see `dft/`).
- MLIP: NequIP-OAM-L-0.1 at the DFT geometry, with residual forces subtracted.
- C₁₁N₄ (P-42m, 15 atoms): FC3 3×3×2, FC2 4×4×2, q-mesh 17×17×9.
- Error metric: SRE = 2|a − b| / (a + b). All timed runs on 64-core nodes.

## Repository layout

| Path | Contents |
|---|---|
| `env/` | Conda environments: `ltc_bte` (phono3py 3.31.1, phonopy 3.5.0, symfc 1.6.1) and `ltc_mlip` (adds torch 2.5.1, nequip 0.17.1) |
| `scripts/mlip_kappa.py` | MLIP + FD and MLIP + OLS for one compound |
| `scripts/fit_ols_curve.py` | DFT + OLS learning curve against the FD control |
| `scripts/refit_fixed.py` | Fixed-budget refit from saved MLIP snapshot forces |
| `scripts/analyze_mlip.py` | Summary tables from the MLIP results |
| `scripts/summarize_results.py` | Builds `results/mlip/mlip_summary.csv` |
| `jobs/` | Slurm scripts used on the Hyperion cluster |
| `dft/` | DFT inputs (INCAR, KPOINTS, POSCAR, PAW versions), random-displacement snapshots, DFT forces and per-call timings for the 11 DFT + OLS compounds |
| `results/dft_ols/` | FD controls, learning curves, snapshot stages, compound selection |
| `results/mlip/` | Per-compound JSON, summary CSV, fixed-budget CSV |
| `analysis/` | Scripts that rebuild the report's tables and figures |
| `report/` | Final report (PDF) |
| `slides/` | Idea, mid-progress and final presentations (PPTX and PDF) |

## Not included

- k_SRME structures and reference κ: <https://github.com/MPA2suite/k_SRME> (expected at `data/ksrme`).
- phononDB DFT settings (`phono3py_params.yaml`, NIMS MDR), expected at `data/phonondb`.
- The NequIP-OAM-L-0.1 model file.
- VASP and POTCARs, which are licensed.
- Raw MLIP snapshot forces and force-constant arrays (about 1 GB); `scripts/mlip_kappa.py` regenerates them exactly (fixed random seed 585).

## Running

```bash
conda env create -f env/ltc_mlip.yml && conda activate ltc_mlip
python scripts/mlip_kappa.py mp-1265          # MgO: MLIP + FD and MLIP + OLS -> JSON
NS=50 python scripts/refit_fixed.py mp-1265   # fixed-budget refit from saved forces
python scripts/summarize_results.py           # rebuild results/mlip/mlip_summary.csv
python analysis/build_tables.py               # report tables -> analysis/out/
python analysis/make_figures.py               # report figures -> figures/
```

Paths at the top of each script point to our cluster; set `PROJ` and `MLIP_OUT`, and edit `WORK` and `MODEL` in `mlip_kappa.py`.

## Team

- Ramm Chevva (PhD, CS): project lead, DFT, integration
- Thrinadh Nimmagadda (MS, CS): systems
- Divyashanu Swain (MS, CS): evaluation

## References

1. Póta, B. et al. Thermal conductivity predictions with foundation atomistic models (k_SRME). arXiv:2408.00755.
2. Togo, A. First-principles phonon calculations with phonopy and phono3py. J. Phys. Soc. Jpn. 92, 012001 (2023).
3. Seko, A. & Togo, A. Projector-based efficient estimation of force constants (symfc). arXiv:2403.03588.
4. Togo, A. & Seko, A. On-the-fly training of polynomial machine learning potentials in computing lattice thermal conductivity. arXiv:2401.17531.
