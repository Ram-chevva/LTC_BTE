# Data

- `structures/`: the 103 k_SRME compounds as CIF (DFT-relaxed unit cells), exported from `ksrme/data/phononDB-PBE-structures.extxyz`.
- `ksrme/`: structures and DFT reference kappa (no NAC) from k_SRME (https://github.com/MPA2suite/k_SRME, GPL-3.0, see `ksrme/LICENSE`), built from phononDB.
- `phonondb/`: phononDB `phono3py_params.yaml` (DFT settings and FD forces) for the 11 DFT+OLS compounds, from the NIMS Materials Data Repository.

The scripts find these files when run from the repository root with `PROJ=.`.
