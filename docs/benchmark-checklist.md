<!-- AI assistance: Drafted with OpenAI Codex. -->

# Benchmark checklist

This is a proposed implementation checklist for the profiler and reproducibility work in [the project proposal](../proposal.md). It does not describe a working harness or report experimental results.

## Before a run

- Record the git commit and whether the checkout has uncommitted changes, configuration hash, material identifier, structure source, and input structure hash.
- Record force source (DFT or MLIP), force-constant extraction method (finite displacement or regression), supercell size, and number of displaced structures.
- Record CPU/GPU models and counts, package versions, driver/CUDA versions where applicable, model checkpoint hash, precision settings, batch size, and random seed where applicable.
- Keep physical settings fixed when comparing systems optimizations, including displacement amplitude, cutoffs, temperature, and transport q-mesh.

## Timing boundaries

Use a monotonic clock for elapsed wall time. Measure the complete workflow separately from its individual stages.

| Stage | What to include |
|---|---|
| Displacement generation | Generate the displaced supercells from the input structure |
| Force evaluation | Prepare graphs, transfer inputs, evaluate forces, and collect outputs |
| Force-constant assembly | Build or fit FC2 and FC3 from displacements and forces |
| Transport solve | Solve for lattice thermal conductivity at the configured settings |
| Result writing | Serialize and persist the run output |

- Split force evaluation into graph construction, data transfer, and inference where measurable. Report combined timings if the backend cannot separate them reliably.
- Synchronize the participating GPU devices at wall-clock timing boundaries so queued work finishes before stopping the timer. CUDA events may provide additional device timings; report these separately from wall time.
- Treat overlapping work as overlapping: do not add concurrent stage or GPU durations and call the sum end-to-end wall time.
- Record model loading and warm-up separately. Report cold-start end-to-end time including setup, and steady-state time excluding that setup, with both boundaries stated.
- Record scheduler queue wait separately from execution time for cluster jobs.

## Repetitions and correctness

- Run at least three measured repetitions per configuration, as planned in the proposal. Retain each raw measurement and report the aggregation method and variability.
- Record warm-up count and the criterion used to choose it. Exclude warm-up iterations from steady-state throughput.
- Compare optimized forces with the baseline using the proposal's tolerance of `1e-6 eV/Å` for the batching milestone. Record the error metric and result of that check.
- Measure profiler overhead against the same workload without instrumentation; check the proposal's target of less than 3%.
- Mark failed, interrupted, or out-of-memory runs explicitly. Do not encode missing measurements as zero or include incomplete runs in successful-run averages.

## Result review

- Save one raw JSON record per run under `results/raw/` when the harness is implemented; include units, repetition index, completion status, metadata, and timing boundaries.
- Report wall time and compute consumed separately. Record allocated resource counts and allocation durations so GPU-hours or node-hours can be calculated consistently.
- Label throughput by its work unit, such as displaced supercells per second. Compare speedups only for the same workload and timing boundaries.
- Keep synthetic examples and estimated costs clearly labelled and separate from measured results.
- Link processed tables and figures back to their raw run records and configuration files.
