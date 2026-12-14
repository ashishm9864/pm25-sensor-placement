# When does smart sensor placement lose to a uniform grid?

[![tests](https://github.com/ashishm9864/pm25-sensor-placement/actions/workflows/tests.yml/badge.svg)](https://github.com/ashishm9864/pm25-sensor-placement/actions/workflows/tests.yml)

Ashish Murarka, Jayshree Periwal International School, Jaipur, India.
Preprint, version 1 (December 2026). Repository: https://github.com/ashishm9864/pm25-sensor-placement

Code, data and results for the preprint (version 1): placement and reconstruction of low-cost PM2.5
sensor networks in a steady advection–diffusion–reaction city driven by real seasonal winds (ERA5),
with a low-cost sensor error model, a pre-deployment risk formula, a greedy minimax robust placement
(Algorithm 1), neural and Gaussian-process reconstructors, a real-data test on CAMS PM2.5 and a test
on 44 real reference monitors in Delhi NCR (OpenAQ).

## Layout

```
src/pde_solver.py        open-boundary Green's-function solver (+ upwind finite-volume check, old periodic solver kept for the bug test)
src/unsteady.py          time-dependent solver: exact Fourier steps through hourly winds, periodic box with absorbing sponge
src/data_real.py         ERA5 / CAMS download with cache and provenance; wind roses; humidity; sensor error model
src/city.py              emission inventory (hotspots configurable), regimes, map generation
src/placements.py        QR, TPGR, A-optimal, grid, random, hybrids, Gumbel-softmax, minimax (Algorithm 1), risk formula
src/reconstructors.py    least squares, Bayes (spec / empirical Bayes), kriging, Voronoi-CNN / PI-VCNN (wind and physics switches)
src/gp_recon.py          wind-matched POD, wind-aligned anisotropic kriging, Green's-function Gaussian process
src/calibration.py       interval coverage, Brier skill and expected calibration error
src/analysis.py          one benchmark replicate (all placements x reconstructors x regimes + surrogate risks)
src/addon_benchmark.py   version-1 add-on on the same replicates: network ablation, relocated city, new reconstructors, calibration
src/param_sweep.py       robustness: exact risk over kappa and lambda, and jittered grids
src/unsteady_study.py    robustness: unsteady maps with real wind history against steady maps
src/cams_study.py        real-data crossover test on CAMS PM2.5; minimax diagnostic with Ledoit-Wolf / OAS shrinkage; moment shift
src/stations_openaq.py   download of Delhi NCR PM2.5 monitors from the public OpenAQ archive on AWS, with manifests
src/stations_study.py    placement among real monitors: design on 2025, reconstruct held-out monitors in 2026
src/noise_ablation.py    mechanism check 1: does sensor quality decide whether placement matters?
src/spread_mechanism.py  mechanism check 2: real vs narrowed wind rose
src/summarise.py         numbers of the main benchmark, with 95% CIs (results/summary/, paper/numbers.tex)
src/summarise_v1.py      numbers of the version-1 experiments (results/summary/v1_*, paper/numbers_v1.tex)
src/make_figures.py      figures 1-6;  src/make_figures_v1.py  figures 7-9
tests/                   pytest suite (solver, unsteady solver, data model, placements, reconstructors, kernels, calibration)
data/raw/                downloaded data + provenance / manifest files (URL, UTC time, SHA-256, licence)
results/                 CSV / JSON outputs; results/logs/ run logs
paper/                   LaTeX source; every number is a macro from numbers.tex / numbers_v1.tex
CITATION.cff             citation metadata (GitHub's "Cite this repository")
```

## Reproduce

```
pip install -r requirements.txt               # for CPU-only PyTorch, first: pip install --index-url https://download.pytorch.org/whl/cpu torch
pytest -q tests                               # 32 tests, about 1 min (Python 3.13 tested)
python src/data_real.py fetch                 # ERA5 (Delhi, Mumbai 2022-2024) and CAMS grid to Nov 2026; needs internet
python src/analysis.py --reps 0 1 2 3 4 5 6 7 8 9      # about 25 min per replicate on 2 CPU cores
python src/addon_benchmark.py --reps 0 1 2 3 4 5 6     # about 1.8 h per replicate (four networks)
python src/addon_benchmark.py --reps 0 1 2 3 4 5 6 --green-exact   # about 12 min per replicate
python src/param_sweep.py                     # about 1 h
python src/unsteady_study.py                  # about 2 h
python src/cams_study.py                      # about 5 min
python src/stations_study.py                  # downloads 52 monitors (about 17 MB), then about 3 min; also writes the
                                              # monsoon, variability and imputation checks
python src/emission_sweep.py                  # about 10 min (0, 2 or 5 hotspots at fixed sites, risk formula)
python src/emission_benchmark.py              # about 25 min (the same through the full pipeline)
python src/ls_truncated.py                    # about 7 min (least squares with r = p/2)
python src/noise_ablation.py                  # about 6 min
python src/spread_mechanism.py                # about 6 min
python src/summarise.py && python src/summarise_v1.py && python src/summarise_rev.py
python src/make_figures.py && python src/make_figures_v1.py
cd paper && latexmk -pdf main.tex
```

Every random draw comes from `numpy.random.SeedSequence(10_000 + replicate)` (benchmark and add-on,
which regenerates the same maps, sensor units and noise) or `default_rng(20_000 + replicate)` (CAMS),
so reruns are bit-identical on the same platform. The network ablation, relocated city and calibration
were run on the first seven of the ten replicates (0-6) for compute reasons; which replicates were run
never depended on their results.

`python src/analysis.py --dev` runs the pipeline on synthetic development-only wind roses and writes
to `results_dev/`. Those numbers exist only to debug the code and are not results.

## Data and licences

* ERA5 hourly 10 m wind and 2 m relative humidity via the Open-Meteo Historical Weather API
  (https://open-meteo.com), CC BY 4.0. Generated using Copernicus Climate Change Service
  information. Hersbach et al. (2020), doi:10.1002/qj.3803; Zippenfenig (2023), Open-Meteo.com Weather API, Zenodo.
* CAMS global atmospheric composition forecasts (PM2.5) via the Open-Meteo Air Quality API,
  August 2022 to November 2026. Contains modified Copernicus Atmosphere Monitoring Service information.
* Delhi NCR reference-monitor PM2.5 (CPCB, DPCC, IMD, IITM, UPPCB, HSPCB), 15-minute values for
  2025-2026, from the OpenAQ archive on AWS Open Data (https://registry.opendata.aws/openaq/,
  `s3://openaq-data-archive`, no account needed). OpenAQ data are under the licences of their original
  providers (CPCB, DPCC, IMD, IITM, UPPCB, HSPCB), who must be credited when the data are reused;
  see https://docs.openaq.org/about/terms. Cite as: OpenAQ was accessed on 11 December 2026 from
  https://registry.opendata.aws/openaq. The network appears in the archive from February 2025.

No dataset in this repository is synthesised and presented as real. If a download fails the code
raises an error; it never substitutes generated values.

## How to cite

Murarka, A. (2026). When does smart sensor placement lose to a uniform grid? Real seasonal winds,
low-cost sensor errors, robust design and neural reconstruction for urban PM2.5 networks. Preprint, version 1.
Code and data: https://github.com/ashishm9864/pm25-sensor-placement (archived with the preprint on Zenodo, https://doi.org/10.5281/zenodo.25192070).
`CITATION.cff` holds the same information for GitHub's "Cite this repository" button.

## Use of AI

Ashish Murarka conceived the research question, asked for the tests on real data, had the draft
reviewed by other AI systems and required every point to be checked before it was adopted,
and directed the study. Claude (Anthropic), an AI assistant, was used under the author's direction to
design and run the experiments, write and debug the code, and draft the manuscript. The author
checked the complete paper and takes full responsibility for its content.

## Licence

MIT (code). Data remain under their providers' licences.
