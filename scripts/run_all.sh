#!/usr/bin/env bash
# Reproduce the whole project, from raw data to the summary report.
#
#   ./scripts/run_all.sh                 # everything (needs the MARIDA download, a GPU helps)
#   ./scripts/run_all.sh --skip-download # data already in data/MARIDA
#   ./scripts/run_all.sh --skip-train    # reuse existing checkpoints under outputs/
#
# Every step is also a standalone script; open the one named in each banner
# to see its own options (all accept --config and --set key=value overrides).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
CFG=${CFG:-configs/default.yaml}
export PYTHONPATH=src

SKIP_DOWNLOAD=0
SKIP_TRAIN=0
for arg in "$@"; do
  case "$arg" in
    --skip-download) SKIP_DOWNLOAD=1 ;;
    --skip-train)    SKIP_TRAIN=1 ;;
    -h|--help)       sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# 1 ---------------------------------------------------------------------------
if [ "$SKIP_DOWNLOAD" = 0 ]; then
  step "1/8 MARIDA: download, md5 check, extract (scripts/download_marida.py)"
  "$PY" scripts/download_marida.py
fi

# 2 ---------------------------------------------------------------------------
step "2/8 Training statistics: normalisation, PCA basis, SAM spectra (scripts/prepare.py)"
"$PY" scripts/prepare.py --config "$CFG"

# 3-4 -------------------------------------------------------------------------
if [ "$SKIP_TRAIN" = 0 ]; then
  step "3/8 Baselines: Random Forest and U-Net (scripts/run_rf.py, run_unet.py)"
  "$PY" scripts/run_rf.py --config "$CFG"
  "$PY" scripts/run_unet.py --config "$CFG"

  step "4/8 Evaluate on the MARIDA test split and the West African coast (scripts/evaluate.py)"
  "$PY" scripts/evaluate.py --config "$CFG"
fi

# 5 ---------------------------------------------------------------------------
# 2 models x 4 feature sets. Add seed repetitions for the forest with, e.g.:
#   "$PY" scripts/run_ablation.py --models rf --workdir outputs/ablation_seed1 --set train.seed=1
step "5/8 Feature ablation: 2 models x 4 feature sets (scripts/run_ablation.py)"
"$PY" scripts/run_ablation.py --config "$CFG"

# 6 ---------------------------------------------------------------------------
step "6/8 Parameter sweeps: threshold x filter, morphology, pre-filter (scripts/param_experiments.py)"
"$PY" scripts/param_experiments.py classical   --config "$CFG"
"$PY" scripts/param_experiments.py postprocess --config "$CFG"
"$PY" scripts/param_experiments.py prefilter   --config "$CFG"
"$PY" scripts/plot_params.py

# 7 ---------------------------------------------------------------------------
step "7/8 West Africa test set and failure cases (scripts/build_wafrica.py, failure_cases.py)"
"$PY" scripts/build_wafrica.py --config "$CFG"
"$PY" scripts/failure_cases.py

# 8 ---------------------------------------------------------------------------
step "8/8 Summary tables and generalisation gap (scripts/summarize.py)"
"$PY" scripts/summarize.py

printf '\nDone. Tables in outputs/*/report, figures in report/figures, deck in presentation/.\n'
