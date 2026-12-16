#!/usr/bin/env bash
# One Python 3.12 env per subprocess model family (CPU torch for the foundation models), built with uv.
# Run as root; safe to re-run.
#   bash scripts/install_model_envs.sh [family ...]     (default: all)
set -u
E=${FORETEC_ENVS:-/srv/foretec/envs}
export UV_CACHE_DIR=/srv/foretec/.uv-cache UV_PYTHON_INSTALL_DIR=/srv/foretec/.uv-python
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p "$E/_logs"
CPU=(--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match)
declare -A PKGS=(
  [chronos]="chronos-forecasting>=2.0"
  # Chronos-3 (Amazon, Apache-2.0) in its own env, so chronos2 keeps the package it was backtested with
  [chronos3]="chronos-forecasting==3.0.0"
  [timesfm]="timesfm[torch,xreg] @ git+https://github.com/google-research/timesfm.git"
  [moirai]="uni2ts @ git+https://github.com/SalesforceAIResearch/uni2ts.git"
  [tirex]="tirex-ts"
  [tirex2]="tirex-2"
  [toto]="toto-ts|setuptools<81"
  [sundial]="transformers==4.40.1"
  [ttm]="granite-tsfm"
  # t0-alpha/beta stay on 0.5.0 (0.6.0 shifts their forecasts by ~0.3%); t0-gamma needs 0.6.0 (its config keys)
  [tfc]="tfc-t0==0.5.0"
  [tfc06]="tfc-t0[torch]>=0.6.0"
  # Tabby / Tabby-Pretrain (Huawei Noah's Ark Paris, CC BY-NC 4.0): HF remote code for Tabby, the package for the backbone
  [tabby]="transformers>=4.40,<5|einops|safetensors|huggingface_hub|tabby-tsfm @ git+https://github.com/huawei-noah/trustworthyAI.git@2e0804cb9135ff73d9888f649e8f9248914bfce4#subdirectory=TabbyTSFM"
  # Timestral (Mistral AI): standalone inference package, Apache-2.0; weights pinned in models/_shared/fl_timestral.py
  [timestral]="timestral @ git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"
  # Toto 2.0 (Datadog, Apache-2.0); Toto 1.0 stays in [toto]
  [toto2]="toto-2==2.0.0"
  # TimeH2O (H2O.ai): inference package Apache-2.0; weights gated (non-commercial licence), need HF_TOKEN in /root/.env
  [timeh2o]="h2ofm==0.43.1"
  # ci-proto (Continuous Intelligence): ci-proto licence (Apache-2.0 based; public attribution + one-time notification)
  [ciproto]="continuousintelligence==0.1.1"
  # ChakraTS-OS-10M (YHat Labs): package Apache-2.0; weights non-commercial licence, accepted once with a
  # yhatlabs.com account (YHAT_MODELS_TOKEN in /root/.env); weights pinned in models/_shared/fl_chakrats.py
  [yhatmodels]="yhatmodels==0.1.1"
  # Tafsut (Tafsut-FM): code and weights MIT; backbone and adapter revisions pinned in models/_shared/fl_tafsut.py
  [tafsut]="tafsut==0.2.0"
  # Simons (Abel AI Lab): code Apache-2.0, weights OpenMDW-1.1; package 0.1.3 or later
  [simons]="simons-forecasting>=0.1.3"
  # flexpool ridge: one Rust binary, MIT OR Apache-2.0, built with cargo from the commit pinned in models/flexpool_ridge/install.sh
  [flexpool]=""
  # classical statistical models through sktime's StatsForecast wrappers (statsforecast needs pandas 2,
  # the main venv has pandas 3); same sktime version as the main venv
  [stats]="sktime==1.2.0|statsforecast>=2.1.1|pyyaml|joblib"
)
NO_TORCH=" stats flexpool "
families=("$@"); [ ${#families[@]} -eq 0 ] && families=("${!PKGS[@]}")
for f in "${families[@]}"; do
  (
    IFS='|' read -ra extra <<< "${PKGS[$f]}"
    [ -x "$E/$f/bin/python" ] || uv venv -q --python 3.12 "$E/$f"
    if [[ "$NO_TORCH" == *" $f "* ]]; then
      VIRTUAL_ENV="$E/$f" uv pip install -q pandas pyarrow "numpy<2.3" "${extra[@]}"
    else
      VIRTUAL_ENV="$E/$f" uv pip install -q "${CPU[@]}" torch pandas pyarrow "numpy<2.3" "${extra[@]}"
    fi
    if [ "$f" = flexpool ]; then bash "$(dirname "$0")/../models/flexpool_ridge/install.sh" "$E/$f/bin"; fi
  ) > "$E/_logs/$f.log" 2>&1 &
done
wait
for f in "${families[@]}"; do
  mods="torch, pandas"; [[ "$NO_TORCH" == *" $f "* ]] && mods="pandas"
  if "$E/$f/bin/python" -c "import $mods" 2>/dev/null; then echo "  $f: ok"; else echo "  $f: FAILED, see $E/_logs/$f.log"; fi
done
chown -R foretec:foretec "$E" 2>/dev/null || true
mkdir -p /srv/foretec/.hf-cache && chown foretec:foretec /srv/foretec/.hf-cache
