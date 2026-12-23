# Source from the verify step and run in the same image before deployment.
# cloud-sdk:slim may only provide the interpreter used internally by gcloud.
set -euo pipefail
if ! python_bin=$(command -v python3); then
  python_bin=$(gcloud info --format='value(basic.python_location)')
fi
if [[ "$python_bin" != /* || ! -f "$python_bin" || ! -x "$python_bin" ]]; then
  echo 'No usable Python interpreter for Advisor deployment checks.' >&2
  exit 1
fi
"$python_bin" -c 'import json, sys, Wait_For_Advisor_Deploy; sys.exit(sys.version_info.major != 3)'
