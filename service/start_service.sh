#!/bin/bash
# Start the risk service for the whole room: on the computer that serves the model, type  bash start_service.sh
# Other computers then use  http://ADDRESS-OF-THIS-COMPUTER:8000  (find the address with: ipconfig getifaddr en0).
# To keep it on this computer only:  HOST=127.0.0.1 bash start_service.sh
cd "$(dirname "$0")" || exit 1
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
exec python -m uvicorn app4_batch:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
