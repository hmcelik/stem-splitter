#!/bin/bash
# Installs Stem Splitter from source on macOS (or Linux) into .venv. Start it with ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    for v in 3.12 3.13 3.11 3.10; do
        if command -v "python$v" >/dev/null; then PY="python$v"; break; fi
    done
    if [ -z "${PY:-}" ]; then
        echo "Python 3.10-3.13 was not found. Install Python 3.12 from https://www.python.org/downloads/"
        echo "and run this script again."
        exit 1
    fi
    echo "Using: $PY"
    "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "from stemsplitter.engine import Engine; print('Device:', Engine.device_info())"
echo "Setup complete. Start the app with ./run.sh"
