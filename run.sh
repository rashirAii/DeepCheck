#!/usr/bin/env bash
# Quick Start Script for Git Bash / WSL / Linux Bash

echo "=========================================================="
echo "  Launching Deepfake Detection Web Dashboard (Git Bash)"
echo "=========================================================="

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

if [ -d "venv" ]; then
    echo "[*] Activating virtual environment..."
    if [ -f "venv/Scripts/activate" ]; then
        source venv/Scripts/activate
    elif [ -f "venv/bin/activate" ]; then
        source venv/bin/activate
    fi
fi

echo "[*] Starting Flask web server at http://127.0.0.1:5000 ..."
python app.py || python3 app.py
