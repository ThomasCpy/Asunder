#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
VENV="$HOME/.asunder/venv"

if [ ! -x "$VENV/bin/python" ]; then
  echo "First start: setting up Asunder. This takes a minute or two."
  if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3.10 or newer is needed: https://www.python.org/downloads/"
    read -r -p "Press Enter to close." _
    exit 1
  fi
  python3 -m venv "$VENV"
fi

if ! cmp -s requirements.txt "$VENV/requirements.txt"; then
  echo "Installing components..."
  "$VENV/bin/python" -m pip install --disable-pip-version-check -q --upgrade pip
  "$VENV/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
  cp requirements.txt "$VENV/requirements.txt"
fi

exec "$VENV/bin/python" -m app
