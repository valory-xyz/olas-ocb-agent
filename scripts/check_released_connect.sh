#!/bin/sh
# The approval prompt against the newest olas-connect on PyPI (tests/connect_release/). Needs uv and
# the network for the install; nothing is sent. Fails if that release can't be found or installed, or a test is skipped.
# Run from anywhere: scripts/check_released_connect.sh [venv directory, a new temporary one by default]
set -e
case "$1" in "" | /*) ;; *) set -- "$PWD/$1" ;; esac  # relative to where it is run
cd "$(dirname "$0")/.."
if [ -z "$1" ]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  trap 'exit 129' HUP  # a signal alone doesn't run the EXIT trap in every sh
  trap 'exit 130' INT
  trap 'exit 143' TERM
fi
venv=${1:-$tmp/venv}
uv venv --allow-existing "$venv" -p 3.12
# the exact version: uv alone would settle for an older one that fits this Python
version=$("$venv/bin/python" -I -c 'import json, urllib.request
with urllib.request.urlopen("https://pypi.org/pypi/olas-connect/json", timeout=30) as r:
    print(json.load(r)["info"]["version"])')
export VIRTUAL_ENV="$venv"
uv pip install --refresh-package olas-connect "olas-connect==$version" "pytest>=8"
uv pip install --no-deps -e .  # this checkout, whatever OCB version a release of Connect asks for
"$venv/bin/python" -m pytest -o addopts= -p no:cacheprovider tests/connect_release/released_connect.py
