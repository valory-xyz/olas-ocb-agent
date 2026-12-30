#!/bin/sh
# The approval prompt against the newest olas-connect on PyPI (tests/connect_release/). Needs uv and
# the network for the install. Connect signs with a key it makes for the test; nothing is sent. Fails if Connect can't be installed or a test is skipped.
# Run from anywhere: scripts/check_released_connect.sh [venv directory, a new temporary one by default]
set -e
case "$1" in "" | /*) ;; *) set -- "$PWD/$1" ;; esac  # relative to where it is run
cd "$(dirname "$0")/.."
venv=${1:-$(mktemp -d)/venv}
uv venv "$venv" -p 3.12
export VIRTUAL_ENV="$venv"
uv pip install --refresh-package olas-connect olas-connect "pytest>=8"
uv pip install --no-deps -e .  # this checkout, whatever OCB version a release of Connect asks for
"$venv/bin/python" -m pytest -o addopts= -p no:cacheprovider tests/connect_release/released_connect.py
