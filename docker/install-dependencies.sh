#!/bin/sh
set -eu

if [ -n "$(find /wheels -maxdepth 1 -name '*.whl' -print -quit)" ]; then
    requirements=$(mktemp)
    trap 'rm -f "$requirements"' EXIT
    uv export --quiet --locked --offline --no-dev --no-emit-project "$@" --output-file "$requirements"
    if [ ! -x .venv/bin/python ]; then
        uv venv .venv
    fi
    uv pip sync --offline --no-index --find-links /wheels --require-hashes \
        --python .venv/bin/python "$requirements"
else
    uv sync --locked --no-dev --no-install-project "$@"
fi
