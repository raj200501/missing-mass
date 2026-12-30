#!/usr/bin/env bash
# Sweep the property tests over many seeds.
#
#   tools/property_sweep.sh [SEEDS] [JOBS] [FIRST_SEED]
#
# An ordinary test run draws the same cases every time (tests/conftest.py).
# This script runs the tests that use hypothesis once for each of SEEDS seeds
# (default 300), JOBS at a time (default 2), starting at FIRST_SEED (default
# 1), with random cases.  It prints the seeds that failed and exits with
# status 1 if there are any.  Reproduce a failure with
#
#   HYPOTHESIS_PROFILE=sweep python -m pytest -m hypothesis --hypothesis-seed=SEED
#
# then pin the counterexample with @example on the test and fix the cause.
set -u

SEEDS="${1:-300}"
JOBS="${2:-2}"
FIRST="${3:-1}"
cd "$(dirname "$0")/.." || exit 2
LOGS="$(mktemp -d)"

seq "$FIRST" "$((FIRST + SEEDS - 1))" | HYPOTHESIS_PROFILE=sweep xargs -P "$JOBS" -I{} sh -c '
    if python -m pytest -q -p no:cacheprovider -m hypothesis --hypothesis-seed={} \
        > "$0/seed_{}.log" 2>&1
    then rm -f "$0/seed_{}.log"
    else echo {} >> "$0/failed.txt"
    fi' "$LOGS"

if [ -s "$LOGS/failed.txt" ]; then
    echo "failed seeds: $(sort -n "$LOGS/failed.txt" | tr '\n' ' ')"
    echo "logs: $LOGS"
    exit 1
fi
rmdir "$LOGS" 2>/dev/null
echo "property tests passed for $SEEDS seeds starting at $FIRST"
