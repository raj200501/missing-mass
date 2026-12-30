#!/usr/bin/env bash
# Release verification from a fresh clone.
#
#   tools/release_check.sh [PYTHON] [WORKDIR] [REPOSITORY]
#
# Clones REPOSITORY (default: the public repository) into WORKDIR (default: a
# new temporary directory), creates a clean virtual environment with PYTHON
# (default: python3) and runs, in this order: install, the README quickstart
# commands with their output compared against the README, the demo, lint,
# strict type check, the full test suite and the benchmark smoke run.  The
# clone must be unchanged afterwards (ignored files such as the virtual
# environment aside).  Exit status 0 means every step passed.
set -u

PY="${1:-python3}"
WORK="${2:-$(mktemp -d)}"
REPO="${3:-https://github.com/raj200501/missing-mass.git}"

fail=0
step() { printf '\n=== %s\n' "$*"; }
check() {
    if [ "$1" -ne 0 ]; then
        echo "FAILED: $2 (status $1)"
        fail=1
    else
        echo "ok: $2"
    fi
}

mkdir -p "$WORK" && cd "$WORK" || exit 1
rm -rf missing-mass

step "clone $REPO"
git clone -q "$REPO" missing-mass
check $? "git clone"
cd missing-mass || exit 1
git log --oneline | head -1

step "clean virtual environment with $("$PY" --version 2>&1)"
"$PY" -m venv .venv
check $? "python -m venv .venv"
# shellcheck disable=SC1091
. .venv/bin/activate
pip install -q -e ".[dev]"
check $? "pip install -e \".[dev]\""
python -c "import sys, numpy, scipy, missing_mass; print('python', sys.version.split()[0], \
'numpy', numpy.__version__, 'scipy', scipy.__version__, 'missing-mass', missing_mass.__version__)"

step "README quickstart commands as written"
missing-mass estimate examples/runs/pass*.jsonl >/dev/null
check $? "missing-mass estimate examples/runs/pass*.jsonl"
missing-mass stop examples/runs/pass*.jsonl --rule recall --target-recall 0.8 >/dev/null
check $? "missing-mass stop examples/runs/pass*.jsonl --rule recall --target-recall 0.8"
missing-mass forecast examples/runs/pass*.jsonl --horizon 3 >/dev/null
check $? "missing-mass forecast examples/runs/pass*.jsonl --horizon 3"
missing-mass report examples/runs/pass*.jsonl >/dev/null
check $? "missing-mass report examples/runs/pass*.jsonl"
python examples/demo.py >/dev/null
check $? "python examples/demo.py"

step "command output, tables and figure in the README against their sources"
python tools/sync_readme.py --check
check $? "python tools/sync_readme.py --check"
python tools/results_figure.py --check
check $? "python tools/results_figure.py --check"

step "lint and type check"
ruff check .
check $? "ruff check ."
ruff format --check .
check $? "ruff format --check ."
mypy --strict src
check $? "mypy --strict src"

step "tests"
pytest -p no:cacheprovider
check $? "pytest"

step "benchmark smoke run"
missing-mass bench all --smoke >/dev/null
check $? "missing-mass bench all --smoke"

step "state of the clone"
git status --short
[ -z "$(git status --short)" ]
check $? "no tracked file changed and no file left behind"

echo
if [ "$fail" -eq 0 ]; then
    echo "RELEASE CHECK PASSED"
else
    echo "RELEASE CHECK FAILED"
fi
exit "$fail"
