#!/bin/bash
# Light work only, fine on a login node.
#
# hpc_setup.sh: take a fresh Imperial CX3 account to a working G2P2C install.
# Usage (on a CX3 login node):  bash ~/G2P2C/hpc/hpc_setup.sh
#
# What it does:
#   - installs Miniforge and creates the conda env if they are missing,
#   - checks the algorithm code is identical to the upstream commit,
#   - installs the packages (requirements.txt with CPU torch wheels and setuptools<81),
#   - writes record files to $REPO_DIR/env/,
#   - exact pinning against the reference install (see below).
#
# Exact reproduction of a reference install
#   If $REF_DIR/conda_explicit.txt exists, the conda env is created from it
#   (same conda package builds, including the Python build).
#   If $REF_DIR/hpc_pip_freeze_all.txt exists, it is passed to every pip install
#   as a constraints file, and the finished env is compared against it.
#   The script stops with an error if the result differs.
#   Without these files the steps are the same, but packages that requirements.txt
#   does not pin (e.g. torch's dependencies, setuptools<81) get whatever version
#   is current on the day. The script prints a warning in that case.
#   To capture the reference files from an existing install (read-only):
#     eval "$(~/miniforge3/bin/conda shell.bash hook)" && conda activate g2p2c
#     conda list --explicit          > conda_explicit.txt
#     python -m pip freeze --all     > hpc_pip_freeze_all.txt
#     conda --version
#
# Safe to rerun. Never deletes anything. Trains nothing and submits no jobs.

set -eo pipefail

# ---------------------------------------------------------------- variables
REPO_URL="https://github.com/Jimi-Forrester/G2P2C.git"
COMMIT="37f7b7e161e9c1e7b702c8eebdc5cc7eb4f81d70"   # upstream RL4H/G2P2C commit; algorithm code must match it
CODE_REF="main"                                    # branch of REPO_URL checked out on a fresh clone
ENV_NAME="${ENV_NAME:-g2p2c}"                      # override only to test a second env, e.g. ENV_NAME=g2p2c_verify
REPO_DIR="$HOME/G2P2C"
PYTHON_VERSION="3.10.12"
MINIFORGE_DIR="$HOME/miniforge3"
# Reference install: Miniforge installed 2026-11-06, conda 26.9.4 (hpc/reference/capture_info.txt).
# Its exact release tag was not recorded. It does not affect the g2p2c env when
# hpc/reference/conda_explicit.txt is present, because the env is then built from exact package URLs.
MINIFORGE_VERSION=""   # empty = latest release; set a tag (e.g. 26.9.4-0) to pin the installer
REF_DIR="$REPO_DIR/hpc/reference"                  # optional reference files, see header
RECORD_DIR="$REPO_DIR/env"
[ "$ENV_NAME" = "g2p2c" ] || RECORD_DIR="$REPO_DIR/env/$ENV_NAME"   # test envs never touch the main records
CODE_PATHS=(agents utils environments experiments requirements.txt)

die() { echo; echo "ERROR: $*" >&2; exit 1; }

# Keep any earlier version of a record file that differs, instead of overwriting it.
write_record() {   # usage: some_command | write_record <file>
    local f="$1" tmp="$1.new"
    sed "s|${HOME}|\$HOME|g" > "$tmp"
    if [ -f "$f" ] && ! cmp -s "$f" "$tmp"; then
        mv "$f" "$f.prev-$(date +%Y%m%d-%H%M%S)"
    fi
    mv "$tmp" "$f"
    echo "  wrote $f"
}

[ "$(uname -m)" = "x86_64" ] || die "expected an x86_64 machine, got $(uname -m)."

echo "== 1. Get the code =="
if [ -d "$REPO_DIR/.git" ]; then
    echo "$REPO_DIR already exists. Reusing it as is (no checkout, nothing changed)."
elif [ -e "$REPO_DIR" ]; then
    die "$REPO_DIR exists but is not a git repository. Move it aside and rerun."
else
    git clone "$REPO_URL" "$REPO_DIR"
    git -C "$REPO_DIR" checkout "$CODE_REF"
fi
cd "$REPO_DIR"
git cat-file -e "${COMMIT}^{commit}" 2>/dev/null \
    || die "commit $COMMIT is not in $REPO_DIR. Run 'git fetch' in $REPO_DIR, or check REPO_URL."
if ! git diff --quiet "$COMMIT" -- "${CODE_PATHS[@]}"; then
    git diff --stat "$COMMIT" -- "${CODE_PATHS[@]}"
    die "the algorithm code in $REPO_DIR differs from $COMMIT (files listed above)."
fi
UNTRACKED="$(git ls-files --others --exclude-standard -- "${CODE_PATHS[@]}")"
if [ -n "$UNTRACKED" ]; then
    echo "WARNING: untracked files inside the code folders (not part of $COMMIT):"
    echo "$UNTRACKED"
fi
echo "HEAD: $(git rev-parse HEAD). Code in ${CODE_PATHS[*]} is identical to $COMMIT."
mkdir -p "$RECORD_DIR"

echo "== 2. Miniforge in $MINIFORGE_DIR =="
if [ -x "$MINIFORGE_DIR/bin/conda" ]; then
    echo "Already installed, skipping."
    MINIFORGE_NOTE="pre-existing install in \$HOME/miniforge3 (not installed by this script)"
elif [ -e "$MINIFORGE_DIR" ]; then
    die "$MINIFORGE_DIR exists but has no bin/conda. Move it aside and rerun."
else
    if [ -n "$MINIFORGE_VERSION" ]; then
        INSTALLER="Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh"
        URL="https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/${INSTALLER}"
    else
        INSTALLER="Miniforge3-Linux-x86_64.sh"
        URL="https://github.com/conda-forge/miniforge/releases/latest/download/${INSTALLER}"
    fi
    INSTALLER_PATH="$HOME/$INSTALLER"
    if [ ! -f "$INSTALLER_PATH" ]; then
        curl -fL --retry 3 -o "$INSTALLER_PATH.part" "$URL"
        mv "$INSTALLER_PATH.part" "$INSTALLER_PATH"
    fi
    bash "$INSTALLER_PATH" -b -p "$MINIFORGE_DIR"
    MINIFORGE_NOTE="installed by this script from $URL (installer sha256 $(sha256sum "$INSTALLER_PATH" | cut -d' ' -f1))"
fi
eval "$("$MINIFORGE_DIR/bin/conda" shell.bash hook)"
echo "Using $(conda --version)"

echo "== 3. Conda env '$ENV_NAME' (Python $PYTHON_VERSION) =="
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Env '$ENV_NAME' already exists, reusing it."
elif [ -f "$REF_DIR/conda_explicit.txt" ]; then
    echo "Creating it from the reference file $REF_DIR/conda_explicit.txt (exact builds)."
    conda create -y -n "$ENV_NAME" --file "$REF_DIR/conda_explicit.txt"
else
    echo "No reference file found; creating it from conda-forge."
    conda create -y -n "$ENV_NAME" --override-channels -c conda-forge "python=$PYTHON_VERSION"
fi
conda activate "$ENV_NAME"
PYV="$(python --version 2>&1)"
echo "Using: $PYV ($(which python))"
[ "$PYV" = "Python $PYTHON_VERSION" ] \
    || die "env '$ENV_NAME' has '$PYV', expected Python $PYTHON_VERSION. Not touching it. Use another ENV_NAME or fix the env by hand."

echo "== 4. Install packages =="
CONSTRAINT_ARGS=()
if [ -f "$REF_DIR/hpc_pip_freeze_all.txt" ]; then
    # Only plain name==version lines can be constraints (drops the editable simglucose line).
    grep -E '^[A-Za-z0-9][A-Za-z0-9._-]*==' "$REF_DIR/hpc_pip_freeze_all.txt" \
        | grep -viE '^simglucose==' > "$RECORD_DIR/pip_constraints.txt"
    CONSTRAINT_ARGS=(-c "$RECORD_DIR/pip_constraints.txt")
    echo "Pinning every package to the reference install ($RECORD_DIR/pip_constraints.txt)."
else
    echo "WARNING: no $REF_DIR/hpc_pip_freeze_all.txt; packages not pinned in requirements.txt get today's versions."
fi

# --no-cache-dir avoids filling the pip cache in your home directory.
python -m pip install --no-cache-dir "${CONSTRAINT_ARGS[@]}" "setuptools<81"

# Everything in requirements.txt except the three torch lines and --find-links
grep -vE '^(torch|torchaudio|torchvision)==|find-links' requirements.txt > "$RECORD_DIR/req_no_torch.txt"
python -m pip install --no-cache-dir "${CONSTRAINT_ARGS[@]}" -r "$RECORD_DIR/req_no_torch.txt"

# Same torch versions as the laptop, CPU-only build
python -m pip install --no-cache-dir "${CONSTRAINT_ARGS[@]}" \
    torch==2.2.0+cpu torchvision==0.17.0+cpu torchaudio==2.2.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Bundled simglucose in editable mode (README step)
python -m pip install --no-cache-dir "${CONSTRAINT_ARGS[@]}" -e environments/simglucose

# Re-pin setuptools in case anything above upgraded it (gym needs pkg_resources)
python -m pip install --no-cache-dir "${CONSTRAINT_ARGS[@]}" "setuptools<81"

echo "== 5. Write .env (MAIN_PATH is where results/ will be created) =="
WANT_ENV="MAIN_PATH=$REPO_DIR"
if [ -f .env ]; then
    [ "$(cat .env)" = "$WANT_ENV" ] || die ".env already exists with different content: '$(cat .env)'. Not overwriting it; expected '$WANT_ENV'."
    echo ".env already correct."
else
    echo "$WANT_ENV" > .env
fi
cat .env

echo "== 6. Quick import check =="
python - <<'EOF'
import torch, numpy, gym, simglucose
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
print("numpy", numpy.__version__)
print("gym import OK, simglucose import OK")
EOF

echo "== 7. Write package records to $RECORD_DIR =="
python -m pip freeze --all | write_record "$RECORD_DIR/hpc_pip_freeze.txt"
conda env export -n "$ENV_NAME" | grep -v '^prefix:' | write_record "$RECORD_DIR/g2p2c_conda_env.yml"
conda list -n "$ENV_NAME" --explicit | write_record "$RECORD_DIR/conda_explicit.txt"

echo "== 8. Compare with the reference install =="
REF_STATUS="not checked (no reference files in $REF_DIR)"
MISMATCH=0
normalise_freeze() { grep -vE '^-e |@ file:|^simglucose' "$1" | sort; }
# setuptools is excluded from the conda comparison: conda installs 84.0.0, then pip replaces it with
# 80.10.2 (pinned and checked in the pip comparison above). Conda keeps a stale record of 84.0.0
# in some envs and not others. A file-by-file check on 2026-12-19 found the setuptools files identical.
normalise_conda()  { grep -vE '^#|^@EXPLICIT|/setuptools-[0-9]' "$1" | sort; }
if [ -f "$REF_DIR/hpc_pip_freeze_all.txt" ]; then
    if diff <(normalise_freeze "$REF_DIR/hpc_pip_freeze_all.txt") <(normalise_freeze "$RECORD_DIR/hpc_pip_freeze.txt"); then
        echo "pip packages: MATCH"
    else
        echo "pip packages: DIFFERENT (diff above: < reference, > this install)"; MISMATCH=1
    fi
fi
if [ -f "$REF_DIR/conda_explicit.txt" ]; then
    if diff <(normalise_conda "$REF_DIR/conda_explicit.txt") <(normalise_conda "$RECORD_DIR/conda_explicit.txt"); then
        echo "conda packages: MATCH"
    else
        echo "conda packages: DIFFERENT (diff above: < reference, > this install)"; MISMATCH=1
    fi
fi
if [ -f "$REF_DIR/hpc_pip_freeze_all.txt" ] || [ -f "$REF_DIR/conda_explicit.txt" ]; then
    if [ "$MISMATCH" -eq 0 ]; then REF_STATUS="MATCH with $REF_DIR"; else REF_STATUS="DIFFERENT from $REF_DIR"; fi
else
    echo "WARNING: $REF_STATUS. The install follows the same steps but is not verified identical."
fi

echo "== 9. Write versions.txt =="
{
    echo "date (UTC):    $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "git HEAD:      $(git rev-parse HEAD)"
    echo "code matches:  $COMMIT (${CODE_PATHS[*]})"
    echo "conda:         $(conda --version)"
    echo "miniforge:     $MINIFORGE_NOTE"
    echo "python:        $(python --version 2>&1)"
    # Read versions from package metadata: importing setuptools after torch trips its distutils check.
    python -c "from importlib.metadata import version as v; [print(f'{p+\":\":<15}{v(p)}') for p in ('torch', 'numpy', 'pip', 'setuptools')]"
    echo "uname -a:      $(uname -a)"
    echo "CPU (host this script ran on, not the compute node): $(lscpu | grep 'Model name' | sed 's/Model name:[[:space:]]*//')"
    echo "reference:     $REF_STATUS"
} | write_record "$RECORD_DIR/versions.txt"

echo
[ "$MISMATCH" -eq 0 ] || die "the install differs from the reference install (see section 8). Records were still written."
echo "== Done. Setup only: NOTHING HAS BEEN TRAINED and no jobs were submitted. =="
