# Sourced by the CPU job scripts. Keeps HOME inside the sandbox and installs
# the pinned requirements into it unless the container already provides them.
#   REQUIREMENTS=file.txt MODULES="mod1 mod2"
#   . ./cpu_env.sh
export HOME="$PWD/home"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$HOME"
if ! python3 -c "import $(echo "$MODULES" | tr ' ' ',')" 2>/dev/null; then
    echo "Installing $REQUIREMENTS into the sandbox"
    python3 -m pip install --user --no-cache-dir --quiet --no-warn-script-location -r "$REQUIREMENTS"
fi
python3 -c "import sys; print('python', sys.version.split()[0])"
