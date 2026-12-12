#!/usr/bin/env bash
# ctranslate2 dlopens cuBLAS lazily; the nvidia wheels live outside the loader path.
# Run with the venv's python active, or set VENV_SITE to its site-packages.
V=${VENV_SITE:-$(python -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null)}
if [ -n "$V" ] && [ -d "$V/nvidia" ]; then
  export LD_LIBRARY_PATH=$(ls -d "$V"/nvidia/*/lib 2>/dev/null | tr '\n' ':')${LD_LIBRARY_PATH:-}
fi
