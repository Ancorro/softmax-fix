#!/usr/bin/env bash
# Install from PyPI only (Python 3.12). Tests run on CPU.
set -euo pipefail
python -m pip install 'torch>=2.4' 'numpy>=1.26' 'matplotlib>=3.8' 'pytest>=8'
