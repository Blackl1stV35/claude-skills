"""Short test: python -X utf8 test_mlam_cluster_denoise_nco.py (any working directory).
Needs scipy and scikit-learn in addition to numpy (see the module docstring)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlam_cluster_denoise_nco as m  # noqa: E402

m._self_test()
