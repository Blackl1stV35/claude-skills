"""Short test: python -X utf8 test_purged_kfold.py (any working directory)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import purged_kfold as pk  # noqa: E402

pk._self_test()
