"""Only a name. `infergrade.capability_index_definition`, in the package, is the index as data: how a definition file is read and checked.

Whatever imports this file by its name, as the other scripts and the tests do, gets that module itself.
"""
import sys
from pathlib import Path

SOURCE = str(Path(__file__).resolve().parents[1] / "python/runner-core/src")
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)
from infergrade import capability_index_definition as module  # noqa: E402

sys.modules[__name__] = module
