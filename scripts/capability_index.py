#!/usr/bin/env python3
"""Run the capability index for one model file on this machine (experimental candidate).

  python3 scripts/capability_index.py plan   --model spark-x2.6-4b --tier standard
  python3 scripts/capability_index.py run    --model spark-x2.6-4b --tier standard
  python3 scripts/capability_index.py report --output index-runs/spark-x2.6-4b-q4_k_m-standard
  python3 scripts/capability_index.py compare index-runs/model-a-standard index-runs/model-b-standard

Only an entry point. The run is `infergrade.capability_index`, in the package, so that an installed Runner has it
too: there the same commands are `infergrade capability-index plan` and so on. Whatever imports this file by its
name, as the other scripts and the tests do, gets that module itself. See docs/capability_index_run.md.
"""
import sys
from pathlib import Path

SOURCE = str(Path(__file__).resolve().parents[1] / "python/runner-core/src")
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)
from infergrade import capability_index as run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run.main(by_hand=True))
sys.modules[__name__] = run
