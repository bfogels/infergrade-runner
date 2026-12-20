"""Says on standard output when the harness's tests begin. Python loads this file by itself at every start.

The harness appends its tests to the model's code and looks only at how the program ends, so code that ends it
first passes untested. Its tests begin by loading `process_data`. The scorer does not read standard output.
This changes no import, no exit status and no test.
"""
import os
import sys


class _Announce:
    def find_spec(self, name, path=None, target=None):
        if name == "process_data":
            try:
                os.write(1, b"infergrade: the tests begin\n")
            except OSError:
                pass
        return None  # the ordinary search goes on


sys.meta_path.insert(0, _Announce())
