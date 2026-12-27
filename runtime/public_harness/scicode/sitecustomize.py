"""Says on standard output when the harness's `process_data` is loaded. Python loads this file by itself at every start.

The harness appends its tests to the model's code and looks only at how the program ends, so code that ends it
first passes untested. The first thing its tests do is load that module. Without the line, the program ended
before that. With it, the tests were reached, which does not show that all of them ran. The scorer does not read
standard output, and this changes no import, no exit status and no test.
"""
import os
import sys


class _Announce:
    def find_spec(self, name, path=None, target=None):
        if name == "process_data":
            try:
                os.write(1, b"infergrade: the harness's process_data is loaded\n")
            except OSError:
                pass
        return None  # the ordinary search goes on


sys.meta_path.insert(0, _Announce())
