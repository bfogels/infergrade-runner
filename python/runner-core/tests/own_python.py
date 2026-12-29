"""The first line of a stand-in program that a test writes and starts, for the Python that runs the tests.

A `#!` line cannot name a Python whose path has a space in it, such as the one inside "InferGrade Runner.app", or a very long path.
So a stand-in starts as a shell script, whose first command replaces the shell with that Python on the same file. For Python those
lines are a string and do nothing. Write "#!%s\\n..." % LINE.
"""
import shlex
import sys

LINE = "/bin/sh\n''':'\nexec %s \"$0\" \"$@\"\n'''" % shlex.quote(sys.executable)
