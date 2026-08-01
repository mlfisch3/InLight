"""Stub for pandas.

utils/io_tools.py imports it without using it; utils/session.py uses it only to record a
`state_history` table for the debug expander in the UI. Neither touches the numeric
path, and pandas is not installed in the project venv, so this supplies the shape of the
API rather than the behaviour.
"""

import sys


class _Display:
    width = sys.maxsize
    max_colwidth = 9999
    colheader_justify = "center"
    max_rows = 500


class _Options:
    display = _Display()


options = _Options()


class DataFrame:
    def __init__(self, data=None, **_kwargs):
        self.data = data or {}

    def reset_index(self, *_args, **_kwargs):
        return self

    def __len__(self):
        return 0

    def __repr__(self):
        return "<stub DataFrame>"


def concat(frames, *_args, **_kwargs):
    return frames[0] if frames else DataFrame()
