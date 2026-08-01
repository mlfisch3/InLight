"""Stub for pympler, which utils/array_tools.py imports but never uses on any live path.

pympler is not in requirements.txt and is not installed in the project venv, so the
import would fail before any of the numeric code could run. The one reference to it
(`asizeof.asizeof`) sits behind a commented-out line.
"""


class _ASizeOf:
    @staticmethod
    def asizeof(*_args, **_kwargs):
        return 0


asizeof = _ASizeOf()
