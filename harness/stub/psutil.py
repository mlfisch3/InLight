"""Stub for psutil.

utils/logging.py uses it only to print memory figures in a diagnostic helper that the
numeric path never calls. Not installed in the project venv.
"""

import resource


class Process:
    def __init__(self, _pid=None):
        pass

    @staticmethod
    def memory_info():
        # (rss, vms, ...) in bytes, so callers dividing by 2**20 get megabytes.
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (rss_kb * 1024, 0, 0, 0)


def virtual_memory():
    return (0, 0, 0.0, 0, 0)


def swap_memory():
    return (0, 0, 0, 0.0, 0)
