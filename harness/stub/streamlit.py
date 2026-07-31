"""Minimal Streamlit stand-in, so the unmodified utils/ modules import headless.

Every module under utils/ does `import streamlit as st` at import time and reaches for
`st.session_state` inside its functions. The production code is therefore not importable
outside a Streamlit process. Rather than change it - it is the oracle for this port and
must stay untouched - this supplies just enough of the module for the import to succeed
and for the session-state plumbing to work.

Put this directory first on sys.path and `import streamlit` resolves here.
"""


class _SessionState(dict):
    """Attribute access over a dict, which is the only Streamlit behaviour used."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        del self[name]


session_state = _SessionState()


def _noop(*_args, **_kwargs):
    return None


# The utils/ modules only ever touch session_state, but a stray call should not explode.
def __getattr__(name):
    return _noop
