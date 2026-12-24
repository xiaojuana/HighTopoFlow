"""HighTopoFlow review-stage source distribution."""
__version__ = "0.1.0-review"


def __getattr__(name):
    if name == "HighTopoFlow":
        from .model import HighTopoFlow
        return HighTopoFlow
    raise AttributeError(name)
