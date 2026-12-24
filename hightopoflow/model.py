"""Public model interface. Construction requires an external autoencoder checkpoint."""
from .models.conditional_model import HighTopoFlow

__all__ = ["HighTopoFlow"]
