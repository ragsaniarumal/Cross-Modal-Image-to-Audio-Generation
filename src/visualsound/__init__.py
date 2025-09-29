"""VisualSound: cross-modal image-to-audio conditioning."""
from .model import BridgeNet
from .losses import bridge_loss

__all__ = ["BridgeNet", "bridge_loss"]
