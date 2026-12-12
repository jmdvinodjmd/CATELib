"""Compatibility import for catelib.methods.static.neural.cihsi_net."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("catelib.methods.static.neural.cihsi_net")
