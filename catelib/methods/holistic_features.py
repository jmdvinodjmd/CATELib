"""Compatibility import for catelib.methods.static.structured.holistic_features."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("catelib.methods.static.structured.holistic_features")
