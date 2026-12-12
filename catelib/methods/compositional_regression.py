"""Compatibility import for catelib.methods.static.structured.compositional_regression."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("catelib.methods.static.structured.compositional_regression")
