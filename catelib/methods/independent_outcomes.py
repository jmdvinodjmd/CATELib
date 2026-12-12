"""Compatibility import for catelib.methods.static.meta.independent_outcomes."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("catelib.methods.static.meta.independent_outcomes")
