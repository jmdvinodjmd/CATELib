"""Compatibility import for catelib.methods.static.meta.sklearn_s_learner."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("catelib.methods.static.meta.sklearn_s_learner")
