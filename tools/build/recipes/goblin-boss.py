"""Goblin Boss (SRD 5.2.1): the goblin-warrior recipe, bigger, with an iron breastplate and a red cloak."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location("goblin_warrior", os.path.join(os.path.dirname(__file__), "goblin-warrior.py"))
_gw = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_gw)
LOOK = __doc__


def build(fast):
    return _gw.build(fast, variant="boss")
