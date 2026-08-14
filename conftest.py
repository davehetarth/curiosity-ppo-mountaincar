"""Makes ``python -m pytest`` work from a clean checkout.

pytest inserts the directory containing this file onto ``sys.path``, so the
``curiosity_ppo`` and ``experiments`` packages import without an editable
install or a ``PYTHONPATH`` incantation.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
