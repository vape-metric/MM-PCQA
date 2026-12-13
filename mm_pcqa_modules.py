"""The point network's helpers, ``utils/pointnet2_utils.py``, loaded from their file under a name
of their own: the authors' top-level name ``utils`` is common, and in a host process another
package can hold it (the CUTLASS DSL puts a regular package ``utils`` on ``sys.path``, which wins
over the fork's namespace package ``utils`` wherever it sits)."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

# The name the helpers are loaded under, and their file.
_NAME = "mm_pcqa_pointnet2_utils"
_FILE = Path(__file__).resolve().parent / "utils" / "pointnet2_utils.py"

_spec = spec_from_file_location(_NAME, _FILE)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load {_FILE} as a Python module")
POINTNET2_UTILS = module_from_spec(_spec)
sys.modules[_NAME] = POINTNET2_UTILS
_spec.loader.exec_module(POINTNET2_UTILS)
PointNetSetAbstraction = POINTNET2_UTILS.PointNetSetAbstraction
PointNetSetAbstractionMsg = POINTNET2_UTILS.PointNetSetAbstractionMsg
