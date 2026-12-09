"""Print and save the Python, platform and library versions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.utils import write_versions

write_versions(Path(__file__).resolve().parents[1] / "results")
