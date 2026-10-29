"""Lets pytest import the BallCatch packages (ucb_ensemble_agent, environment, ...)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
