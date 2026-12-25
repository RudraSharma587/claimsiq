"""Isolated ClaimsIQ stay-level SQL experiment. Default run is offline."""
import argparse
import json
import os
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GEMINI_MODEL", "gemini-3.5-flash-lite")
from app import guard, nl2sql
from app.db import Database
from scripts import eval_sql as evaluator

OUT = ROOT / "data" / "fix29"
TARGET = OUT / "experiment.duckdb"
