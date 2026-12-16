"""Central configuration: paths, column names, defaults."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "Data_for_UCI_named.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# 4-node star grid: node 1 = producer (centre), nodes 2-4 = consumers.
TAU = [f"tau{i}" for i in range(1, 5)]   # reaction times of participants (s)
P = [f"p{i}" for i in range(1, 5)]       # nominal power (+ produced / - consumed)
G = [f"g{i}" for i in range(1, 5)]       # price-elasticity coefficients (gamma)
RAW_FEATURES = TAU + P + G               # 12 raw inputs
TARGET_CONT = "stab"                     # max real part of characteristic root
TARGET_LABEL = "stabf"                   # "stable" / "unstable"

# p1 = -(p2 + p3 + p4) exactly (energy balance) -> perfectly collinear, dropped.
MODEL_FEATURES = [c for c in RAW_FEATURES if c != "p1"]  # 11 inputs

CONSUMER_NODES = (2, 3, 4)
POSITIVE_CLASS = "unstable"  # label 1 = unstable (the event we must catch)

SEEDS = [42, 7, 123, 2024, 31337]
TEST_SIZE = 0.20
VAL_SIZE = 0.10
