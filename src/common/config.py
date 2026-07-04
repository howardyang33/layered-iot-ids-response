from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DATA_TAG = "multiclass_10000"

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"
LOGS_DIR = RESULTS_DIR / "logs"

TERMINAL_TABLES_DIR = TABLES_DIR / "terminal"
GATEWAY_TABLES_DIR = TABLES_DIR / "gateway"
CASCADE_TABLES_DIR = TABLES_DIR / "cascade"

TERMINAL_FIGURES_DIR = FIGURES_DIR / "terminal"
GATEWAY_FIGURES_DIR = FIGURES_DIR / "gateway"
CASCADE_FIGURES_DIR = FIGURES_DIR / "cascade"

TERMINAL_REPORT_DIR = TERMINAL_FIGURES_DIR / "report"
TERMINAL_APPENDIX_DIR = TERMINAL_FIGURES_DIR / "appendix"
GATEWAY_REPORT_DIR = GATEWAY_FIGURES_DIR / "report"
GATEWAY_APPENDIX_DIR = GATEWAY_FIGURES_DIR / "appendix"
CASCADE_REPORT_DIR = CASCADE_FIGURES_DIR / "report"
CASCADE_APPENDIX_DIR = CASCADE_FIGURES_DIR / "appendix"

TERMINAL_MODELS_DIR = MODELS_DIR / "terminal"
GATEWAY_MODELS_DIR = MODELS_DIR / "gateway"
CASCADE_MODELS_DIR = MODELS_DIR / "cascade"

RANDOM_STATE = 42
TEST_SIZE = 0.30
DEFAULT_CHUNK_SIZE = 200_000
MISSING_VALUE_DROP_THRESHOLD = 0.50

RAW_CLASSES = [
    "Benign",
    "DDoS",
    "DoS",
    "Recon",
    "Web-based",
    "Brute Force",
    "Spoofing",
    "Mirai",
]

BINARY_CLASSES = ["Benign", "Attack"]

RESPONSE_ACTIONS = [
    "Allow",
    "Flood_Control",
    "Recon_Block",
    "App_Auth_Protection",
    "Spoofing_Isolation",
]

TERMINAL_FEATURE_SETS = ["top5", "top10", "top20", "all"]
GATEWAY_FEATURE_SETS = ["top10", "top20", "all"]

TERMINAL_THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
GATEWAY_CONFIDENCE_THRESHOLDS = [0.50, 0.60, 0.70, 0.80]

CASCADE_COMBOS = [
    {
        "cascade_id": "C1",
        "terminal_model": "logistic_regression",
        "terminal_feature_set": "top20",
        "gateway_model": "lightgbm_base",
        "gateway_feature_set": "all",
        "description": "Safety-first lightweight linear terminal screening.",
    },
    {
        "cascade_id": "C2",
        "terminal_model": "shallow_decision_tree_depth5",
        "terminal_feature_set": "top20",
        "gateway_model": "lightgbm_base",
        "gateway_feature_set": "all",
        "description": "Main balanced proposal: lightweight terminal tree plus strong gateway.",
    },
    {
        "cascade_id": "C3",
        "terminal_model": "shallow_decision_tree_depth8",
        "terminal_feature_set": "top20",
        "gateway_model": "lightgbm_base",
        "gateway_feature_set": "all",
        "description": "Lower-load terminal variant with a slightly deeper shallow tree.",
    },
    {
        "cascade_id": "C4",
        "terminal_model": "small_random_forest",
        "terminal_feature_set": "top20",
        "gateway_model": "lightgbm_base",
        "gateway_feature_set": "all",
        "description": "Terminal performance upper-bound candidate.",
    },
    {
        "cascade_id": "C5",
        "terminal_model": "shallow_decision_tree_depth5",
        "terminal_feature_set": "top20",
        "gateway_model": "shallow_decision_tree_depth8",
        "gateway_feature_set": "top20",
        "description": "Lightweight gateway comparison.",
    },
    {
        "cascade_id": "C6",
        "terminal_model": "shallow_decision_tree_depth5",
        "terminal_feature_set": "top20",
        "gateway_model": "lightgbm_base",
        "gateway_feature_set": "top20",
        "description": "Gateway feature-compression comparison.",
    },
]


def ensure_runtime_dirs() -> None:
    for path in [
        RAW_DIR,
        PROCESSED_DIR,
        TERMINAL_TABLES_DIR,
        GATEWAY_TABLES_DIR,
        CASCADE_TABLES_DIR,
        TERMINAL_REPORT_DIR,
        TERMINAL_APPENDIX_DIR,
        GATEWAY_REPORT_DIR,
        GATEWAY_APPENDIX_DIR,
        CASCADE_REPORT_DIR,
        CASCADE_APPENDIX_DIR,
        TERMINAL_MODELS_DIR,
        GATEWAY_MODELS_DIR,
        CASCADE_MODELS_DIR,
        LOGS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
