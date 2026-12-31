from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "runs"
SEEDS = (7, 19, 31)
BUDGETS = (1, 2, 3)
MAX_TEAM = 3
CHANNEL_THRESHOLD = 1.8
BOOTSTRAPS = 500
MILU_LANGUAGES = ("Hindi", "Tamil", "Bengali")
XQUAD_LANGUAGES = ("hi", "ta")
MILU_ALL = ("Bengali", "Gujarati", "Hindi", "Kannada", "Malayalam", "Marathi", "Odia",
            "Punjabi", "Tamil", "Telugu", "English")
XQUAD_ALL = ("as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te", "ur")
# Set COCOA_MODELS to a JSON list of model objects with name, checkpoint, cost and optional revision.
# COCOA_RUN accepts synthetic, xquad_lexical, xquad_neural, milu and local, separated by commas.
# Set COCOA_ROWS to a normalized JSONL file for local mode and COCOA_LIMIT to cap source items per language.
