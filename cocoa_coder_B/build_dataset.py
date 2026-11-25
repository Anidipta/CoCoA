import os

from config import MILU_ALL, MILU_LANGUAGES, OUTPUT, XQUAD_ALL, XQUAD_LANGUAGES
from dataset import milu_rows, write_rows, xquad_rows


def main():
    source = os.environ.get("COCOA_DATASET", "xquad")
    full = os.environ.get("COCOA_FULL_DATA") == "1"
    limit = int(os.environ.get("COCOA_LIMIT", "0")) or None
    if source == "xquad":
        rows = xquad_rows(XQUAD_ALL if full else XQUAD_LANGUAGES, OUTPUT / "source",
                          limit if full else limit or 180)
    elif source == "milu":
        rows = milu_rows(MILU_ALL if full else MILU_LANGUAGES, limit)
    else:
        raise ValueError(f"Unknown COCOA_DATASET: {source}")
    path = OUTPUT / "datasets" / f"{source}{'_full' if full else ''}.jsonl"
    write_rows(path, rows)
    print(f"{len(rows)} tasks -> {path}")


if __name__ == "__main__":
    main()
