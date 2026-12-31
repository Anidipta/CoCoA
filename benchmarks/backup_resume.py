import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import OUTPUT
from inference import cache_origin


def backup_predictions(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.resolve() == destination.resolve():
        raise ValueError("The backup must use a separate file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".sqlite", delete=False) as file:
        temporary = Path(file.name)
    try:
        with closing(sqlite3.connect(source, timeout=60)) as original:
            cache_origin(original, (source.parent / "checkpoints").resolve())
            with closing(sqlite3.connect(temporary)) as copy:
                original.backup(copy)
                if copy.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise RuntimeError("The prediction backup failed its SQLite consistency check")
                count = copy.execute("SELECT COUNT(*) FROM output").fetchone()[0]
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def main():
    destination = OUTPUT / "resume_backup" / "outputs.sqlite"
    count = backup_predictions(OUTPUT / "outputs.sqlite", destination)
    print(f"Saved and checked {count} cached predictions in {destination}", flush=True)


if __name__ == "__main__":
    main()
