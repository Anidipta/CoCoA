import os
import shutil

from config import OUTPUT
from run_research import ROSTER, ready_checkpoint


def prefetch(start_at):
    first = next((index for index, entry in enumerate(ROSTER) if entry[0] == start_at), None)
    if first is None:
        raise ValueError(f"Unknown start checkpoint: {start_at}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    failures = []
    for repo, revision, _ in ROSTER[first:]:
        # Keep space for a checkpoint's downloaded parts, assembled copy and active evaluation files.
        if shutil.disk_usage(OUTPUT).free < 20 * (1 << 30):
            raise RuntimeError("Less than 20 GiB remains on the workspace volume")
        print(f"Preparing pinned checkpoint {repo} at {revision}", flush=True)
        try:
            path = ready_checkpoint(repo, revision)
        except (OSError, RuntimeError, ValueError) as error:
            failures.append(repo)
            print(f"Checkpoint unavailable: {repo} ({type(error).__name__})", flush=True)
        else:
            print(f"Pinned checkpoint available: {path}", flush=True)
    if failures:
        raise RuntimeError(f"Prefetch incomplete for: {', '.join(failures)}")


if __name__ == "__main__":
    prefetch(os.environ.get("COCOA_PREFETCH_FROM", ROSTER[0][0]))
