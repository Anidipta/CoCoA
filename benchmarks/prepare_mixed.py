"""Cache only the neural model needed for the five-fold mixed comparison."""
import json

from config import OUTPUT
from run_research import ROSTER, model_config, ready_checkpoint
from inference import collect


def main():
    # Use the lexical export to keep questions, ordering and prompts identical.
    source = OUTPUT / "xquad_lexical_full" / "tasks.json"
    if not source.is_file():
        raise FileNotFoundError("Run the full XQuAD lexical baseline first.")
    rows = json.loads(source.read_text(encoding="utf-8"))
    if len(rows) != 15470 or len({row["group"] for row in rows}) != 1190:
        raise ValueError("The full study requires 1,190 source groups in 13 languages.")
    repo, revision, chat = ROSTER[0]
    if repo != "google/flan-t5-small":
        raise ValueError("The mixed study requires FLAN-T5-small.")
    checkpoint = ready_checkpoint(repo, revision)
    model = model_config(repo, revision, chat, checkpoint, "xquad")
    collect(rows, [model], OUTPUT / "outputs.sqlite", 1)
    print(f"Cached {repo} responses for {len(rows):,} questions.")


if __name__ == "__main__":
    main()
