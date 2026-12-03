"""Find the last completed recording of a lesson on this computer."""

import re
from pathlib import Path
from uuid import uuid4

RUNS = Path(__file__).resolve().parent / "runs"


def check_name(name: str) -> None:
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,35}[a-z0-9]", name):
        raise ValueError("Use 2–37 lowercase letters, digits or hyphens for the run name.")


def fresh_id(name: str) -> str:
    """Give each live take its own Job names and bucket folder."""
    check_name(name)
    if name == "course-example":
        raise ValueError("Use a personal run name for a live take.")
    return f"{name[:24]}-{uuid4().hex[:12]}"


def remember_run(lesson: str, name: str, folder: Path) -> None:
    """Publish the local replay only after its report and pictures are ready."""
    check_name(name)
    report = (folder / "summary.json").resolve(strict=True)
    pointer = RUNS / "replays" / lesson / name
    pointer.parent.mkdir(parents=True, exist_ok=True)
    temp = pointer.with_suffix(f".{uuid4().hex}.tmp")
    temp.write_text(str(report.relative_to(RUNS.resolve())))
    temp.replace(pointer)


def previous_report(lesson: str, name: str) -> Path:
    check_name(name)
    examples = {"3.3": "batch-costs", "3.4": "run-limits"}
    if name == "course-example" and lesson in examples:
        report = RUNS.parent.parent / "assets" / examples[lesson] / "recording.json"
    else:
        pointer = RUNS / "replays" / lesson / name
        if not pointer.is_file():
            raise FileNotFoundError(
                f"No completed take for lesson {lesson}, '{name}', on this computer. "
                "Finish the notebook once with LIVE = True, or select a name you recorded."
            )
        report = RUNS / pointer.read_text()
    print("Replaying", report)
    return report.resolve(strict=True)
