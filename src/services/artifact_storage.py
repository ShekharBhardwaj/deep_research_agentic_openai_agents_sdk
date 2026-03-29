from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# TODO STEP 1: Initialize base runs directory and ensure parent paths exist.
# TODO STEP 2: Create per-run directory for each artifact save operation.
# TODO STEP 3: Persist text artifacts with readable suffixes.
# TODO STEP 4: Persist structured payloads as JSON with stable formatting.
# TODO STEP 5: Keep writes simple/local-first for MVP observability.


class LocalArtifactStorage:
    """
    Simple local storage for run artifacts under runs/<run_id>/.
    """

    def __init__(self, base_dir: str | Path = "runs") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    async def save(self, run_id: str, name: str, payload: Any) -> None:
        run_dir = self.base_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(payload, str):
            suffix = ".md" if name.endswith("_markdown") else ".txt"
            target = run_dir / f"{name}{suffix}"
            target.write_text(payload, encoding="utf-8")
            return

        target = run_dir / f"{name}.json"
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True, default=str),
            encoding="utf-8",
        )
