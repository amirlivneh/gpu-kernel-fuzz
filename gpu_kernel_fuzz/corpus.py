"""Persistent corpus: interesting cases kept between runs.

A case is kept when it is a minimized finding, or when it adds coverage:

- Under Triton's CPU interpreter ("interpreter" feedback), coverage is what
  the kernel and its host wrapper actually executed: line transitions with
  loop hit counts, and full/partial/empty mask patterns per load/store site
  (see coverage.py). A passing case is kept if it shows a feature no earlier
  case showed. Features are not stored; replaying the corpus rebuilds them.
- Elsewhere ("input-class" feedback, e.g. on a GPU), coverage is the input
  class: dtype x layout x value distribution x per-dim size class.
 Every run replays the whole corpus before fuzzing, so a
case that passed yesterday and fails today is reported as a regression in
the upstream commit under test.

Layout: <corpus_dir>/<project>/<target>.jsonl, one JSON object per line:
{"case": {...}, "reason": "coverage" | "finding", "key": "...", "new_features": N}
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .case import Case


def coverage_key(case: Case) -> str:
    parts = [case.dtype, case.layout, case.values]
    for name, value in sorted(case.dims.items()):
        if value <= 2:
            cls = "tiny"
        elif value & (value - 1) == 0:
            cls = "pow2"
        elif value % 16 == 0:
            cls = "aligned16"
        else:
            cls = "ragged"
        parts.append(f"{name}={cls}")
    return "|".join(parts)


class Corpus:
    def __init__(self, root: Path | None, project: str, target: str, max_entries: int = 1000):
        self.path = (root / project / f"{target}.jsonl") if root else None
        self.max_entries = max_entries
        self.entries: list[dict] = []
        self.keys: set[str] = set()
        self.added = 0
        # Union of interpreter coverage features seen so far.
        self.features: set = set()
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    Case(**entry["case"])
                except Exception:  # noqa: BLE001 - skip entries from an older schema
                    continue
                self.entries.append(entry)
                self.keys.add(entry.get("key", ""))

    def cases(self) -> list[tuple[Case, str]]:
        return [(Case(**e["case"]), e.get("reason", "coverage")) for e in self.entries]

    def consider(self, case: Case, reason: str = "coverage") -> bool:
        key = coverage_key(case) if reason == "coverage" else f"finding|{case.to_json()}"
        if key in self.keys or len(self.entries) >= self.max_entries:
            return False
        self.entries.append({"case": asdict(case), "reason": reason, "key": key})
        self.keys.add(key)
        self.added += 1
        return True

    def consider_features(self, case: Case, features) -> bool:
        """Keep a passing case if it shows interpreter coverage not seen before."""
        new = set(features) - self.features
        self.features.update(features)
        if not new or len(self.entries) >= self.max_entries:
            return False
        digest = hashlib.sha1(repr(sorted(map(repr, new))).encode()).hexdigest()[:16]
        key = f"interpreter|{digest}"
        if key in self.keys:
            return False
        self.entries.append({"case": asdict(case), "reason": "coverage", "key": key, "new_features": len(new)})
        self.keys.add(key)
        self.added += 1
        return True

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in self.entries))
