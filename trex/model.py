from __future__ import annotations

from pydantic import BaseModel


# trex/model.py
class TrexMin(BaseModel):
    metal: str
    ox: int = 0
    spin: int | None = None
    ligands: list[str]
    pairs: list[tuple[int, int]]
    singles: list[int]
    G: str | None = None
    X: str | None = None  # <-- add this back if you want the field
    lig_hashes: list[str] | None = None

    def cn(self) -> int:
        """Coordination number derived from MAP (pairs & singles)."""
        return 2 * len(self.pairs) + len(self.singles)
