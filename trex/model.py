# trex/model.py
from __future__ import annotations

from typing import List, Optional, Tuple, Literal

from pydantic import BaseModel, Field


# ---------------------- MINIMAL MODEL ---------------------- #
class TrexMin(BaseModel):
    """
    Minimal T-REX: no per-site atom lists, tokenized ligands only.
    """
    metal: str
    ox: int
    spin: Optional[int] = None
    ligands: List[str]
    pairs: List[Tuple[int, int]] = Field(default_factory=list)   # ligand-level pairs (1-based)
    singles: List[int] = Field(default_factory=list)             # ligand-level singletons (1-based)
    G: Optional[str] = None                                      # geometry flag (e.g., S, O, TBP, SPY, etc.)
    lig_hashes: Optional[List[str]] = None                       # optional structural hashes used for canonical tiebreaks

    def cn(self) -> int:
        """Coordination number = number of ligand sites."""
        return len(self.ligands)


# ---------------------- FULL MODEL ------------------------- #
class LigandPayload(BaseModel):
    """
    One ligand's textual payload. Use one of:
      - kind="SMILES"  -> text = canonical SMILES
      - kind="SELFIES" -> text = SELFIES string
      - kind="INCHI"   -> text = InChI string
      - kind="TOKEN"   -> text = registry token (e.g., 'bpy', 'cl', 'nh3')
    """
    kind: Literal["SMILES", "SELFIES", "INCHI", "TOKEN"]
    text: str


class MapSite(BaseModel):
    """
    A specific coordination site on a given ligand:
      - lig   : 1-based ligand index referring into TrexFull.ligands
      - atoms : 1-based *local* atom indices within that ligand's payload
                (for SMILES these track atom-map remaps when available).
    """
    lig: int
    atoms: List[int] = Field(default_factory=list)


class TrexFull(BaseModel):
    """
    Full T-REX: per-site atoms + explicit payloads per ligand.
    """
    metal: str
    ox: int
    spin: Optional[int] = None
    ligands: List[LigandPayload]
    pairs: List[Tuple[MapSite, MapSite]] = Field(default_factory=list)  # site-level pairs
    singles: List[MapSite] = Field(default_factory=list)                # site-level singletons
    G: Optional[str] = None
    X: Optional[str] = None  # reserved for future central chirality/aux flags

    def cn(self) -> int:
        """Coordination number = number of sites = 2*len(pairs) + len(singles)."""
        return 2 * len(self.pairs) + len(self.singles)


# In some import orders, Pydantic v2 wants an explicit rebuild
LigandPayload.model_rebuild()
MapSite.model_rebuild()
TrexFull.model_rebuild()
TrexMin.model_rebuild()

__all__ = ["TrexMin", "LigandPayload", "MapSite", "TrexFull"]
