from pydantic import BaseModel


class TrexMin(BaseModel):
    metal: str
    ox: int
    spin: int | None = None
    ligands: list[str]
    pairs: list[tuple[int, int]] = []
    singles: list[int] = []
    G: str | None = None
    X: str | None = None

    def cn(self) -> int:
        return 2 * len(self.pairs) + len(self.singles)
