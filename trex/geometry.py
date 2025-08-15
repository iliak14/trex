from typing import Literal

Geometry = Literal["O", "S", "TBP", "SPY", "Td", "TP", "LP"]


def guess_geometry_from_counts(pairs: int, singles: int) -> Geometry:
    pat = (pairs, singles)
    mapping = {
        (3, 0): "O",
        (2, 0): "S",
        (1, 3): "TBP",
        (2, 1): "SPY",
        (0, 4): "Td",
        (0, 3): "TP",
        (1, 0): "LP",
    }
    if pat not in mapping:
        raise ValueError(f"out of scope for CN≤6: {pat}")
    return mapping[pat]
