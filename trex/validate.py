from .model import TrexMin


def validate_min(t: TrexMin) -> list[tuple[str, str]]:
    issues = []
    n = len(t.ligands)
    for i, j in t.pairs:
        if not (1 <= i <= n and 1 <= j <= n):
            issues.append(("ERROR", "pair index out of range"))
    for i in t.singles:
        if not (1 <= i <= n):
            issues.append(("ERROR", "single index out of range"))
    if len(set(tuple(sorted(p)) for p in t.pairs)) != len(t.pairs):
        issues.append(("ERROR", "duplicate pair"))
    if t.cn() == 6 and len(t.pairs) == 3 and (t.G is None):
        issues.append(("WARN", "G missing; defaulting to O"))
    return issues
