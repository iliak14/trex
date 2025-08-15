from trex.parse_min import parse_trex_min, pretty_trex_min


def test_roundtrip():
    s = "Pt{+2}|L=[ nh3, nh3, cl, cl ]|MAP:{ (1,2), (3,4) }|G:S"
    t = parse_trex_min(s)
    assert t.metal == "Pt" and t.ox == 2 and t.G == "S"
    out = pretty_trex_min(t)
    assert "MAP:{" in out and "(1,2)" in out and "(3,4)" in out
