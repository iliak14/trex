import typer

from .canon import canonicalize_min
from .convert_mol2 import ConvertConfig, convert_and_pretty
from .parse_min import parse_trex_min, pretty_trex_min
from .registry import Registry
from .validate import validate_min

app = typer.Typer(help="T-REX notation tools")


@app.command()
def validate(s: str):
    t = parse_trex_min(s)
    for level, msg in validate_min(t):
        typer.echo(f"[{level}] {msg}")
    typer.echo(pretty_trex_min(t))


@app.command()
def canonicalize(
    s: str,
    registry: str = typer.Option(None, "--registry", "-r", help="Ligand registry YAML (optional)"),
):
    reg = Registry.resolve(registry)
    from .parse_min import parse_trex_min, pretty_trex_min

    t = canonicalize_min(parse_trex_min(s), reg)
    typer.echo(pretty_trex_min(t))


@app.command()
def convert(
    mol2: str = typer.Argument(..., help="Input MOL2 file"),
    registry: str = typer.Option(None, "--registry", "-r", help="Ligand registry YAML (optional)"),
    angle_trans: float = typer.Option(150.0, help="Angle (deg) >= this is trans"),
    angle_cis: float = typer.Option(120.0, help="Angle (deg) <= this is strongly cis (diagnostic)"),
    no_obabel: bool = typer.Option(False, help="Skip Open Babel pre-pass"),
    metal: str = typer.Option(None, help="Override metal symbol in header"),
    ox: int = typer.Option(None, help="Override oxidation state in header"),
    spin: int = typer.Option(None, help="Override spin S in header"),
):
    """Convert a MOL2 file to a canonical T-REX-min string."""
    cfg = ConvertConfig(
        angle_trans=angle_trans,
        angle_cis=angle_cis,
        prefer_obabel=not no_obabel,
        metal_override=metal,
        ox_override=ox,
        spin_override=spin,
    )
    # convert_and_pretty still takes a path; it will resolve internally
    s = convert_and_pretty(mol2, registry, cfg=cfg)
    typer.echo(s)


def main():
    app()


if __name__ == "__main__":
    main()
