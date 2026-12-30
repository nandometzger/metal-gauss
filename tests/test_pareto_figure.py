"""The README's figure reads the same results as its tables, in the same colours
as the timelapse."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import readme_tables as rt  # noqa: E402
from bench.compare import plot_pareto_scenes as fig  # noqa: E402


def test_the_figure_reads_what_the_tables_read():
    """Every column of the budget table, plus metal-gauss's December defaults
    from the speed table: the figure is also the equal-time chart."""
    drawn = {}
    for s in fig.SERIES:
        drawn.setdefault(s.column, []).append((s.sweep, s.impl))
    assert drawn == {c: src for c, src in rt.FRONT + [rt.PREVIOUS]}


def test_the_previous_defaults_are_drawn_dashed_in_metal_gauss_blue():
    mg = next(s for s in fig.SERIES if s.column == "metal-gauss")
    dec = next(s for s in fig.SERIES if s.column == rt.PREVIOUS[0])
    assert dec.dashed and not mg.dashed
    assert (dec.light, dec.dark) == (mg.light, mg.dark)


def test_lichtfeld_is_labelled_a_dev_build():
    assert any(s.label == "LichtFeld Studio (dev)" for s in fig.SERIES)


def test_each_trainer_keeps_its_timelapse_colour():
    from bench.compare import render_timelapse_gif as gif
    key = {"metal-gauss": "metal-gauss", rt.PREVIOUS[0]: "metal-gauss", "spirula": "spirula",
           "LichtFeld (dev)": "lichtfeld", "msplat": "msplat", "Brush": "brush"}
    for s in fig.SERIES:
        r, g, b = gif.COL[key[s.column]]
        assert s.dark.lower() == f"#{r:02x}{g:02x}{b:02x}"


def test_the_svg_has_every_series_and_follows_the_theme(tmp_path):
    out = tmp_path / "f.svg"
    fig.main(["--out", str(out)])
    svg = out.read_text()
    assert "prefers-color-scheme: dark" in svg
    for s in fig.SERIES:
        assert f">{s.label}</text>" in svg


def test_dark_mode_colours_come_after_the_light_ones(tmp_path):
    """Same specificity, so the later rule wins: written after the @media block,
    the light colours overrode the dark ones for every reader in dark mode."""
    out = tmp_path / "f.svg"
    fig.main(["--out", str(out)])
    svg = out.read_text()
    media = svg.index("@media (prefers-color-scheme: dark)")
    for i, s in enumerate(fig.SERIES):
        assert svg.index(f".s{i}{{stroke:{s.light}") < media < svg.index(f".s{i}{{stroke:{s.dark}")


def test_the_forest_plot_draws_the_margin_table(tmp_path):
    from bench.compare import plot_margin
    out = tmp_path / "m.svg"
    plot_margin.main(["--out", str(out)])
    svg = out.read_text()
    rows = rt.margin_rows()
    assert any(r["label"] == "LichtFeld Studio (dev)" for r in rows)
    for r in rows:
        assert f'{r["m"]:+.2f}  ({r["won"]}/8)' in svg
    media = svg.index("@media (prefers-color-scheme: dark)")
    colour = {s.column: s for s in fig.SERIES}
    for i, col in enumerate(plot_margin.COLUMNS):
        s = colour[col]
        assert svg.index(f".c{i}{{stroke:{s.light}") < media < svg.index(f".c{i}{{stroke:{s.dark}")
