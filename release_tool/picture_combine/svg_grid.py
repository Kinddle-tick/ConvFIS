"""Arrange existing SVG plots in a labelled grid using only the standard library."""

import argparse
import configparser
import xml.etree.ElementTree as ET
from pathlib import Path

from .. import PROJECT_ROOT


SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XLINK)


def _read_panel(path: Path, prefix: str):
    source = ET.parse(path).getroot()
    if source.tag != f"{{{SVG}}}svg" or "viewBox" not in source.attrib:
        raise ValueError(f"Expected an SVG with a viewBox in {path}")
    x, y, width, height = map(float, source.attrib["viewBox"].replace(",", " ").split())
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid SVG dimensions in {path}")

    # Matplotlib reuses IDs such as 'axes_1' and marker IDs in separate files.
    # Keep clip paths, markers and glyph references local to each embedded plot.
    for element in source.iter():
        for key, value in element.attrib.items():
            if key == "id":
                element.set(key, prefix + value)
            elif key in ("href", f"{{{XLINK}}}href") and value.startswith("#"):
                element.set(key, "#" + prefix + value[1:])
            elif "url(#" in value:
                element.set(key, value.replace("url(#", f"url(#{prefix}"))

    group = ET.Element("g", id=prefix.rstrip("_"))
    group.set("data-source", f"{path.parent.name}/{path.name}")
    group.extend(child for child in source if child.tag != f"{{{SVG}}}metadata")
    return group, x, y, width, height


def _label(svg, text, x, y, angle=0):
    transform = f"translate({x:g} {y:g}) rotate({angle})"
    label = ET.SubElement(svg, "text", transform=transform, fill="#111111")
    label.set("text-anchor", "middle")
    label.set("font-family", "DejaVu Sans, Arial, sans-serif")
    label.set("font-size", "10")
    label.text = text


def _compose(config: Path, panels: Path):
    layout = configparser.ConfigParser(interpolation=None)
    with config.open(encoding="utf-8") as stream:
        layout.read_file(stream)

    def fields(value):
        return [item.strip() for item in value.split("|")] if value else []

    rows = [fields(row) for row in layout["panels"].values()]
    if not rows or not rows[0]:
        raise ValueError(f"No panels specified in {config}")
    nrows, ncols = len(rows), len(rows[0])
    row_titles = fields(layout["figure"].get("row_titles"))
    col_titles = fields(layout["figure"].get("col_titles"))
    if (any(len(row) != ncols for row in rows)
            or (row_titles and len(row_titles) != nrows)
            or (col_titles and len(col_titles) != ncols)):
        raise ValueError(f"Inconsistent panel grid or titles in {config}")

    plots = [_read_panel(panels / name, f"panel_{r}_{c}_")
             for r, row in enumerate(rows) for c, name in enumerate(row)]
    cell_w = max(plot[3] for plot in plots)
    cell_h = max(plot[4] for plot in plots)
    left, top = (18 if row_titles else 0), (18 if col_titles else 0)
    width, height = left + ncols * cell_w, top + nrows * cell_h
    svg = ET.Element(f"{{{SVG}}}svg", width="172mm", height=f"{172 * height / width:.4f}mm",
                     viewBox=f"0 0 {width:.6f} {height:.6f}")
    ET.SubElement(svg, "title").text = layout["figure"]["title"]
    ET.SubElement(svg, "rect", width="100%", height="100%", fill="white")
    for r, title in enumerate(row_titles):
        _label(svg, title, 12, top + (r + 0.5) * cell_h, -90)
    for c, title in enumerate(col_titles):
        _label(svg, title, left + (c + 0.5) * cell_w, 13)
    for index, (group, x, y, w, h) in enumerate(plots):
        r, c = divmod(index, ncols)
        dx = left + c * cell_w + (cell_w - w) / 2 - x
        dy = top + r * cell_h + (cell_h - h) / 2 - y
        group.set("transform", f"translate({dx:.6f} {dy:.6f})")
        svg.append(group)
    return ET.ElementTree(svg)


def draw_figure(number: int, config_name: str):
    """Read a paper layout and save a single standalone, editable SVG."""
    default_panels = PROJECT_ROOT / "output" / "panels"
    intervals = "10s" if number == 3 else "6s, 10s and 20s"
    command = "python main_eval_compare_all.py" + (" --seconds 10" if number == 3 else "")
    parser = argparse.ArgumentParser(
        description=f"Assemble ConvFIS Figure {number} from the {intervals} comparison panels.",
        epilog=f"First generate the panels with the pretrained models:\n  {command}\n"
               "If you already have results, pass the comparison output directory to --panels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--panels", type=Path, default=default_panels,
                        help="Parent directory of the comparison results (default: output/panels).")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "figures",
                        help="Destination for the combined SVG.")
    args = parser.parse_args()
    config = PROJECT_ROOT / "configs" / config_name
    if not config.is_file():
        parser.error(f"Missing figure layout: {config}")
    try:
        figure = _compose(config, args.panels)
    except FileNotFoundError as error:
        if args.panels != default_panels:
            command += f' --output-dir "{args.panels}"'
        parser.error(
            f"Figure {number} requires the {intervals} comparison panels.\n"
            f"Missing panel: {error.filename}\n"
            f"First run the comparison with the pretrained models:\n  {command}\n"
            "Then rerun this script. For existing results, use --panels to select the comparison output directory."
        )
    output = args.output_dir / f"fig{number}.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.write(output, encoding="utf-8", xml_declaration=True)
    print(output)
    return output
