"""2D depiction of a molecule with its pKa sites called out.

RDKit can write a pKa next to an atom with `atomNote`, but it places the text
close to the atom, where it runs into element labels such as OH and can fall
outside the drawing area. Here the molecule is drawn on its own and each site
gets a badge placed in free space, joined to its atom by a leader line. The
viewBox is then widened to contain every badge, so nothing is ever clipped.
"""

import math
import re

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

# One source of truth for the site colours: app.py reads these for the legend.
COLORS = {
    "Acid": "#C23B5C",   # rose
    "Base": "#0E8276",   # teal
    "Both": "#7A5AA8",   # violet
}
SURFACE = "#FFFFFF"
INK = "#16222F"

# Element colours tuned for a light background; RDKit's defaults are made for black.
ATOM_PALETTE = {
    -1: (0.09, 0.13, 0.18),   # carbon and anything unlisted
    7: (0.15, 0.33, 0.62),    # N
    8: (0.72, 0.17, 0.17),    # O
    9: (0.11, 0.49, 0.44),    # F
    15: (0.76, 0.42, 0.10),   # P
    16: (0.64, 0.49, 0.06),   # S
    17: (0.18, 0.47, 0.24),   # Cl
    35: (0.55, 0.30, 0.15),   # Br
    53: (0.42, 0.26, 0.60),   # I
}

# Badge geometry is derived from the bond length, so a badge keeps the same visual
# weight next to a small molecule and a crowded one.
BADGE_RATIO = 0.46      # badge height as a fraction of a bond
BADGE_MIN, BADGE_MAX = 15.0, 23.0
FONT = ("ui-sans-serif, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', "
        "Arial, sans-serif")


def _hex_to_rgb(value):
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _rect(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _overlap(a, b):
    """Area the two rectangles share."""
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    return dx * dy if dx > 0 and dy > 0 else 0.0


def _distance_to_rect(point, rect):
    px, py = point
    dx = max(rect[0] - px, 0.0, px - rect[2])
    dy = max(rect[1] - py, 0.0, py - rect[3])
    return math.hypot(dx, dy)


def _badge_metrics(step):
    """(height, horizontal padding, character width, font size) for this drawing."""
    h = min(BADGE_MAX, max(BADGE_MIN, step * BADGE_RATIO))
    return h, h * 0.42, h * 0.335, h * 0.60


def _place(anchor, away, label_w, badge_h, points, taken, step):
    """Find a clear spot for one badge.

    Tries directions fanning out from `away` (the direction pointing out of the
    molecule) at two distances, and keeps the one that stays furthest from the
    atoms already drawn and from the badges already placed.
    """
    ax, ay = anchor
    base = math.atan2(away[1], away[0])
    best, best_cost = None, None
    for i in range(25):
        turn = ((i + 1) // 2) * math.radians(15) * (1 if i % 2 else -1)
        angle = base + turn
        for reach in (1.25, 1.75, 2.3):
            cx = ax + math.cos(angle) * step * reach
            cy = ay + math.sin(angle) * step * reach
            rect = _rect(cx, cy, label_w, badge_h)
            cost = abs(turn) * 14.0 + (reach - 1.25) * 26.0
            for other in taken:
                cost += _overlap(rect, other) * 0.6
            for point in points:
                clear = _distance_to_rect(point, rect)
                want = badge_h * 0.62
                if clear < want:
                    cost += (want - clear) ** 2
            if best_cost is None or cost < best_cost:
                best, best_cost = (cx, cy, rect), cost
        if best_cost is not None and best_cost < 1.0:
            break
    return best


def sites_svg(data, mol_no_h, selected_keys=None, width=720, height=420):
    """Return an inline SVG: the structure, with a badge on every real site."""
    from .pka import site_key

    selected_keys = selected_keys or set()
    mol = rdMolDraw2D.PrepareMolForDrawing(Chem.Mol(mol_no_h))
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)

    shown = [s for s in data["sites"] if not s.get("likely_false_positive")]
    kinds = {}
    for site in shown:
        kinds.setdefault(site["heavy_atom_idx"], set()).add(site["acid_or_base"])
    ring_color = {idx: COLORS["Both" if len(k) > 1 else next(iter(k))]
                  for idx, k in kinds.items()}

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.padding = 0.08          # the badges get their own room below
    options.bondLineWidth = 2
    options.setAtomPalette(ATOM_PALETTE)
    # RDKit's own highlights are solid discs that swallow the element label, so the
    # rings are drawn here instead, behind the structure.
    drawer.DrawMolecule(mol)

    points = []
    for idx in range(mol.GetNumAtoms()):
        p = drawer.GetDrawCoords(idx)
        points.append((p.x, p.y))

    lengths = [math.dist(points[b.GetBeginAtomIdx()], points[b.GetEndAtomIdx()])
               for b in mol.GetBonds()]
    step = sorted(lengths)[len(lengths) // 2] if lengths else 30.0
    ring_r = 0.34 * step
    badge_h, badge_pad, char_w, font_size = _badge_metrics(step)

    badges, taken = [], []
    for site in sorted(shown, key=lambda s: (-s["pKa"],)):
        idx = site["heavy_atom_idx"]
        anchor = points[idx]
        neighbours = [points[n.GetIdx()] for n in mol.GetAtomWithIdx(idx).GetNeighbors()]
        if neighbours:
            mx = anchor[0] - sum(p[0] for p in neighbours) / len(neighbours)
            my = anchor[1] - sum(p[1] for p in neighbours) / len(neighbours)
        else:
            mx, my = 0.0, -1.0
        norm = math.hypot(mx, my) or 1.0
        away = (mx / norm, my / norm)

        label = f"{site['acid_or_base'][0]} {site['pKa']:.1f}"
        label_w = badge_pad * 2 + char_w * len(label)
        spot = _place(anchor, away, label_w, badge_h, points, taken, step)
        cx, cy, rect = spot
        taken.append(rect)
        kind = "Both" if len(kinds[idx]) > 1 else site["acid_or_base"]
        badges.append({
            "x": cx, "y": cy, "w": label_w, "rect": rect, "label": label,
            "color": COLORS[kind], "anchor": anchor,
            "applied": site_key(site) in selected_keys,
        })

    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    # Fit the canvas to what was actually drawn: the atoms, with room for their
    # element labels, plus every badge. Cropping the slack left by the fixed
    # drawing area makes the structure as large as the card allows, and the union
    # with the badge rectangles means nothing can be cut off.
    reach = step * 1.15  # covers labels such as "H2N" that stick out past the atom
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, y0 = min(xs) - reach, min(ys) - reach
    x1, y1 = max(xs) + reach, max(ys) + reach
    margin = max(12.0, badge_h * 0.7)
    for badge in badges:
        r = badge["rect"]
        x0, y0 = min(x0, r[0] - margin), min(y0, r[1] - margin)
        x1, y1 = max(x1, r[2] + margin), max(y1, r[3] + margin)

    rings = []
    for idx, color in ring_color.items():
        x, y = points[idx]
        rings.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{ring_r:.1f}" fill="{color}" '
                     f'fill-opacity="0.09" stroke="{color}" stroke-opacity="0.85" stroke-width="1.6"/>')

    parts = []
    for badge in badges:
        ax, ay = badge["anchor"]
        dx, dy = badge["x"] - ax, badge["y"] - ay
        norm = math.hypot(dx, dy) or 1.0
        sx, sy = ax + dx / norm * ring_r, ay + dy / norm * ring_r
        parts.append(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{badge["x"]:.1f}" '
                     f'y2="{badge["y"]:.1f}" stroke="{badge["color"]}" stroke-width="1.2" '
                     f'stroke-dasharray="3.5 2.5" opacity="0.8"/>')
    for badge in badges:
        r, color = badge["rect"], badge["color"]
        fill, stroke, text = (color, color, "#FFFFFF") if badge["applied"] else (SURFACE, color, color)
        parts.append(
            f'<g><rect x="{r[0]:.1f}" y="{r[1]:.1f}" width="{badge["w"]:.1f}" '
            f'height="{badge_h:.1f}" rx="{badge_h * 0.26:.1f}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="1.3"/>'
            f'<text x="{badge["x"]:.1f}" y="{badge["y"] + font_size * 0.36:.1f}" '
            f'text-anchor="middle" font-family="{FONT}" font-size="{font_size:.1f}" '
            f'font-weight="600" fill="{text}" letter-spacing="0.2">{badge["label"]}</text></g>')

    svg = svg.replace("<!-- END OF HEADER -->", "<!-- END OF HEADER -->\n" + "\n".join(rings), 1)
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
    svg = re.sub(r"\s(?:width|height)='[^']*'", "", svg, count=2)
    svg = re.sub(r"viewBox='[^']*'",
                 f"viewBox='{x0:.1f} {y0:.1f} {x1 - x0:.1f} {y1 - y0:.1f}' "
                 f"style='width:100%;height:auto;display:block'", svg)
    return svg.replace("</svg>", "\n".join(parts) + "</svg>")
