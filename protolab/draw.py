"""2D depiction of a molecule with its pKa sites marked."""

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

ACID = (1.0, 0.56, 0.60)   # pink
BASE = (0.33, 0.85, 0.78)  # teal
BOTH = (1.0, 0.72, 0.35)   # amber


def sites_svg(data, mol_no_h, width=760, height=440, dark=True, selected_keys=None):
    """Draw the molecule, ringing each real site and labelling it with its pKa."""
    from .pka import site_key

    mol = Chem.Mol(mol_no_h)
    AllChem.Compute2DCoords(mol)

    by_atom = {}
    for site in data["sites"]:
        if site.get("likely_false_positive"):
            continue
        by_atom.setdefault(site["heavy_atom_idx"], []).append(site)

    highlight_atoms, colors = [], {}
    for atom_idx, atom_sites in by_atom.items():
        highlight_atoms.append(atom_idx)
        kinds = {s["acid_or_base"] for s in atom_sites}
        colors[atom_idx] = BOTH if kinds == {"Acid", "Base"} else (ACID if "Acid" in kinds else BASE)
        labels = []
        for s in sorted(atom_sites, key=lambda s: s["acid_or_base"]):
            mark = "*" if selected_keys and site_key(s) in selected_keys else ""
            labels.append(f"{s['acid_or_base'][0]}:{s['pKa']:.1f}{mark}")
        mol.GetAtomWithIdx(atom_idx).SetProp("atomNote", ", ".join(labels))

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.atomHighlightsAreCircles = True
    options.highlightRadius = 0.5
    options.annotationFontScale = 0.75
    options.clearBackground = False
    if dark:
        options.setAtomPalette({-1: (0.94, 0.96, 1.0), 7: (0.55, 0.70, 1.0), 8: (1.0, 0.45, 0.40),
                                16: (1.0, 0.82, 0.30), 9: (0.21, 0.82, 0.77), 17: (0.35, 0.85, 0.45),
                                35: (0.90, 0.55, 0.35), 53: (0.70, 0.55, 0.95)})
    drawer.DrawMolecule(mol, highlightAtoms=highlight_atoms, highlightAtomColors=colors, highlightBonds=[])
    drawer.FinishDrawing()
    return drawer.GetDrawingText()
