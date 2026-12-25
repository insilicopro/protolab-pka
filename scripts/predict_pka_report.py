"""Predict ligand pKa with MolGpKa and generate visual Excel reports.

Usage:
    python predict_pka_report.py 1                                # ID 1 from ./ligands.smi
    python predict_pka_report.py 1 2 4                            # multiple IDs + summary_pka.xlsx
    python predict_pka_report.py all                              # all entries in ./ligands.smi
    python predict_pka_report.py ligands.smi 1                    # ID 1 from a specific .smi file
    python predict_pka_report.py ligands.smi all                  # all entries in a .smi file
    python predict_pka_report.py 4.sdf [website_ref.xlsx]         # from an SDF file
    python predict_pka_report.py "<SMILES>" [--name my_ligand]    # direct SMILES
    python predict_pka_report.py results/ligand4/ligand4_pka.json # rebuild Excel only

Options:
    --ph 7.4                   Target pH for ionization estimates (default: 7.4)
    --filter-false-positives   Exclude likely false-positive amide/(thio)urea NH base sites
    --prepare-sdf              Generate 3D energy-minimized SDF(s) protonated for target pH
    --name NAME                Output ligand name (for single ligand runs)
    --ref FILE                 MolGpKa website Excel export for validation/row ordering
"""
import argparse
import io
import json
import os
import sys
import warnings

import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font
from PIL import Image
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:  # import protolab/ when run from anywhere
    sys.path.insert(0, REPO)

IMAGE_SIZE = (350, 200)       # per-site image pixels rendered
SHOWN_SIZE = (245, 140)       # per-site image pixels displayed in Excel
OVERVIEW_SIZE = (750, 450)    # overview image pixels rendered
OVERVIEW_SHOWN = (600, 360)   # overview image displayed on Overview sheet
SUMMARY_THUMB = (300, 180)    # overview thumbnail in batch summary_pka.xlsx

COLORS = {
    "Acid": (1.0, 182 / 255, 193 / 255),  # pink
    "Base": (0.0, 1.0, 0.0),              # green
    "Both": (1.0, 0.85, 0.4),             # gold (atom is both acid and base)
}

# Chemically non-basic nitrogen patterns that MolGpKa's SMARTS rules can falsely flag as Base.
# Target atom is always at match index 0.
FALSE_POSITIVE_BASE_RULES = [
    (
        Chem.MolFromSmarts("[NX3][CX3](=[OX1,SX1])"),
        "Likely false positive (amide/(thio)urea/carbamate N)",
    ),
    (
        Chem.MolFromSmarts("[NX3][SX4](=[OX1])=[OX1]"),
        "Likely false positive (sulfonamide N)",
    ),
    (
        Chem.MolFromSmarts("[nX3;r5;H1]"),
        "Likely false positive (aromatic 5-ring NH, e.g. pyrrole/indole)",
    ),
    (
        Chem.MolFromSmarts("[NX3][PX4](=[OX1])"),
        "Likely false positive (phosphoramide N)",
    ),
]

_PREDICTOR = None


def load_predictor():
    """The vendored MolGpKa inference in protolab/molgpka/.

    This used to import from a MolGpKa checkout elsewhere on disk and chdir into it,
    because upstream resolves its SMARTS table relative to the working directory.
    The vendored copy resolves it from the package, so neither is needed.
    """
    global _PREDICTOR
    if _PREDICTOR is None:
        from protolab.molgpka.predict import predict_for_protonate
        _PREDICTOR = predict_for_protonate
    return _PREDICTOR


def default_smi_path():
    """Return ligands.smi in the current directory, or next to this script."""
    cwd_path = os.path.join(os.getcwd(), "ligands.smi")
    if os.path.exists(cwd_path):
        return cwd_path
    here_path = os.path.join(HERE, "ligands.smi")
    return here_path if os.path.exists(here_path) else None


def _is_valid_smiles(token):
    if not token:
        return False
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(token) is not None


def load_smi_table(smi_path):
    """Read a .smi file supporting both '<id> <SMILES>' and '<SMILES> <id>' formats."""
    table = {}
    seq = 0
    with open(smi_path) as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 1:
                if _is_valid_smiles(parts[0]):
                    seq += 1
                    table[str(seq)] = parts[0]
                continue

            first, second = parts[0], parts[1]
            first_ok = _is_valid_smiles(first)
            second_ok = _is_valid_smiles(second)
            if first_ok and not second_ok:
                table[second] = first
            elif second_ok and not first_ok:
                table[first] = second
            elif first_ok and second_ok:
                # Both parse (e.g., short token like 'C' or 'N' as ID): prefer longer as SMILES
                if len(first) >= len(second):
                    table[second] = first
                else:
                    table[first] = second
            # If neither parses (e.g., header line 'id smiles'), skip silently.
    return table


def ligand_name(key):
    return f"ligand{key}" if key.isdigit() else key


def read_input(sdf_path):
    """Return (name, SMILES) for the first molecule in the SDF.

    A numbered file listed in ligands.smi must match that entry, and its SMILES
    string is used. Any other file uses the SMILES derived from the SDF.
    """
    stem = os.path.splitext(os.path.basename(sdf_path))[0]
    sdf_mol = Chem.MolFromMolFile(sdf_path)
    if sdf_mol is None:
        sys.exit(f"RDKit could not read {sdf_path}")
    name = ligand_name(stem)

    table_path = default_smi_path()
    table = load_smi_table(table_path) if table_path else {}
    if stem not in table:
        print(f"{stem} is not in ligands.smi: using the structure from the SDF")
        return name, Chem.MolToSmiles(sdf_mol)

    def flat(mol):
        return Chem.MolToSmiles(mol, isomericSmiles=False)

    if flat(sdf_mol) != flat(Chem.MolFromSmiles(table[stem])):
        sys.exit(f"{sdf_path} does not match ligand {stem} in ligands.smi")
    return name, table[stem]


def false_positive_base_map(mol_no_h):
    """Map heavy-atom index -> FP reason for chemically non-basic N motifs."""
    fp_map = {}
    for pattern, reason in FALSE_POSITIVE_BASE_RULES:
        for match in mol_no_h.GetSubstructMatches(pattern):
            fp_map.setdefault(match[0], reason)
    return fp_map


def ionization_at_ph(kind, pka, ph):
    """Return (percent_ionized, state_label) using Henderson-Hasselbalch."""
    if kind == "Acid":
        frac = 1.0 / (1.0 + 10.0 ** (pka - ph))
        pct = 100.0 * frac
        if pct < 5.0:
            label = "Neutral"
        elif pct >= 95.0:
            label = "Deprotonated (-)"
        else:
            label = f"~{pct:.0f}% deprotonated"
    else:
        frac = 1.0 / (1.0 + 10.0 ** (ph - pka))
        pct = 100.0 * frac
        if pct < 5.0:
            label = "Neutral"
        elif pct >= 95.0:
            label = "Protonated (+)"
        else:
            label = f"~{pct:.0f}% protonated"
    return pct, label


def enrich_sites(data, ph):
    """Ensure every site has false-positive, pH-ionization, and proximity metadata."""
    mol_no_h = Chem.RemoveHs(Chem.MolFromMolBlock(data["molblock"], removeHs=False))
    fp_map = false_positive_base_map(mol_no_h)
    for site in data["sites"]:
        fp_reason = (
            fp_map.get(site["heavy_atom_idx"], "")
            if site["acid_or_base"] == "Base"
            else ""
        )
        site["likely_false_positive"] = bool(fp_reason)
        site["note"] = fp_reason
        pct, state = ionization_at_ph(site["acid_or_base"], site["pKa"], ph)
        site["pct_ionized"] = round(pct, 1)
        site["state_at_ph"] = state

    # Flag real basic sites that are close (<= 4 bonds) and both appreciably ionized at pH.
    active_bases = [
        s for s in data["sites"]
        if s["acid_or_base"] == "Base"
        and not s["likely_false_positive"]
        and s["pct_ionized"] >= 5.0
    ]
    for s1 in active_bases:
        i = s1["heavy_atom_idx"]
        for s2 in active_bases:
            j = s2["heavy_atom_idx"]
            if i == j:
                continue
            path = Chem.GetShortestPath(mol_no_h, i, j)
            if path and len(path) - 1 <= 4:
                s1["note"] = "Near another basic site (protonating one lowers neighbor pKa)"
                break

    return mol_no_h


def calculate_from_smiles(name, smiles, ph=7.4):
    """Predict pKa for a SMILES string, save the JSON, and return (data, json_path)."""
    warnings.filterwarnings("ignore", message=".*GlobalAttention.*")

    mol_in = Chem.MolFromSmiles(smiles)
    if mol_in is None:
        sys.exit(f"Invalid SMILES: {smiles}")

    predict = load_predictor()
    base, acid, mol = predict(mol_in)

    sites = []
    for kind, result in (("Acid", acid), ("Base", base)):
        for idx, pka in result.items():
            atom = mol.GetAtomWithIdx(idx)
            # Acid indices point to the ionizable H; report the atom carrying it.
            if atom.GetSymbol() == "H":
                atom = atom.GetNeighbors()[0]
            sites.append({
                "acid_or_base": kind,
                "pKa": float(pka),
                "atom_idx": idx,
                "heavy_atom_idx": atom.GetIdx(),
                "element": atom.GetSymbol(),
            })

    data = {
        "name": name,
        "smiles": smiles,
        "ph": ph,
        "molblock": Chem.MolToMolBlock(mol),
        "sites": sites,
    }
    enrich_sites(data, ph)

    out_dir = os.path.join(HERE, "results", name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}_pka.json")
    with open(out_path, "w") as handle:
        json.dump(data, handle, indent=2)

    print(f"\n=== {name} (pH {ph:g}) ===")
    for s in sites:
        flag = "  [FP?]" if s["likely_false_positive"] else ""
        print(
            f"{s['acid_or_base']:5s} {s['pKa']:5.1f}  "
            f"{s['element']}{s['heavy_atom_idx']:<3d}  "
            f"{s['state_at_ph']}{flag}"
        )
    print(f"Saved: {out_path}")
    return data, out_path


def calculate(sdf_path, name=None, ph=7.4):
    """Predict pKa for one SDF, save the JSON, and return (data, json_path)."""
    default_name, smiles = read_input(sdf_path)
    return calculate_from_smiles(name or default_name, smiles, ph=ph)


def draw_highlighted_atom(mol, atom_idx, color):
    drawer = rdMolDraw2D.MolDraw2DCairo(*IMAGE_SIZE)
    drawer.drawOptions().atomHighlightsAreCircles = True
    drawer.drawOptions().highlightRadius = 0.55
    drawer.DrawMolecule(
        mol,
        highlightAtoms=[atom_idx],
        highlightAtomColors={atom_idx: color},
        highlightBonds=[],
    )
    drawer.FinishDrawing()
    return io.BytesIO(drawer.GetDrawingText())


def draw_overview(mol, sites):
    """Draw one 2D image with all predicted pKa sites highlighted and labeled."""
    mol_copy = Chem.Mol(mol)
    by_atom = {}
    for s in sites:
        if s.get("likely_false_positive"):
            continue
        by_atom.setdefault(s["heavy_atom_idx"], []).append(s)

    highlight_atoms = []
    highlight_colors = {}
    for atom_idx, atom_sites in by_atom.items():
        highlight_atoms.append(atom_idx)
        kinds = {s["acid_or_base"] for s in atom_sites}
        if kinds == {"Acid", "Base"}:
            highlight_colors[atom_idx] = COLORS["Both"]
        elif "Acid" in kinds:
            highlight_colors[atom_idx] = COLORS["Acid"]
        else:
            highlight_colors[atom_idx] = COLORS["Base"]

        labels = [
            f"{'A' if s['acid_or_base'] == 'Acid' else 'B'}:{s['pKa']:.1f}"
            for s in atom_sites
        ]
        mol_copy.GetAtomWithIdx(atom_idx).SetProp("atomNote", ", ".join(labels))

    drawer = rdMolDraw2D.MolDraw2DCairo(*OVERVIEW_SIZE)
    drawer.drawOptions().atomHighlightsAreCircles = True
    drawer.drawOptions().highlightRadius = 0.55
    drawer.drawOptions().annotationFontScale = 0.9
    drawer.DrawMolecule(
        mol_copy,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors,
        highlightBonds=[],
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def highlight_center(png, color):
    image = Image.open(png).convert("RGB")
    target = tuple(round(255 * c) for c in color)
    points = [
        (x, y)
        for x in range(image.width)
        for y in range(image.height)
        if image.getpixel((x, y)) == target
    ]
    if not points:
        sys.exit("No highlight found in an image; cannot compare rows")
    return tuple(sum(axis) / len(points) for axis in zip(*points))


def order_like_reference(rows, ref_path):
    """Put rows in the website's order, keeping every local site."""
    ws = openpyxl.load_workbook(ref_path).active
    images = {img.anchor._from.row + 1: img for img in ws._images}
    remaining, ordered = list(rows), []
    for r in range(2, ws.max_row + 1):
        kind, pka = ws.cell(r, 4).value, ws.cell(r, 5).value
        x, y = highlight_center(io.BytesIO(images[r]._data()), COLORS[kind])
        for row in remaining:
            site, png = row
            if site["acid_or_base"] != kind or f"{site['pKa']:.1f}" != pka:
                continue
            u, v = highlight_center(io.BytesIO(png), COLORS[kind])
            if abs(u - x) <= 8 and abs(v - y) <= 8:
                ordered.append(row)
                remaining.remove(row)
                break
        else:
            print(f"No local match for website row {r - 2:03d}: {kind} {pka}")
    print(
        f"Matched {len(ordered)} of {ws.max_row - 1} website rows; "
        f"{len(remaining)} extra local rows placed last"
    )
    return ordered + remaining


def export_excel(data, output_path, ref_path=None, ph=7.4, filter_fp=False):
    """Write per-ligand Excel report (Sites + Overview) and return overview PNG bytes."""
    # RemoveHs keeps heavy-atom indices because the added Hs come last.
    mol = enrich_sites(data, ph)
    AllChem.Compute2DCoords(mol)

    sites = [
        s for s in data["sites"]
        if not (filter_fp and s.get("likely_false_positive"))
    ]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append([
        "Index",
        "Mol",
        "Smiles",
        "acid_or_base",
        "pKa",
        f"% ionized (pH {ph:g})",
        f"State (pH {ph:g})",
        "Note",
    ])
    for column, width in {
        "A": 15.71,
        "B": 35.71,
        "C": 20.71,
        "D": 22,
        "E": 12,
        "F": 22,
        "G": 24,
        "H": 44,
    }.items():
        ws.column_dimensions[column].width = width
    ws.row_dimensions[1].height = 40

    rows = [
        (
            site,
            draw_highlighted_atom(
                mol, site["heavy_atom_idx"], COLORS[site["acid_or_base"]]
            ).getvalue(),
        )
        for site in sites
    ]
    if ref_path:
        rows = order_like_reference(rows, ref_path)

    for i, (site, png) in enumerate(rows):
        row = i + 2
        ws.append([
            f"{i:03d}",
            None,
            data["smiles"],
            site["acid_or_base"],
            f"{site['pKa']:.1f}",
            f"{site['pct_ionized']:.1f}%",
            site["state_at_ph"],
            site["note"],
        ])
        ws.row_dimensions[row].height = 120
        image = XLImage(io.BytesIO(png))
        image.width, image.height = SHOWN_SIZE
        ws.add_image(image, f"B{row}")

    for row_idx, cells in enumerate(ws.iter_rows(), start=1):
        is_fp = row_idx >= 2 and rows[row_idx - 2][0].get("likely_false_positive")
        for cell in cells:
            if row_idx == 1:
                cell.font = Font(name="Calibri", size=16, bold=True, color="0000FF")
            elif is_fp:
                cell.font = Font(name="Calibri", size=14, italic=True, color="808080")
            else:
                cell.font = Font(name="Calibri", size=15, bold=True)

    # Save overview PNG next to the Excel report and embed it on an Overview sheet.
    overview_png = draw_overview(mol, sites)
    overview_png_path = output_path.replace("_pka.xlsx", "_overview.png")
    if overview_png_path == output_path:
        overview_png_path = os.path.splitext(output_path)[0] + "_overview.png"
    with open(overview_png_path, "wb") as handle:
        handle.write(overview_png)

    ws_ov = wb.create_sheet("Overview")
    ws_ov["A1"] = f"{data['name']} — All Ionizable Sites (pH {ph:g})"
    ws_ov["A1"].font = Font(name="Calibri", size=18, bold=True, color="0000FF")
    ws_ov["A2"] = "Legend: A = Acid (pink), B = Base (green). Likely false-positive non-basic N sites (amide/(thio)urea, sulfonamide, pyrrole/indole NH, phosphoramide) are omitted from labels."
    ws_ov["A2"].font = Font(name="Calibri", size=11, italic=True, color="555555")
    ws_ov["A3"] = f"SMILES: {data['smiles']}"
    ws_ov["A3"].font = Font(name="Calibri", size=11)

    ov_img = XLImage(io.BytesIO(overview_png))
    ov_img.width, ov_img.height = OVERVIEW_SHOWN
    ws_ov.add_image(ov_img, "A5")

    wb.save(output_path)
    print(f"Saved: {output_path}")
    print(f"Saved: {overview_png_path}")
    return overview_png


def export_batch_summary(results, ph=7.4):
    """Write a combined Excel summary comparing multiple ligands side by side."""
    summary_path = os.path.join(HERE, "results", "summary_pka.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append([
        "Ligand",
        "Overview",
        "SMILES",
        "Strongest Acid pKa",
        "Strongest Base pKa",
        f"Ionizable @ pH {ph:g} (>=5%, excl. FP)",
        "All Sites (excl. FP)",
    ])
    for col, width in {
        "A": 14,
        "B": 44,
        "C": 28,
        "D": 20,
        "E": 20,
        "F": 34,
        "G": 42,
    }.items():
        ws.column_dimensions[col].width = width
    ws.row_dimensions[1].height = 36

    for idx, (data, overview_png) in enumerate(results, start=2):
        real_sites = [s for s in data["sites"] if not s.get("likely_false_positive")]
        acids = sorted(
            [s for s in real_sites if s["acid_or_base"] == "Acid"],
            key=lambda s: s["pKa"],
        )
        bases = sorted(
            [s for s in real_sites if s["acid_or_base"] == "Base"],
            key=lambda s: s["pKa"],
            reverse=True,
        )
        strongest_acid = f"{acids[0]['pKa']:.1f} ({acids[0]['element']}{acids[0]['heavy_atom_idx']})" if acids else "-"
        strongest_base = f"{bases[0]['pKa']:.1f} ({bases[0]['element']}{bases[0]['heavy_atom_idx']})" if bases else "-"

        ionizable = [
            f"{s['acid_or_base']} {s['element']}{s['heavy_atom_idx']} (pKa {s['pKa']:.1f}: {s['state_at_ph']})"
            for s in real_sites
            if s["pct_ionized"] >= 5.0
        ]
        all_desc = [
            f"{'A' if s['acid_or_base'] == 'Acid' else 'B'}:{s['pKa']:.1f} ({s['element']}{s['heavy_atom_idx']})"
            for s in real_sites
        ]

        ws.append([
            data["name"],
            None,
            data["smiles"],
            strongest_acid,
            strongest_base,
            "\n".join(ionizable) if ionizable else "Neutral",
            ", ".join(all_desc) if all_desc else "None",
        ])
        ws.row_dimensions[idx].height = 145
        thumb = XLImage(io.BytesIO(overview_png))
        thumb.width, thumb.height = SUMMARY_THUMB
        ws.add_image(thumb, f"B{idx}")

    for row_idx, cells in enumerate(ws.iter_rows(), start=1):
        for cell in cells:
            if row_idx == 1:
                cell.font = Font(name="Calibri", size=14, bold=True, color="0000FF")
            else:
                cell.font = Font(name="Calibri", size=12)
                cell.alignment = Alignment(vertical="center", wrap_text=True)

    wb.save(summary_path)
    print(f"\nSaved batch summary: {summary_path}")
    return summary_path


def prepare_protonated_sdf(data, out_dir, ph=7.4):
    """Build a 3D, MMFF94s-minimized SDF protonated for the target pH.

    - Deprotonates real acidic sites with pKa < ph (formal charge -1).
    - Monoprotonates the single highest-pKa real basic site with pKa >= ph (+1),
      avoiding over-protonation of coupled basic sites.
    - Saves to results/<name>/<name>_pH<ph>_{prot|neutral}.sdf and copies to
      results/docking_sdf/ for easy batch docking/MD setup.
    """
    mol = enrich_sites(data, ph)
    real_sites = [s for s in data["sites"] if not s.get("likely_false_positive")]

    changes = []

    # Deprotonate real acids with pKa < pH
    for s in sorted(
        [s for s in real_sites if s["acid_or_base"] == "Acid" and s["pKa"] < ph],
        key=lambda s: s["pKa"],
    ):
        atom = mol.GetAtomWithIdx(s["heavy_atom_idx"])
        atom.SetFormalCharge(atom.GetFormalCharge() - 1)
        changes.append(f"deprotonated {s['element']}{s['heavy_atom_idx']} (pKa {s['pKa']:.1f})")

    # Monoprotonate the single highest-pKa real base with pKa >= pH
    bases = sorted(
        [s for s in real_sites if s["acid_or_base"] == "Base" and s["pKa"] >= ph],
        key=lambda s: s["pKa"],
        reverse=True,
    )
    if bases:
        top = bases[0]
        atom = mol.GetAtomWithIdx(top["heavy_atom_idx"])
        atom.SetFormalCharge(atom.GetFormalCharge() + 1)
        changes.append(f"protonated {top['element']}{top['heavy_atom_idx']} (pKa {top['pKa']:.1f})")

    Chem.SanitizeMol(mol)
    net_charge = Chem.GetFormalCharge(mol)
    prot_smiles = Chem.MolToSmiles(mol)

    mol_3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol_3d, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_3d, params) != 0:
            sys.exit(f"Failed to embed 3D coordinates for {data['name']}")

    if AllChem.MMFFHasAllMoleculeParams(mol_3d):
        AllChem.MMFFOptimizeMolecule(mol_3d, mmffVariant="MMFF94s", maxIters=1000)
    else:
        AllChem.UFFOptimizeMolecule(mol_3d, maxIters=1000)

    state_tag = "prot" if net_charge != 0 else "neutral"
    state_desc = "; ".join(changes) if changes else "Neutral (0)"
    mol_3d.SetProp("_Name", data["name"])
    mol_3d.SetProp("pH", f"{ph:g}")
    mol_3d.SetProp("NetCharge", str(net_charge))
    mol_3d.SetProp("ProtonationState", state_desc)
    mol_3d.SetProp("SMILES_Protonated", prot_smiles)

    filename = f"{data['name']}_pH{ph:g}_{state_tag}.sdf"
    sdf_path = os.path.join(out_dir, filename)
    writer = Chem.SDWriter(sdf_path)
    writer.write(mol_3d)
    writer.close()

    docking_dir = os.path.join(HERE, "results", "docking_sdf")
    os.makedirs(docking_dir, exist_ok=True)
    docking_copy = os.path.join(docking_dir, filename)
    writer2 = Chem.SDWriter(docking_copy)
    writer2.write(mol_3d)
    writer2.close()

    print(f"Saved SDF (charge {net_charge:+d}, {state_desc}): {sdf_path}")
    return sdf_path


def run_smi_entries(
    smi_path, selectors, name=None, ref_path=None, ph=7.4, filter_fp=False, prepare_sdf=False
):
    """Run one, several, or 'all' ligand IDs from a .smi file."""
    table = load_smi_table(smi_path)
    if not table:
        sys.exit(f"No '<id> <SMILES>' or '<SMILES> <id>' entries found in {smi_path}")

    keys = []
    for sel in selectors:
        if sel.lower() == "all":
            keys.extend(k for k in table if k not in keys)
        elif sel in table:
            if sel not in keys:
                keys.append(sel)
        else:
            sys.exit(
                f"Ligand '{sel}' not found in {smi_path} (available: {', '.join(table)})"
            )

    batch_results = []
    for key in keys:
        out_name = name if (name and len(keys) == 1) else ligand_name(key)
        data, json_path = calculate_from_smiles(out_name, table[key], ph=ph)
        output_path = os.path.splitext(json_path)[0] + ".xlsx"
        overview_png = export_excel(
            data,
            output_path,
            ref_path=ref_path if len(keys) == 1 else None,
            ph=ph,
            filter_fp=filter_fp,
        )
        if prepare_sdf:
            prepare_protonated_sdf(data, os.path.dirname(json_path), ph=ph)
        batch_results.append((data, overview_png))

    if len(batch_results) > 1:
        export_batch_summary(batch_results, ph=ph)


def _split_trailing_ref(extra, ref_flag):
    """If the last positional arg is an existing .xlsx file, treat it as ref_path."""
    if ref_flag:
        return extra, ref_flag
    if extra and extra[-1].lower().endswith(".xlsx") and os.path.exists(extra[-1]):
        return extra[:-1], extra[-1]
    return extra, None


def main():
    parser = argparse.ArgumentParser(
        description="Predict ligand pKa with MolGpKa and generate visual Excel reports."
    )
    parser.add_argument(
        "input",
        help="Ligand ID (or 'all') from ligands.smi, .smi/.sdf/.json file, or SMILES string.",
    )
    parser.add_argument(
        "extra",
        nargs="*",
        help="Additional ligand IDs (for .smi/default ligands.smi) and/or optional ref .xlsx.",
    )
    parser.add_argument(
        "--name",
        "-n",
        default=None,
        help="Output ligand name (for single-ligand runs).",
    )
    parser.add_argument(
        "--ref",
        "-r",
        default=None,
        help="Optional MolGpKa website Excel export for validation/row ordering.",
    )
    parser.add_argument(
        "--ph",
        type=float,
        default=7.4,
        help="Target pH for ionization estimates (default: 7.4).",
    )
    parser.add_argument(
        "--filter-false-positives",
        action="store_true",
        help="Exclude likely false-positive non-basic N base sites (amide/(thio)urea, sulfonamide, pyrrole/indole NH, phosphoramide).",
    )
    parser.add_argument(
        "--prepare-sdf",
        action="store_true",
        help="Generate 3D MMFF94s-minimized SDF(s) protonated for --ph (saved in results/<name>/ and results/docking_sdf/).",
    )
    args = parser.parse_args()
    input_arg = args.input
    extra, ref_path = _split_trailing_ref(list(args.extra), args.ref)

    # Case 1: existing file (.smi, .sdf, or .json)
    if os.path.exists(input_arg):
        lower = input_arg.lower()
        if lower.endswith(".smi"):
            if not extra:
                sys.exit(
                    f"Specify one or more ligand IDs (e.g., 'python {os.path.basename(__file__)} {input_arg} 1') or 'all'."
                )
            run_smi_entries(
                input_arg,
                extra,
                name=args.name,
                ref_path=ref_path,
                ph=args.ph,
                filter_fp=args.filter_false_positives,
                prepare_sdf=args.prepare_sdf,
            )
            return

        if lower.endswith(".sdf"):
            data, json_path = calculate(input_arg, name=args.name, ph=args.ph)
        elif lower.endswith(".json"):
            json_path = input_arg
            with open(json_path) as handle:
                data = json.load(handle)
        else:
            sys.exit(f"Unsupported file type: {input_arg} (expected .smi, .sdf, or .json)")

        output_path = os.path.splitext(json_path)[0] + ".xlsx"
        export_excel(
            data,
            output_path,
            ref_path=ref_path,
            ph=args.ph,
            filter_fp=args.filter_false_positives,
        )
        if args.prepare_sdf:
            prepare_protonated_sdf(data, os.path.dirname(json_path), ph=args.ph)
        return

    # Case 2: ligand ID(s) or 'all' in default ligands.smi
    smi_path = default_smi_path()
    if smi_path:
        table = load_smi_table(smi_path)
        selectors = [input_arg] + extra
        if all(s.lower() == "all" or s in table for s in selectors):
            run_smi_entries(
                smi_path,
                selectors,
                name=args.name,
                ref_path=ref_path,
                ph=args.ph,
                filter_fp=args.filter_false_positives,
                prepare_sdf=args.prepare_sdf,
            )
            return

    # Case 3: direct SMILES string
    if Chem.MolFromSmiles(input_arg) is not None:
        data, json_path = calculate_from_smiles(
            args.name or "ligand", input_arg, ph=args.ph
        )
        output_path = os.path.splitext(json_path)[0] + ".xlsx"
        export_excel(
            data,
            output_path,
            ref_path=ref_path,
            ph=args.ph,
            filter_fp=args.filter_false_positives,
        )
        if args.prepare_sdf:
            prepare_protonated_sdf(data, os.path.dirname(json_path), ph=args.ph)
        return

    sys.exit(
        f"'{input_arg}' is not an existing file, an ID in ligands.smi, or a valid SMILES."
    )


if __name__ == "__main__":
    main()
