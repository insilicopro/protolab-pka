"""pKa sites, false-positive flagging and protonation states.

The chemistry rules here come from `scripts/predict_pka_report.py`, the command-line
tool this app grew out of. Keeping them in one module means the app and the script
agree on what counts as a real site and on which state is proposed at a given pH.
"""

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .molgpka.predict import predict_for_protonate

# What the two engines behind this tool are parameterised for. MolGpKa was trained on
# drug-like organic molecules, and MMFF94s has no parameters for metal centres, so
# anything outside this set yields a confident pKa that means nothing and a conformer
# that either fails to build or is not worth building.
SUPPORTED_ELEMENTS = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
                      15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}

UNSUPPORTED_GUIDANCE = (
    "ProtoLab pKa covers purely organic, drug-like molecules only. For a metal complex, "
    "predict the free, uncoordinated ligand here to settle its peripheral protonation "
    "states, then treat the metal centre separately: partial charges and coordination "
    "geometry from DFT (ORCA, Psi4), or a bonded model built with MCPB.py."
)


class UnsupportedMolecule(ValueError):
    """Input outside what MolGpKa and MMFF94s can be trusted with.

    Carries what was found so a caller can report it: `elements` holds the symbols
    that are not covered, `fragments` the formulas when the input is not one molecule.
    """

    def __init__(self, message, elements=(), fragments=()):
        super().__init__(message)
        self.elements = tuple(elements)
        self.fragments = tuple(fragments)


def _listed(items):
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def check_supported(mol, name="This molecule"):
    """Raise UnsupportedMolecule unless `mol` is one purely organic ligand.

    Called before anything is predicted or embedded, so a metal complex never
    reaches the model or the force field.
    """
    numbers = {atom.GetAtomicNum() for atom in mol.GetAtoms()}

    if 0 in numbers:
        raise UnsupportedMolecule(
            f"{name} contains a dummy or query atom (*). Send a complete structure in "
            "which every atom is a real element.", elements=("*",))

    table = Chem.GetPeriodicTable()
    unsupported = sorted(numbers - set(SUPPORTED_ELEMENTS))
    if unsupported:
        symbols = [table.GetElementSymbol(number) for number in unsupported]
        raise UnsupportedMolecule(
            f"{name} contains {_listed(symbols)}, outside the elements this tool covers "
            f"({', '.join(SUPPORTED_ELEMENTS.values())}).", elements=symbols)

    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(fragments) > 1:
        formulas = [rdMolDescriptors.CalcMolFormula(f) for f in fragments]
        raise UnsupportedMolecule(
            f"{name} is {len(fragments)} separate fragments ({_listed(formulas)}), not one "
            "ligand. Send the ligand on its own, without counter-ions or any coordinated "
            "part: stripping one here would silently change the net charge you export.",
            fragments=formulas)

# Chemically non-basic nitrogen patterns that MolGpKa's SMARTS rules can falsely flag
# as Base. The target atom is always at match index 0.
FALSE_POSITIVE_BASE_RULES = [
    (Chem.MolFromSmarts("[NX3][CX3](=[OX1,SX1])"), "Likely false positive (amide/(thio)urea/carbamate N)"),
    (Chem.MolFromSmarts("[NX3][SX4](=[OX1])=[OX1]"), "Likely false positive (sulfonamide N)"),
    (Chem.MolFromSmarts("[nX3;r5;H1]"), "Likely false positive (aromatic 5-ring NH, e.g. pyrrole/indole)"),
    (Chem.MolFromSmarts("[NX3][PX4](=[OX1])"), "Likely false positive (phosphoramide N)"),
]


def false_positive_base_map(mol_no_h):
    """Map heavy-atom index -> reason, for chemically non-basic N motifs."""
    fp_map = {}
    for pattern, reason in FALSE_POSITIVE_BASE_RULES:
        for match in mol_no_h.GetSubstructMatches(pattern):
            fp_map.setdefault(match[0], reason)
    return fp_map


def ionization_at_ph(kind, pka, ph):
    """Return (percent ionized, state label) from the Henderson-Hasselbalch equation."""
    if kind == "Acid":
        pct = 100.0 / (1.0 + 10.0 ** (pka - ph))
        if pct < 5.0:
            label = "Neutral"
        elif pct >= 95.0:
            label = "Deprotonated (-)"
        else:
            label = f"~{pct:.0f}% deprotonated"
    else:
        pct = 100.0 / (1.0 + 10.0 ** (ph - pka))
        if pct < 5.0:
            label = "Neutral"
        elif pct >= 95.0:
            label = "Protonated (+)"
        else:
            label = f"~{pct:.0f}% protonated"
    return pct, label


def site_key(site):
    """Stable identifier for a site, so a table selection survives a rerun."""
    return f"{site['acid_or_base']}:{site['heavy_atom_idx']}:{site['atom_idx']}"


def enrich_sites(data, ph):
    """Add false-positive, ionization and proximity notes. Returns the heavy-atom molecule."""
    mol_no_h = Chem.RemoveHs(Chem.MolFromMolBlock(data["molblock"], removeHs=False))
    fp_map = false_positive_base_map(mol_no_h)
    for site in data["sites"]:
        reason = fp_map.get(site["heavy_atom_idx"], "") if site["acid_or_base"] == "Base" else ""
        site["likely_false_positive"] = bool(reason)
        site["note"] = reason
        pct, state = ionization_at_ph(site["acid_or_base"], site["pKa"], ph)
        site["pct_ionized"] = round(pct, 1)
        site["state_at_ph"] = state

    # Warn where two real bases are close enough that protonating one lowers the other.
    active = [s for s in data["sites"]
              if s["acid_or_base"] == "Base" and not s["likely_false_positive"] and s["pct_ionized"] >= 5.0]
    for s1 in active:
        for s2 in active:
            if s1["heavy_atom_idx"] == s2["heavy_atom_idx"]:
                continue
            path = Chem.GetShortestPath(mol_no_h, s1["heavy_atom_idx"], s2["heavy_atom_idx"])
            if path and len(path) - 1 <= 4:
                s1["note"] = "Near another basic site"
                break
    return mol_no_h


def analyze(smiles, ph=7.4, name="ligand"):
    """Predict every ionisable site of a SMILES string. Returns the result dictionary."""
    mol_in = Chem.MolFromSmiles(smiles)
    if mol_in is None:
        raise ValueError(f"RDKit could not read this SMILES: {smiles}")
    check_supported(mol_in, name)  # before the model runs, not after

    base, acid, mol = predict_for_protonate(mol_in)

    sites = []
    for kind, result in (("Acid", acid), ("Base", base)):
        for idx, pka in result.items():
            atom = mol.GetAtomWithIdx(idx)
            if atom.GetSymbol() == "H":  # acid indices point at the ionisable hydrogen
                atom = atom.GetNeighbors()[0]
            sites.append({
                "acid_or_base": kind,
                "pKa": float(pka),
                "atom_idx": idx,
                "heavy_atom_idx": atom.GetIdx(),
                "element": atom.GetSymbol(),
            })
    sites.sort(key=lambda s: (s["acid_or_base"], -s["pKa"]))

    data = {
        "name": name,
        "smiles": Chem.MolToSmiles(mol_in),
        "ph": ph,
        "molblock": Chem.MolToMolBlock(mol),
        "sites": sites,
    }
    enrich_sites(data, ph)
    return data


def default_selection(data):
    """The states the command-line tool would apply at this pH.

    Every real acid below the pH is deprotonated. Only the single most basic real
    site at or above the pH is protonated: coupled basic centres are rarely all
    charged at once, and protonating them all overestimates the charge.
    """
    ph = data["ph"]
    real = [s for s in data["sites"] if not s["likely_false_positive"]]
    selected = {site_key(s) for s in real if s["acid_or_base"] == "Acid" and s["pKa"] < ph}
    bases = sorted([s for s in real if s["acid_or_base"] == "Base" and s["pKa"] >= ph],
                   key=lambda s: s["pKa"], reverse=True)
    if bases:
        selected.add(site_key(bases[0]))
    return selected


def apply_protonation(data, selected_keys):
    """Charge the selected sites. Returns (molecule, net charge, description)."""
    mol = enrich_sites(data, data["ph"])
    changes = []
    for site in sorted(data["sites"], key=lambda s: (s["acid_or_base"], -s["pKa"])):
        if site_key(site) not in selected_keys:
            continue
        atom = mol.GetAtomWithIdx(site["heavy_atom_idx"])
        step = -1 if site["acid_or_base"] == "Acid" else 1
        atom.SetFormalCharge(atom.GetFormalCharge() + step)
        verb = "deprotonated" if step < 0 else "protonated"
        changes.append(f"{verb} {site['element']}{site['heavy_atom_idx']} (pKa {site['pKa']:.1f})")

    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:  # an impossible combination of states
        raise ValueError(f"This set of states gives a structure RDKit rejects: {exc}") from exc

    net_charge = Chem.GetFormalCharge(mol)
    return mol, net_charge, "; ".join(changes) if changes else "Neutral (0)"
