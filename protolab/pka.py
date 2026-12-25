"""pKa sites, false-positive flagging and protonation states.

The chemistry rules here come from `scripts/predict_pka_report.py`, the command-line
tool this app grew out of. Keeping them in one module means the app and the script
agree on what counts as a real site and on which state is proposed at a given pH.
"""

from rdkit import Chem

from .molgpka.predict import predict_for_protonate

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
                s1["note"] = "Near another basic site (protonating one lowers neighbour pKa)"
                break
    return mol_no_h


def analyze(smiles, ph=7.4, name="ligand"):
    """Predict every ionisable site of a SMILES string. Returns the result dictionary."""
    mol_in = Chem.MolFromSmiles(smiles)
    if mol_in is None:
        raise ValueError(f"RDKit could not read this SMILES: {smiles}")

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
