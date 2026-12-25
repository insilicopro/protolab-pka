"""3D conformer generation and the SDF, PDB and CSV downloads."""

import csv
import io

from rdkit import Chem
from rdkit.Chem import AllChem

from .pka import check_supported

CSV_COLUMNS = [
    ("acid_or_base", "type"),
    ("element", "atom"),
    ("heavy_atom_idx", "atom_index"),
    ("pKa", "pKa"),
    ("pct_ionized", "percent_ionized"),
    ("state_at_ph", "state"),
    ("likely_false_positive", "likely_false_positive"),
    ("note", "note"),
]


def build_3d(mol, seed=42):
    """Add hydrogens, embed with ETKDGv3 and minimise with MMFF94s (UFF as fallback).

    Returns (molecule with one conformer, name of the force field used).
    """
    check_supported(mol, "This structure")  # MMFF94s has no metal parameters
    mol_3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol_3d, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_3d, params) != 0:
            raise ValueError("RDKit could not generate 3D coordinates for this structure")

    if AllChem.MMFFHasAllMoleculeParams(mol_3d):
        AllChem.MMFFOptimizeMolecule(mol_3d, mmffVariant="MMFF94s", maxIters=1000)
        return mol_3d, "MMFF94s"
    AllChem.UFFOptimizeMolecule(mol_3d, maxIters=1000)
    return mol_3d, "UFF"


def tag(mol_3d, data, net_charge, description, force_field):
    """Write the run's details into the molecule, so the SDF carries them."""
    mol_3d.SetProp("_Name", data["name"])
    mol_3d.SetProp("pH", f"{data['ph']:g}")
    mol_3d.SetProp("NetCharge", str(net_charge))
    mol_3d.SetProp("ProtonationState", description)
    mol_3d.SetProp("SMILES_Protonated", Chem.MolToSmiles(Chem.RemoveHs(mol_3d)))
    mol_3d.SetProp("ForceField", force_field)
    mol_3d.SetProp("Source", "ProtoLab pKa (MolGpKa)")
    return mol_3d


def to_sdf(mol_3d):
    buffer = io.StringIO()
    writer = Chem.SDWriter(buffer)
    writer.write(mol_3d)
    writer.close()
    return buffer.getvalue()


def to_pdb(mol_3d, data, net_charge, description):
    """PDB text, with a header saying what the coordinates are and are not."""
    header = [
        f"REMARK   1 {data['name']}: protonation prepared with ProtoLab pKa (MolGpKa)",
        f"REMARK   1 Target pH {data['ph']:g}, net charge {net_charge:+d}",
        f"REMARK   1 State: {description}",
        "REMARK   1 Conformer generated with RDKit ETKDGv3 and minimised in vacuum.",
        "REMARK   1 It is one low-energy conformer, not a docked or experimental pose.",
        "REMARK   1 PDB keeps no bond orders: use the SDF for docking and parameterisation.",
    ]
    return "\n".join(header) + "\n" + Chem.MolToPDBBlock(mol_3d)


def to_csv(data):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["name", "smiles", "pH"])
    writer.writerow([data["name"], data["smiles"], f"{data['ph']:g}"])
    writer.writerow([])
    writer.writerow([label for _, label in CSV_COLUMNS])
    for site in data["sites"]:
        writer.writerow([site.get(key, "") for key, _ in CSV_COLUMNS])
    return buffer.getvalue()
