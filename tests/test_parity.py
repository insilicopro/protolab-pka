"""Check this package reproduces upstream MolGpKa, atom for atom.

The app runs the network in NumPy instead of torch-geometric (see
protolab/molgpka/model.py for why). That is only safe if both paths return the
same numbers, so this script runs them over the same molecules and compares every
site. It needs a checkout of upstream MolGpKa and its original stack, so it runs
on a workstation, never in the Space.

    conda activate molgpka       # torch, torch-geometric, torch-scatter, rdkit
    python tests/test_parity.py /path/to/MolGpKa/src

Exit status 0 means every site agreed to within the tolerance below.
"""

import os
import sys

TOLERANCE = 0.01  # pKa units; float32 round-off should land far below this

MOLECULES = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "imatinib": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "ciprofloxacin": "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
    "erlotinib": "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
    "ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "lidocaine": "CCN(CC)CC(=O)Nc1c(C)cccc1C",
    "metformin": "CN(C)C(=N)NC(N)=N",
    "sulfamethoxazole": "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1",
    "warfarin": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "histidine": "NC(Cc1cnc[nH]1)C(=O)O",
    "glutamic acid": "NC(CCC(=O)O)C(=O)O",
    "propranolol": "CC(C)NCC(O)COc1cccc2ccccc12",
    "diclofenac": "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "nicotine": "CN1CCCC1c1cccnc1",
    "acetazolamide": "CC(=O)Nc1nnc(S(N)(=O)=O)s1",
}


def upstream(smiles_by_name, src):
    """Run the original torch-geometric code, exactly as its README says to."""
    sys.path.insert(0, src)
    here = os.getcwd()
    os.chdir(src)  # upstream resolves smarts_pattern.tsv relative to the working directory
    try:
        from rdkit import Chem
        from predict_pka import predict_for_protonate

        out = {}
        for name, smiles in smiles_by_name.items():
            base, acid, mol = predict_for_protonate(Chem.MolFromSmiles(smiles))
            out[name] = ({int(k): float(v) for k, v in base.items()},
                         {int(k): float(v) for k, v in acid.items()},
                         Chem.MolToSmiles(mol))
        return out
    finally:
        os.chdir(here)
        sys.path.remove(src)


def ours(smiles_by_name):
    from rdkit import Chem

    from protolab.molgpka.predict import predict_for_protonate

    out = {}
    for name, smiles in smiles_by_name.items():
        base, acid, mol = predict_for_protonate(Chem.MolFromSmiles(smiles))
        out[name] = ({int(k): float(v) for k, v in base.items()},
                     {int(k): float(v) for k, v in acid.items()},
                     Chem.MolToSmiles(mol))
    return out


def main(src):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    mine = ours(MOLECULES)
    theirs = upstream(MOLECULES, os.path.abspath(src))

    worst, worst_where, compared, failures = 0.0, "", 0, []
    for name in MOLECULES:
        for kind, index in (("base", 0), ("acid", 1)):
            a, b = mine[name][index], theirs[name][index]
            if a.keys() != b.keys():
                failures.append(f"{name} {kind}: different sites, {sorted(a)} vs {sorted(b)}")
                continue
            for atom in a:
                diff = abs(a[atom] - b[atom])
                compared += 1
                if diff > worst:
                    worst, worst_where = diff, f"{name} {kind} atom {atom}"
                if diff > TOLERANCE:
                    failures.append(f"{name} {kind} atom {atom}: {a[atom]:.4f} vs {b[atom]:.4f}")
        if mine[name][2] != theirs[name][2]:
            failures.append(f"{name}: different molecule, {mine[name][2]} vs {theirs[name][2]}")

    print(f"{len(MOLECULES)} molecules, {compared} sites compared")
    print(f"largest difference {worst:.2e} pKa units ({worst_where}), tolerance {TOLERANCE}")
    if failures:
        print(f"\nFAILED ({len(failures)}):")
        for line in failures:
            print(" ", line)
        return 1
    print("PASS: the NumPy model reproduces upstream MolGpKa on every site.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1]))
