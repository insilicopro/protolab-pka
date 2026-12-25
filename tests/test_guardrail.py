"""Check that metal complexes and other unsupported input never reach the model.

MolGpKa will happily return a number for a cobalt complex and MMFF94s will either
refuse it or build nonsense, so the tool has to stop first and say why.

    python tests/test_guardrail.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rdkit import Chem, RDLogger  # noqa: E402

from protolab.export import build_3d  # noqa: E402
from protolab.pka import (UnsupportedMolecule, analyze, apply_protonation,  # noqa: E402
                          check_supported, default_selection)

RDLogger.DisableLog("rdApp.*")

# name, SMILES, the word the message has to contain
BLOCKED = [
    ("cobalt(II) acetate", "CC(=O)[O-].CC(=O)[O-].[Co+2]", "Co"),
    ("hexaamminecobalt(III)", "[Co+3].N.N.N.N.N.N", "Co"),
    ("ferrocene", "[cH-]1cccc1.[cH-]1cccc1.[Fe+2]", "Fe"),
    ("ruthenium bipyridyl", "[Ru+2].c1ccc(-c2ccccn2)nc1", "Ru"),
    ("cisplatin", "N[Pt](N)(Cl)Cl", "Pt"),
    ("zinc acetate", "CC(=O)[O-].[Zn+2]", "Zn"),
    ("copper phenanthroline", "[Cu+2].c1cnc2c(c1)ccc1cccnc12", "Cu"),
    ("sodium benzoate", "O=C([O-])c1ccccc1.[Na+]", "Na"),
    ("selenomethionine", "C[Se]CCC(N)C(=O)O", "Se"),
    ("phenyl with a dummy atom", "*c1ccccc1", "dummy"),
    ("diethylamine hydrochloride", "CCNCC.Cl", "fragments"),
]

ALLOWED = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("ciprofloxacin", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
    ("imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
    ("phenylboronic acid", "OB(O)c1ccccc1"),        # B is in the supported set
    ("thyroxine", "N[C@@H](Cc1cc(I)c(Oc2cc(I)c(O)c(I)c2)c(I)c1)C(=O)O"),  # and I
    ("acetazolamide", "CC(=O)Nc1nnc(S(N)(=O)=O)s1"),
]


def main():
    failures = []

    for name, smiles, expect in BLOCKED:
        try:
            analyze(smiles, 7.4, name)
            failures.append(f"{name}: analyze() returned a result; it must refuse")
            continue
        except UnsupportedMolecule as exc:
            message = str(exc)
            if expect not in message:
                failures.append(f"{name}: message does not mention {expect!r}: {message}")
            if not message.startswith(name):
                failures.append(f"{name}: message does not name the molecule: {message}")
            print(f"  blocked  {name:26s} {message[:78]}")
        except Exception as exc:  # a bare RDKit or torch error would mean the gate leaked
            failures.append(f"{name}: raised {type(exc).__name__} instead of "
                            f"UnsupportedMolecule: {exc}")

    print()
    for name, smiles in ALLOWED:
        try:
            data = analyze(smiles, 7.4, name)
            mol, charge, _ = apply_protonation(data, default_selection(data))
            mol_3d, force_field = build_3d(mol)
            print(f"  allowed  {name:26s} {len(data['sites'])} sites, charge {charge:+d}, "
                  f"{force_field}, {mol_3d.GetNumAtoms()} atoms")
        except Exception as exc:
            failures.append(f"{name}: should be supported but raised "
                            f"{type(exc).__name__}: {exc}")

    # The force field is gated too, so no other code path can reach it.
    try:
        build_3d(Chem.MolFromSmiles("CC(=O)[O-].[Zn+2]"))
        failures.append("build_3d() embedded a zinc salt; it must refuse")
    except UnsupportedMolecule:
        print("\n  build_3d refuses a metal salt as well")

    # A batch keeps going: only the offending entry is set aside.
    batch = [("cobalt(II) acetate", "CC(=O)[O-].CC(=O)[O-].[Co+2]"),
             ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
             ("ferrocene", "[cH-]1cccc1.[cH-]1cccc1.[Fe+2]"),
             ("ciprofloxacin", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O")]
    accepted, set_aside = [], []
    for name, smiles in batch:
        try:
            check_supported(Chem.MolFromSmiles(smiles), name)
            accepted.append(name)
        except UnsupportedMolecule:
            set_aside.append(name)
    if accepted != ["aspirin", "ciprofloxacin"] or set_aside != ["cobalt(II) acetate", "ferrocene"]:
        failures.append(f"batch split wrong: kept {accepted}, set aside {set_aside}")
    else:
        print(f"  batch of 4: predicted {accepted}, set aside {set_aside}")

    print()
    if failures:
        print(f"FAILED ({len(failures)}):")
        for line in failures:
            print(" ", line)
        return 1
    print(f"PASS: {len(BLOCKED)} refused with a reason, {len(ALLOWED)} went through.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
