# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A tutorial/test folder for MolGpKa (graph-neural-network pKa prediction), used to check ligand protonation. The goal is to reproduce the website exports in `ref_files/` locally. There is no build, lint or test setup, and this is not a git repository.

## Running

User-facing instructions are in `README.md`; keep it in step with changes to the scripts.

```bash
conda activate molgpka
python predict_pka_report.py 4.sdf   # -> results/ligand4/ligand4_pka.{json,xlsx}
```

`predict_pka_report.py` combines pKa prediction and Excel report generation (it also accepts an existing JSON file to rebuild only the report). Normal use must not depend on `ref_files/`: a second argument (a website export) is only for validation. Predictions use SMILES, not SDF coordinates: the `ligands.smi` entry for a matching numbered file, otherwise SMILES derived from the SDF.

## Status (2026-12-08)

Run on ligands 2, 4 and 10. Every website site is found on the same atom. pKa differs by about 0.1 for one site in ligand 2 (N13) and two in ligand 10 (N33, N8); cause unknown. Each ligand has 2 extra local Base sites (about 5.5) on amide/(thio)urea NH nitrogens, which the website does not list (pattern 58 in `MolGpKa/src/utils/smarts_pattern.tsv`, confirmed for ligand 4). They are kept in the output pending the user's decision.

## External dependency: `/Users/marzouk/packages/MolGpKa`

The model code and weights (`models/weight_{acid,base}.pth`) live there, outside this folder. Behaviour that affects callers:

- `src/utils/ionization_group.py` resolves `smarts_pattern.tsv` as `<cwd>/utils/` at import time, so the import must happen with cwd = `MolGpKa/src`.
- `predict()` returns `(base_dict, acid_dict)`, each mapping atom index to pKa.
- Those indices refer to an internal molecule, not the one passed in: it is uncharged, round-tripped through SMILES (atoms may be reordered), then given explicit Hs. Draw and label using the molecule returned by `predict_for_protonate` (third return value).
- Acid indices point to the ionizable **hydrogen**; use its neighbor for the heavy atom (see `modify_mol` in `src/protonate.py`). Base indices point to the heavy atom itself.
- Upstream targets Python 3.6 / PyTorch 1.4 (`environment.yml`), while the local env is Python 3.10. `Docker_README.md` offers the image `alexatrise/molgpka` as a fallback.
- `molgpka_api_example.py` sends SMILES to a remote server over plain HTTP. Do not use it on these ligands without the user's approval.

## Local input files

- `ligands.smi`: 12 ligands, `<number> <SMILES>`.
- `ligands_similes.txt`: the same list written as `ligand <number> <SMILES>`.
- `2.sdf`, `4.sdf`, `10.sdf`: 3D structures (PyMOL export) matching those numbers in `ligands.smi`, ignoring stereochemistry.
