# Ligand pKa and protonation check with MolGpKa

This tutorial predicts the acidic and basic sites of a ligand with [MolGpKa](https://github.com/Xundrug/MolGpKa) on your own machine, and writes an Excel report like the one from the MolGpKa website.

## Quick start

```bash
conda activate molgpka
python predict_pka_report.py 10          # ligand 10 from ./ligands.smi
```

The report is written to `results/ligand10/ligand10_pka.xlsx`. No website file is needed.

## Workflow

```
<name>.sdf  or  ligands.smi <ID>  or  "<SMILES>"
    |  predict_pka_report.py [--prepare-sdf]
    v
results/<name>/<name>_pka.json
results/<name>/<name>_pka.xlsx          (Sheet1: per-site + pH state; Overview: all sites on 1 image)
results/<name>/<name>_overview.png
results/<name>/<name>_pH7.4_{prot|neutral}.sdf   (with --prepare-sdf)
results/docking_sdf/                             (all prepared 3D SDFs collected in one folder)
results/summary_pka.xlsx                         (created when running multiple IDs or 'all')
```

For a numbered file such as `10.sdf`, `<name>` is `ligand10`.

## Folder contents

| Path | Content |
|---|---|
| `predict_pka_report.py` | Predict pKa values, save JSON, and generate Excel report |
| `2.sdf`, `4.sdf`, `10.sdf` | Ligand structures |
| `ligands.smi` | Optional ligand number and SMILES, one per line |
| `ref_files/` | Website results for ligands 2, 4 and 10 |
| `results/` | Local results (created by the scripts) |

## Setup

MolGpKa's code and model weights must be on your machine. The path is set by `MOLGPKA_SRC` at the top of `predict_pka_report.py` (currently `/Users/marzouk/packages/MolGpKa/src`).

On the original machine the `molgpka` conda environment is ready:

```bash
conda activate molgpka
```

On another machine, these commands should give a similar setup (not tested from scratch):

```bash
git clone https://github.com/Xundrug/MolGpKa.git
conda create -n molgpka -c conda-forge python=3.10 pytorch rdkit numpy pandas openpyxl pillow pytorch_geometric pytorch_scatter
conda activate molgpka
```

## Run

Run the commands from this folder:

```bash
python predict_pka_report.py 1                                       # ID 1 from ./ligands.smi
python predict_pka_report.py 2 4 10                                  # multiple IDs + results/summary_pka.xlsx
python predict_pka_report.py all --prepare-sdf                       # all entries + summary + 3D docking SDFs
python predict_pka_report.py ligands.smi 1                           # ID 1 from a specific .smi file
python predict_pka_report.py 4.sdf                                   # from an SDF file
python predict_pka_report.py "CC(=O)Oc1ccccc1C(=O)O" --name aspirin  # direct SMILES
```

Useful options:
- `--ph 7.4` — change the target pH used for `% ionized` and `State` columns (default `7.4`).
- `--filter-false-positives` — exclude likely false-positive non-basic N base sites (amide/(thio)urea, sulfonamide, pyrrole/indole NH, phosphoramide) from the Excel report.
- `--prepare-sdf` — generate 3D MMFF94s-minimized `.sdf` files protonated for `--ph` (saved in `results/<name>/` and collected in `results/docking_sdf/`).
- `--name <name>` — custom output folder/file name for single-ligand runs.
- `--ref <file.xlsx>` — compare/order rows against a MolGpKa website Excel export.

`.smi` files can be in either `<id> <SMILES>` or `<SMILES> <id>` format. Only the first molecule in an SDF file is read. Close the Excel file before running again.

You can also pass an existing `results/<name>/<name>_pka.json` file to rebuild only the Excel report without re-running MolGpKa.

## What the script does

- **Prediction**: predicts from a SMILES string (from `ligands.smi`, direct SMILES, or derived from an `.sdf`; 3D SDF coordinates do not affect pKa). For a numbered `.sdf` listed in `ligands.smi`, it checks that both are the same molecule (stereochemistry ignored), stops if not, and uses the listed SMILES.
- **False-positive flagging**: automatically flags chemically non-basic nitrogens falsely matched as `Base` by MolGpKa's SMARTS rules — amides/ureas/thioureas/carbamates (primary, secondary, and tertiary), sulfonamides, aromatic 5-ring NH (pyrrole/indole), and phosphoramides. They are marked `[FP?]` in the terminal, styled in gray italic with a `Note` in Excel (or omitted with `--filter-false-positives`), and excluded from overview labels and SDF protonation.
- **Visual reports**: draws one row per site (pink = Acid, green = Base) with Henderson–Hasselbalch `% ionized` and `State` at `--ph` (default `7.4`), plus an `Overview` sheet and `*_overview.png` showing all real sites labeled on one 2D structure.
- **3D protonated SDF export (`--prepare-sdf`)**: deprotonates real acids with `pKa < pH` (`-1`), monoprotonates the single highest-pKa real base with `pKa >= pH` (`+1`, avoiding over-protonation of coupled basic sites), adds explicit hydrogens, generates ETKDGv3 3D coordinates, minimizes with MMFF94s, and writes the SDF to both `results/<name>/` and `results/docking_sdf/` with `NetCharge` and `ProtonationState` SDF properties. For MD parameterization, pass the reported net charge (e.g., `antechamber -nc 1` or `acpype -n 1` for `+1` ligands).

## Reading the results

- **Acid** pKa: the group loses its proton when the pH is above the pKa.
- **Base** pKa: the atom is protonated when the pH is below the pKa.
- At pH 7.4, an acid with pKa 13.2 stays neutral. A base with pKa 6.8 is about 20% protonated.
- Each site is predicted separately. In a molecule with several basic atoms close together, protonating one lowers the basicity of its neighbors, so do not protonate all of them from these values alone.

## Optional: checking against the website

Only for validating the scripts. Add the website file as a second argument:

```bash
python predict_pka_report.py 4.sdf ref_files/opt_molgpka_5949715_analog.rsmi_ligand4.xlsx
```

This prints `Matched N of M website rows`. A row matches when the acid/base type, the pKa (one decimal) and the highlighted atom position agree. If you see `No local match for website row ...`, the two results differ for that site.

### Comparison for ligands 2, 4 and 10

Every website site is also found locally on the same atom.

| Ligand | Website sites | pKa differences (website / local) |
|---|---|---|
| 2 | 10 | one site: 5.4 / 5.3 |
| 4 | 6 | none at one decimal |
| 10 | 8 | two sites: 6.9 / 6.8 and 5.4 / 5.5 |

The cause of these small differences is unknown. Rows that differ are reported as `No local match` by the optional check.

Local MolGpKa can also report extra basic sites on chemically non-basic nitrogens (such as amide, urea, or thiourea nitrogens from patterns 58 and 141 in `MolGpKa/src/utils/smarts_pattern.tsv`). `predict_pka_report.py` automatically detects and flags these as `[FP?]` (gray italic in Excel, omitted from overview labels and `--prepare-sdf`), and you can hide them from Excel completely with `--filter-false-positives`.
