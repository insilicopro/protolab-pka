---
title: ProtoLab pKa
emoji: ⚗️
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
short_description: Predict ligand pKa and prepare a protonation state for docking
---

# ProtoLab pKa

Predict the acidic and basic sites of a small molecule, choose the protonation
state you want at a given pH, and export the result ready for docking or MD.

Preparing a ligand usually means guessing its charge, or pasting SMILES into a web
server one molecule at a time and reading the numbers off by hand. This does the
whole step: predicted pKa for every ionisable atom, the fraction ionised at your pH,
a proposed state you can override atom by atom, and SDF, PDB and CSV downloads that
record the pH and the net charge.

Built by [InSilicoPro](https://insilicopro.com).

## What it does

1. **Input** — SMILES (one per line), or an uploaded `.sdf` / `.mol` file.
2. **Predict** — every ionisable site, with its pKa, from
   [MolGpKa](https://github.com/Xundrug/MolGpKa).
3. **Decide** — the percentage ionised at your target pH, a suggested state, and a
   table where you tick the sites to charge.
4. **Export** — SDF (3D, with the pH, net charge and state as properties), PDB, and
   a CSV of the site table.

Nitrogens that the underlying SMARTS rules flag as bases but that are not basic —
amide, (thio)urea, carbamate, sulfonamide, pyrrole-type and phosphoramide — are
marked as likely false positives and left out of the proposed state. Where two real
basic centres sit within four bonds, the table says so, because protonating one
lowers the other and the model scores each site on its own.

## What it does not cover

Input is checked before anything is predicted, and a molecule outside this scope is set
aside with its reason while the rest of a batch goes through:

- **Elements**: only H, B, C, N, O, F, P, S, Cl, Br and I. Anything else — a transition
  metal above all — is refused, because MolGpKa was trained on organic drug-like
  molecules and MMFF94s has no parameters for metal centres. A pKa for a cobalt complex
  would look as confident as any other and mean nothing.
- **Dummy or query atoms** (`*`): send a complete structure.
- **More than one fragment**: send the ligand on its own. A counter-ion is not stripped
  silently, because that would change the net charge written into the export.

For a metal complex the workflow is: predict the free, uncoordinated ligand here to
settle its peripheral protonation states, then treat the metal centre separately —
partial charges and coordination geometry from DFT (ORCA, Psi4), or a bonded model built
with [MCPB.py](https://ambermd.org/tutorials/advanced/tutorial20/mcpbpy.htm).

## Running it locally

```bash
conda create -n protolab-pka python=3.10
conda activate protolab-pka
pip install -r requirements.txt
streamlit run app.py
```

Verified in a clean environment on macOS (Apple silicon): Python 3.10.22,
streamlit 1.65.0, rdkit 2026.09.2, numpy 2.2.6, pandas 2.3.3. No GPU and no torch:
the network runs in NumPy, so a prediction takes about 50 ms per molecule on a
laptop CPU.

```bash
python tests/test_app.py                                  # drives the app headlessly
python tests/test_guardrail.py                            # metal and element guardrail
python tests/test_parity.py /path/to/MolGpKa/src          # needs the upstream stack
```

Put your own `.sdf` or `.mol` files in `local_samples/` and they appear in the
sidebar as a quick-load list. That folder is git-ignored, along with `results/`,
`ref_files/` and `backup/`, so private structures stay on your machine.

## What is in the repository

```
app.py                       Streamlit interface
.streamlit/config.toml       light InSilicoPro theme (slate blue on cool off-white)
protolab/
  pka.py                     sites, false-positive rules, Henderson-Hasselbalch, protonation
  export.py                  ETKDGv3 + MMFF94s 3D build, SDF / PDB / CSV writers
  draw.py                    2D depiction: rings on the sites, pKa badges in free space
  molgpka/                   vendored MolGpKa inference (see below)
scripts/
  predict_pka_report.py      command-line batch version, writes JSON / XLSX / PNG / SDF
  convert_weights.py         regenerates the .npz weights from upstream .pth
tests/
  test_parity.py             checks this code against upstream MolGpKa
  test_guardrail.py          checks metal complexes never reach the model
  test_app.py                drives the interface headlessly
docs/                        notes kept from the original command-line tool
```

## MolGpKa

The pKa model is [MolGpKa](https://github.com/Xundrug/MolGpKa) by Xiaolin Pan,
Hao Wang, Cuiyu Li, John Z. H. Zhang and Changge Ji, published as *MolGpKa: A Web
Server for Small Molecule pKa Prediction Using a Graph-Convolutional Neural
Network*, **J. Chem. Inf. Model.** 2021, 61(7), 3159–3165
([10.1021/acs.jcim.1c00075](https://doi.org/10.1021/acs.jcim.1c00075)). It is MIT
licensed; the licence text ships as `protolab/molgpka/LICENSE_MolGpKa.md`. The
authors trained it on ACD/pKa values for 1.6 million ChEMBL compounds, so it
reproduces that program's predictions rather than measured constants.

`protolab/molgpka/` vendors the inference code and weights so this repository runs
on its own. Three things changed, and nothing else:

- **The network runs in NumPy.** Upstream builds it with torch-geometric and
  torch-scatter. torch-scatter has no general wheels and compiles against the exact
  torch build, which breaks CPU-only Spaces, and torch alone would pull in about two
  gigabytes of CUDA wheels to evaluate 2.9 M parameters over a few dozen atoms.
  `model.py` does the same arithmetic in NumPy. The upstream files are kept verbatim
  under `_upstream_reference/` for comparison, and `tests/test_parity.py` runs both
  paths over 16 molecules and requires every site to agree.
- **The weights are stored as `.npz`.** `scripts/convert_weights.py` reads the
  upstream `.pth` files and writes the same arrays, comparing every tensor after the
  round trip. No value is altered.
- **Paths are resolved from the package**, not from the working directory, and the
  two models are loaded once instead of being read from disk for every atom.

## Status

The project's own licence is not decided yet, so this repository carries none; the
MolGpKa licence above covers the vendored model and must stay with it. Predictions
are estimates for research use, not for clinical or regulatory work.
