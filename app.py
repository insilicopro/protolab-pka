"""ProtoLab pKa: predict ligand pKa, choose a protonation state, export it for docking or MD."""

import os

import pandas as pd
import streamlit as st
from rdkit import Chem, RDLogger

from protolab import draw, export
from protolab.pka import (UNSUPPORTED_GUIDANCE, UnsupportedMolecule, analyze, apply_protonation,
                          check_supported, default_selection, enrich_sites, site_key)

RDLogger.DisableLog("rdApp.*")

HERE = os.path.abspath(os.path.dirname(__file__))
SAMPLES = os.path.join(HERE, "local_samples")

INK, MUTED, LINE = "#16222F", "#5A6B7C", "#DCE3EA"
SURFACE, SLATE = "#FFFFFF", "#2C5F8A"

DEMO = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
    ("Erlotinib", "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"),
    ("Ciprofloxacin", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
]

st.set_page_config(page_title="ProtoLab pKa", page_icon="⚗", layout="centered")

st.markdown(f"""<style>
.block-container {{ max-width: 920px; padding-top: 2.6rem; padding-bottom: 4rem; }}
h1 {{ font-size: 1.95rem; font-weight: 680; letter-spacing: -0.021em; margin-bottom: .2rem; }}
h2, h3, h4 {{ letter-spacing: -0.012em; }}
.lede {{ color: {MUTED}; font-size: 1.02rem; line-height: 1.55; max-width: 62ch; margin: 0 0 .4rem; }}
hr {{ margin: 1.9rem 0 1.5rem; border: 0; border-top: 1px solid {LINE}; }}

/* Section heading: a quiet rule rather than a heavy box. */
.sec {{ font-size: .95rem; font-weight: 650; color: {INK}; margin: 0 0 .15rem;
       padding-bottom: .4rem; border-bottom: 1px solid {LINE}; }}
.hint {{ color: {MUTED}; font-size: .86rem; line-height: 1.5; margin: .5rem 0 .9rem; }}

/* The figure panel: one hairline frame, generous room, no shadow. */
.figure {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 10px;
          padding: 26px 30px; margin: .2rem 0 .7rem; }}
.figure svg {{ width: 100%; max-width: 740px; height: auto; display: block; margin: 0 auto; }}
/* A wide molecule on a phone would shrink to an unreadable strip, so below this
   width the figure keeps a legible size and scrolls inside its own card. */
@media (max-width: 560px) {{
  .figure {{ padding: 16px 14px; overflow-x: auto; }}
  .figure svg {{ min-width: 440px; }}
}}
.legend {{ display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center;
          color: {MUTED}; font-size: .84rem; margin: 0 0 .2rem; }}
.key {{ display: inline-flex; align-items: center; gap: 7px; }}
.dot {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
.chip {{ display: inline-block; padding: 1px 7px; border-radius: 5px; font-size: .74rem;
        font-weight: 650; line-height: 1.5; }}

/* Metrics: a single ruled strip, not four boxes. */
[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 9px;
                           padding: 12px 14px 10px; }}
[data-testid="stMetricLabel"] p {{ font-size: .78rem !important; color: {MUTED} !important;
                                  font-weight: 550 !important; }}
[data-testid="stMetricValue"] {{ font-size: 1.42rem; font-weight: 640; color: {INK};
                                letter-spacing: -0.02em; }}

/* Table and code */
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 9px; }}
.stCodeBlock, pre {{ border: 1px solid {LINE} !important; border-radius: 9px !important;
                    background: {SURFACE} !important; }}
.stCodeBlock code, pre code {{ font-size: .86rem !important; color: {INK} !important;
                              white-space: pre-wrap !important; word-break: break-all; }}

/* Buttons: outlined by default, solid slate for the one action that runs the model. */
.stButton > button, .stDownloadButton > button {{
    border-radius: 7px; font-weight: 600; border: 1px solid {LINE}; background: {SURFACE};
    color: {INK}; padding: .42rem 1rem; transition: border-color .12s, color .12s; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {SLATE}; color: {SLATE}; }}
.stButton > button[kind="primary"] {{ background: {SLATE}; border-color: {SLATE}; color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: #24507a; border-color: #24507a; color: #fff; }}

[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 2rem; }}
[data-testid="stExpander"] {{ border: 1px solid {LINE}; border-radius: 9px; background: {SURFACE}; }}
[data-testid="stExpander"] summary {{ font-weight: 600; font-size: .9rem; }}
footer, #MainMenu, [data-testid="stAppDeployButton"] {{ visibility: hidden; }}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- input helpers
def parse_smiles_box(text):
    """Read 'SMILES' or 'SMILES name' or 'name SMILES', one molecule per line."""
    out = []
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        smiles, name = parts[0], " ".join(parts[1:]) or f"molecule{n}"
        if Chem.MolFromSmiles(smiles) is None and len(parts) > 1:
            smiles, name = parts[-1], " ".join(parts[:-1])  # 'name SMILES' order
        out.append((name, smiles))
    return out


def molecules_from_molblock(text, stem):
    """Every record of an SDF or MOL file. Coordinates do not affect the prediction.

    A record is named after its own title line when it has one, otherwise after the
    file, numbered when the file holds more than one.
    """
    supplier = Chem.SDMolSupplier()
    supplier.SetData(text, sanitize=True, removeHs=True)
    mols = [m for m in supplier if m is not None]
    if not mols:
        single = Chem.MolFromMolBlock(text)
        if single is None:
            return []
        mols = [single]

    out = []
    for i, mol in enumerate(mols, start=1):
        title = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        name = title or (f"{stem} {i}" if len(mols) > 1 else stem)
        out.append((name, Chem.MolToSmiles(mol)))
    return out


@st.cache_data(show_spinner=False)
def run_prediction(name, smiles, ph):
    return analyze(smiles, ph=ph, name=name)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<p class="sec">Input</p>', unsafe_allow_html=True)
    text = st.text_area("SMILES, one per line", height=110,
                        placeholder="CC(=O)Oc1ccccc1C(=O)O  aspirin")
    uploads = st.file_uploader("SDF or MOL files", type=["sdf", "mol"], accept_multiple_files=True)
    picked_demo = st.multiselect("Example molecules", [n for n, _ in DEMO], default=[])

    local_files = sorted(f for f in os.listdir(SAMPLES) if f.endswith((".sdf", ".mol"))) \
        if os.path.isdir(SAMPLES) else []
    picked_local = st.multiselect("From local_samples/", local_files, default=[],
                                  help="Your own files. This folder is not part of the repository.") \
        if local_files else []

    st.markdown('<p class="sec">Conditions</p>', unsafe_allow_html=True)
    ph = st.slider("Target pH", 0.0, 14.0, 7.4, 0.1)
    hide_fp = st.checkbox("Hide likely false-positive sites", value=False,
                          help="Amide, (thio)urea, carbamate, sulfonamide, pyrrole or phosphoramide "
                               "nitrogens that the SMARTS rules match as bases but that are not basic.")
    st.write("")
    run = st.button("Predict pKa", type="primary", width="stretch")

# ---------------------------------------------------------------- header
st.markdown("# ProtoLab pKa")
st.markdown(
    '<p class="lede">Predict the acidic and basic sites of a ligand, choose the protonation state '
    'you want at your pH, and export it ready for docking or MD. Predictions come from '
    '<a href="https://github.com/Xundrug/MolGpKa">MolGpKa</a>, a graph neural network.</p>',
    unsafe_allow_html=True)

molecules = parse_smiles_box(text)
for name in picked_demo:
    molecules.append(next((n, s) for n, s in DEMO if n == name))
for upload in uploads or []:
    parsed = molecules_from_molblock(upload.getvalue().decode("utf-8", "replace"),
                                     os.path.splitext(upload.name)[0])
    if not parsed:
        st.warning(f"RDKit could not read {upload.name}.")
    molecules.extend(parsed)
for filename in picked_local:
    with open(os.path.join(SAMPLES, filename)) as handle:
        molecules.extend(molecules_from_molblock(handle.read(), os.path.splitext(filename)[0]))

if run and molecules:
    st.session_state["molecules"] = molecules
    st.session_state["ph"] = ph
    st.session_state.pop("selection", None)

if "molecules" not in st.session_state:
    st.info("Add a SMILES string, upload an SDF or pick an example in the sidebar, "
            "then press **Predict pKa**.")
    st.stop()

molecules, ph = st.session_state["molecules"], st.session_state["ph"]

# --- what this tool can answer for ---------------------------------------
# Checked before anything is predicted, and one molecule at a time, so a metal
# complex in a batch is set aside while the organic ones go through as usual.
accepted, unsupported, unreadable = [], [], []
for entry in molecules:
    mol = Chem.MolFromSmiles(entry[1])
    if mol is None:
        unreadable.append(entry)
        continue
    try:
        check_supported(mol, entry[0])
    except UnsupportedMolecule as exc:
        unsupported.append((entry[0], str(exc)))
        continue
    accepted.append(entry)

if unsupported:
    # check_supported() already opens its message with the molecule's name; bold it there
    # rather than printing the name twice.
    listed = "\n".join(f"- {reason.replace(name, f'**{name}**', 1)}"
                       for name, reason in unsupported)
    word = "molecule" if len(unsupported) == 1 else "molecules"
    st.warning(f"**Set aside {len(unsupported)} {word}, not predicted**\n\n{listed}\n\n"
               f"{UNSUPPORTED_GUIDANCE}")

if unreadable:
    listed = "\n".join(f"- **{name}** — `{smiles}`" for name, smiles in unreadable)
    word = "line" if len(unreadable) == 1 else "lines"
    st.error(f"**RDKit could not read {len(unreadable)} {word}**\n\n{listed}")

if not accepted:
    st.stop()
molecules = accepted

# ---------------------------------------------------------------- results
names = [n for n, _ in molecules]
chosen = st.selectbox("Molecule", range(len(molecules)),
                      format_func=lambda i: names[i]) if len(molecules) > 1 else 0
name, smiles = molecules[chosen]

try:
    with st.spinner(f"Predicting pKa for {name}"):
        data = run_prediction(name, smiles, ph)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

data = dict(data)  # the cached copy stays untouched
data["sites"] = [dict(s) for s in data["sites"]]
mol_no_h = enrich_sites(data, ph)

shown = [s for s in data["sites"] if not (hide_fp and s["likely_false_positive"])]
if not shown:
    st.warning("No ionisable site was found in this molecule.")
    st.stop()

key = f"{name}|{smiles}|{ph}"
if st.session_state.get("selection_key") != key:
    st.session_state["selection_key"] = key
    st.session_state["selection"] = default_selection(data)
selected = set(st.session_state["selection"])

# --- structure ---------------------------------------------------
st.markdown('<p class="sec">Structure</p>', unsafe_allow_html=True)
st.markdown(f'<div class="figure">{draw.sites_svg(data, mol_no_h, selected_keys=selected)}</div>',
            unsafe_allow_html=True)
keys = "".join(f'<span class="key"><span class="dot" style="background:{c}"></span>{n}</span>'
               for n, c in draw.COLORS.items())
sample = draw.COLORS["Acid"]  # the chips below are real acid badges, at the colour they render in
st.markdown(
    f'<p class="legend">{keys}'
    f'<span class="key"><span class="chip" style="background:{sample};color:#fff">A 3.4</span>'
    f'applied</span>'
    f'<span class="key"><span class="chip" style="border:1.3px solid {sample};color:{sample};'
    f'background:#fff">A 3.4</span>not applied</span></p>', unsafe_allow_html=True)
st.markdown('<p class="hint">Each ring marks a predicted site and its badge gives the pKa. '
            'Sites flagged as likely false positives are not drawn.</p>', unsafe_allow_html=True)

# --- state -------------------------------------------------------
try:
    mol_state, net_charge, description = apply_protonation(data, selected)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

cols = st.columns(4)
cols[0].metric("Sites found", len(data["sites"]))
cols[1].metric("States applied", len(selected))
cols[2].metric("Net charge", f"{net_charge:+d}")
cols[3].metric("Target pH", f"{ph:g}")

st.write("")
st.markdown('<p class="sec">Predicted sites</p>', unsafe_allow_html=True)
st.markdown(f'<p class="hint">At pH {ph:g}. Tick a row to apply that state. Acids lose a proton '
            f'above their pKa, bases gain one below it. A site marked <i>near another basic '
            f'site</i> has a second basic atom within four bonds: protonating one lowers the '
            f'other, so the two pKa values cannot both be taken at face value.</p>',
            unsafe_allow_html=True)

frame = pd.DataFrame([{
    "Apply": site_key(s) in selected,
    "Type": s["acid_or_base"],
    "Atom": f"{s['element']}{s['heavy_atom_idx']}",
    "pKa": round(s["pKa"], 2),
    "% ionized": s["pct_ionized"],
    "State at pH": s["state_at_ph"],
    "Note": s["note"],
} for s in shown])

edited = st.data_editor(
    frame, hide_index=True, width="stretch", key=f"editor::{key}",
    disabled=[c for c in frame.columns if c != "Apply"],
    column_config={
        "Apply": st.column_config.CheckboxColumn("Apply", width="small",
                                                 help="Charge this site in the exported structure"),
        "Type": st.column_config.TextColumn("Type", width="small"),
        "Atom": st.column_config.TextColumn("Atom", width="small"),
        "pKa": st.column_config.NumberColumn("pKa", format="%.2f", width="small"),
        "% ionized": st.column_config.ProgressColumn(f"% ionized at pH {ph:g}", min_value=0,
                                                     max_value=100, format="%.0f%%"),
        "State at pH": st.column_config.TextColumn("State at pH", width="medium"),
        "Note": st.column_config.TextColumn("Note", width="medium"),
    })

new_selection = {site_key(s) for s, keep in zip(shown, edited["Apply"]) if keep}
hidden_selected = {k for k in selected if k not in {site_key(s) for s in shown}}
if new_selection | hidden_selected != selected:
    st.session_state["selection"] = new_selection | hidden_selected
    st.rerun()
selected = new_selection | hidden_selected

if st.button("Reset to the suggested state"):
    st.session_state["selection"] = default_selection(data)
    st.rerun()

st.divider()

# --- export ------------------------------------------------------
st.markdown('<p class="sec">Protonated state</p>', unsafe_allow_html=True)
st.markdown(f'<p class="hint">{description}.'
            + (f' For MD parameterisation pass this charge, for example '
               f'<code>antechamber -nc {net_charge}</code> or <code>acpype -n {net_charge}</code>.'
               if net_charge else '') + '</p>', unsafe_allow_html=True)
st.code(Chem.MolToSmiles(mol_state), language="text")

make_3d = st.checkbox("Generate a 3D conformer for the SDF and PDB", value=True,
                      help="Off: the SDF is written flat, without coordinates. "
                           "Takes a few seconds when on.")

download_cols = st.columns(3)
download_cols[0].download_button("Site table (CSV)", export.to_csv(data),
                                 f"{name}_pka_pH{ph:g}.csv", "text/csv", width="stretch")

if make_3d:
    try:
        with st.spinner("Embedding and minimising"):
            mol_3d, force_field = export.build_3d(mol_state)
            mol_3d = export.tag(mol_3d, data, net_charge, description, force_field)
        tag_state = "prot" if net_charge else "neutral"
        download_cols[1].download_button("Structure (SDF)", export.to_sdf(mol_3d),
                                         f"{name}_pH{ph:g}_{tag_state}.sdf",
                                         "chemical/x-mdl-sdfile", width="stretch")
        download_cols[2].download_button("Structure (PDB)",
                                         export.to_pdb(mol_3d, data, net_charge, description),
                                         f"{name}_pH{ph:g}_{tag_state}.pdb",
                                         "chemical/x-pdb", width="stretch")
        st.markdown(f'<p class="hint">One conformer from an ETKDGv3 embedding, minimised in vacuum '
                    f'with {force_field}.</p>', unsafe_allow_html=True)
    except ValueError as exc:
        st.error(str(exc))
else:
    download_cols[1].download_button("Structure (SDF, no coordinates)",
                                     Chem.MolToMolBlock(mol_state) + "$$$$\n",
                                     f"{name}_pH{ph:g}_flat.sdf", "chemical/x-mdl-sdfile",
                                     width="stretch")

with st.expander("What these files are, and what they are not"):
    st.markdown("""
- **pKa values** come from MolGpKa. Its authors trained it on ACD/pKa values for 1.6 million ChEMBL
  compounds, so it reproduces that program's predictions rather than measured constants. Treat every
  value as an estimate and check anything that decides a charge.
- **Each site is predicted on its own.** When two basic atoms sit close together, protonating one
  lowers the basicity of the other, so do not charge them all from these numbers alone. The table
  flags such pairs.
- **Only the SMILES matters.** Coordinates in an uploaded SDF do not change the prediction.
- **The 3D structure is generated here**, not measured: one low-energy conformer from a
  distance-geometry embedding, minimised in vacuum. It is a starting point for docking or
  minimisation, not a bound pose. The coordinates of an SDF you uploaded are not kept.
- **PDB files carry no bond orders** and store charges poorly. Use the SDF for docking and for
  building MD parameters; keep the PDB for viewers and for tools that insist on it.
- **Not for clinical or regulatory use.**
""")

st.markdown(
    f'<p class="hint" style="border-top:1px solid {LINE};padding-top:1rem;margin-top:1.6rem">'
    'pKa model: <a href="https://github.com/Xundrug/MolGpKa">MolGpKa</a> (MIT) — Pan, Wang, Li, '
    'Zhang and Ji, <i>J. Chem. Inf. Model.</i> 2021, 61, 3159–3165. Chemistry toolkit: RDKit. '
    'Built by <a href="https://insilicopro.com">InSilicoPro</a> · '
    '<a href="https://www.youtube.com/@InSilicoPro">YouTube</a></p>', unsafe_allow_html=True)
