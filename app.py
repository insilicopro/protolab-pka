"""ProtoLab pKa: predict ligand pKa, choose a protonation state, export it for docking or MD."""

import io
import os

import pandas as pd
import streamlit as st
from rdkit import Chem, RDLogger

from protolab import draw, export
from protolab.pka import analyze, apply_protonation, default_selection, enrich_sites, site_key

RDLogger.DisableLog("rdApp.*")

HERE = os.path.abspath(os.path.dirname(__file__))
SAMPLES = os.path.join(HERE, "local_samples")
NAVY, CYAN, AMBER, TEAL, MUTED = "#0B1730", "#22C7E8", "#FF9A3D", "#35D0C5", "#C9D5E8"

DEMO = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
    ("Erlotinib", "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"),
    ("Ciprofloxacin", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
]

st.set_page_config(page_title="ProtoLab pKa", page_icon="⚗️", layout="wide")

st.markdown(f"""<style>
:root {{ color-scheme: dark; }}
.stApp, [data-testid="stSidebar"] {{ background: {NAVY}; }}
.stApp, p, li, label, .stMarkdown {{ color: {MUTED}; }}
h1, h2, h3, h4 {{ color: #fff; letter-spacing: -0.02em; }}
h1 {{ font-size: 2.1rem; margin-bottom: 0; }}
a {{ color: {CYAN}; }}
.lede {{ font-size: 1.02rem; }}
.pill {{ display:inline-block; padding:2px 10px; margin-right:6px; border-radius:4px;
        background:#1c3057; color:#fff; font-size:.8rem; font-weight:600; }}
.plate {{ background:#12213f; border:1px solid #2a3d63; border-radius:10px; padding:14px; }}
.stButton>button, .stDownloadButton>button {{ border-radius:6px; font-weight:650; border:1px solid #5673a8;
        background:transparent; color:#fff; }}
.stButton>button[kind="primary"] {{ background:{AMBER}; color:{NAVY}; border-color:{AMBER}; }}
.stDownloadButton>button:hover, .stButton>button:hover {{ border-color:{CYAN}; color:{CYAN}; }}
[data-testid="stMetricValue"] {{ color:#fff; font-size:1.6rem; }}
hr {{ border-color:#2a3d63; }}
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


def smiles_from_molblock(text, name):
    """First molecule of an SDF or MOL file. Coordinates do not affect the prediction."""
    supplier = Chem.SDMolSupplier()
    supplier.SetData(text, sanitize=True, removeHs=True)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        mol = Chem.MolFromMolBlock(text)
    if mol is None:
        return None
    if mol.HasProp("_Name") and mol.GetProp("_Name").strip():
        name = mol.GetProp("_Name").strip()
    return name, Chem.MolToSmiles(mol)


@st.cache_data(show_spinner=False)
def run_prediction(name, smiles, ph):
    return analyze(smiles, ph=ph, name=name)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Input")
    text = st.text_area("SMILES, one per line", height=120, placeholder="CC(=O)Oc1ccccc1C(=O)O  aspirin")
    uploads = st.file_uploader("SDF or MOL files", type=["sdf", "mol"], accept_multiple_files=True)

    picked_demo = st.multiselect("Example molecules", [n for n, _ in DEMO], default=[])

    local_files = sorted(f for f in os.listdir(SAMPLES) if f.endswith((".sdf", ".mol"))) if os.path.isdir(SAMPLES) else []
    picked_local = st.multiselect("From local_samples/", local_files, default=[],
                                  help="Your own files. This folder is not part of the repository.") if local_files else []

    st.markdown("### Conditions")
    ph = st.slider("Target pH", 0.0, 14.0, 7.4, 0.1)
    hide_fp = st.checkbox("Hide likely false-positive sites", value=False,
                          help="Amide, (thio)urea, carbamate, sulfonamide, pyrrole or phosphoramide nitrogens "
                               "that the SMARTS rules match as bases but that are not basic.")
    run = st.button("Predict pKa", type="primary", width="stretch")

# ---------------------------------------------------------------- header
st.markdown("# ProtoLab pKa")
st.markdown(
    '<p class="lede">Predict the acidic and basic sites of a ligand, pick the protonation state you want '
    'at your pH, and export it ready for docking or MD. Predictions come from '
    '<a href="https://github.com/Xundrug/MolGpKa" target="_blank">MolGpKa</a>, a graph neural network.</p>',
    unsafe_allow_html=True)

molecules = parse_smiles_box(text)
for name in picked_demo:
    molecules.append(next((n, s) for n, s in DEMO if n == name))
for upload in uploads or []:
    parsed = smiles_from_molblock(upload.getvalue().decode("utf-8", "replace"), os.path.splitext(upload.name)[0])
    if parsed is None:
        st.warning(f"RDKit could not read {upload.name}.")
    else:
        molecules.append(parsed)
for filename in picked_local:
    with open(os.path.join(SAMPLES, filename)) as handle:
        parsed = smiles_from_molblock(handle.read(), os.path.splitext(filename)[0])
    if parsed:
        molecules.append(parsed)

if run and molecules:
    st.session_state["molecules"] = molecules
    st.session_state["ph"] = ph
    st.session_state.pop("selection", None)

if "molecules" not in st.session_state:
    st.info("Add a SMILES string, upload an SDF or pick an example in the sidebar, then press **Predict pKa**.")
    st.stop()

molecules, ph = st.session_state["molecules"], st.session_state["ph"]

# ---------------------------------------------------------------- results
names = [n for n, _ in molecules]
chosen = st.selectbox("Molecule", range(len(molecules)), format_func=lambda i: names[i]) if len(molecules) > 1 else 0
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

left, right = st.columns([1.05, 1], gap="large")

with left:
    st.markdown("#### Predicted sites")
    st.caption(f"pH {ph:g}. Tick a row to apply that state. Acids lose a proton above their pKa, "
               f"bases gain one below it.")
    frame = pd.DataFrame([{
        "Apply": site_key(s) in selected,
        "Type": s["acid_or_base"],
        "Atom": f"{s['element']}{s['heavy_atom_idx']}",
        "pKa": round(s["pKa"], 2),
        f"% ionized": s["pct_ionized"],
        "State at pH": s["state_at_ph"],
        "Note": s["note"],
    } for s in shown])

    edited = st.data_editor(
        frame, hide_index=True, width="stretch", key=f"editor::{key}",
        disabled=[c for c in frame.columns if c != "Apply"],
        column_config={
            "Apply": st.column_config.CheckboxColumn("Apply", help="Charge this site in the exported structure"),
            "pKa": st.column_config.NumberColumn(format="%.2f"),
            "% ionized": st.column_config.ProgressColumn(f"% ionized at pH {ph:g}", min_value=0, max_value=100,
                                                         format="%.0f%%"),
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

with right:
    st.markdown("#### Structure")
    st.caption("Ringed atoms are predicted sites; a star marks a state you applied. "
               "Flagged false positives are not drawn.")
    st.markdown(f'<div class="plate">{draw.sites_svg(data, mol_no_h, selected_keys=selected)}</div>',
                unsafe_allow_html=True)
    st.markdown(f'<span class="pill" style="background:#7a2740">Acid</span>'
                f'<span class="pill" style="background:#17554f">Base</span>'
                f'<span class="pill" style="background:#7a4a14">Both</span>', unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------- state and export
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

st.markdown(f"**State:** {description}")
st.code(Chem.MolToSmiles(mol_state), language="text")

if net_charge:
    st.caption(f"For MD parameterisation pass this charge, for example `antechamber -nc {net_charge}` "
               f"or `acpype -n {net_charge}`.")

st.markdown("#### Download")
make_3d = st.checkbox("Generate a 3D conformer for SDF and PDB", value=True,
                      help="Off: the SDF is written flat, without coordinates. Takes a few seconds when on.")

download_cols = st.columns(3)
download_cols[0].download_button("Site table (CSV)", export.to_csv(data), f"{name}_pka_pH{ph:g}.csv",
                                 "text/csv", width="stretch")

if make_3d:
    try:
        with st.spinner("Embedding and minimising"):
            mol_3d, force_field = export.build_3d(mol_state)
            mol_3d = export.tag(mol_3d, data, net_charge, description, force_field)
        tag_state = "prot" if net_charge else "neutral"
        download_cols[1].download_button("Structure (SDF)", export.to_sdf(mol_3d),
                                         f"{name}_pH{ph:g}_{tag_state}.sdf", "chemical/x-mdl-sdfile",
                                         width="stretch")
        download_cols[2].download_button("Structure (PDB)", export.to_pdb(mol_3d, data, net_charge, description),
                                         f"{name}_pH{ph:g}_{tag_state}.pdb", "chemical/x-pdb",
                                         width="stretch")
        st.caption(f"Minimised in vacuum with {force_field}, from an ETKDGv3 embedding.")
    except ValueError as exc:
        st.error(str(exc))
else:
    flat = Chem.MolToMolBlock(mol_state)
    download_cols[1].download_button("Structure (SDF, no coordinates)", flat + "$$$$\n",
                                     f"{name}_pH{ph:g}_flat.sdf", "chemical/x-mdl-sdfile", width="stretch")

with st.expander("What these files are, and what they are not"):
    st.markdown(f"""
- **pKa values** come from MolGpKa. Its authors trained it on ACD/pKa values for 1.6 million ChEMBL
  compounds, so it reproduces that program's predictions rather than measured constants. Treat every
  value as an estimate and check anything that decides a charge.
- **Each site is predicted on its own.** When two basic atoms sit close together, protonating one lowers
  the basicity of the other, so do not charge them all from these numbers alone. The table flags such pairs.
- **Only the SMILES matters.** Coordinates in an uploaded SDF do not change the prediction.
- **The 3D structure is generated here**, not measured: one low-energy conformer from a distance-geometry
  embedding, minimised in vacuum. It is a starting point for docking or minimisation, not a bound pose.
  The coordinates of an SDF you uploaded are not kept.
- **PDB files carry no bond orders** and store charges poorly. Use the SDF for docking and for building
  MD parameters; keep the PDB for viewers and for tools that insist on it.
- **Not for clinical or regulatory use.**
""")

st.divider()
st.caption("pKa model: [MolGpKa](https://github.com/Xundrug/MolGpKa) (MIT) — Pan, Wang, Li, Zhang and Ji, "
           "*J. Chem. Inf. Model.* **2021**, 61, 3159–3165. Chemistry toolkit: RDKit. "
           "Built by [InSilicoPro](https://insilicopro.com) · [YouTube](https://www.youtube.com/@InSilicoPro)")
