"""Drive the Streamlit app headlessly: enter a molecule, run it, read the result.

    python tests/test_app.py
"""

import os
import sys

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app.py")

NAME, PH = "ciprofloxacin", "7.4"
SMILES = "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"
EDITOR_KEY = f"editor::{NAME}|{SMILES}|{PH}"  # app.py builds the key this way


def main():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP, default_timeout=120).run()
    if app.exception:
        print("FAILED on first load:", app.exception[0].value)
        return 1
    print(f"loads clean: {len(app.markdown)} markdown blocks, "
          f"{len(app.text_area)} text areas, {len(app.slider)} sliders, {len(app.button)} buttons")

    app.text_area[0].input(f"{SMILES} {NAME}").run()
    app.slider[0].set_value(float(PH)).run()
    app.button[0].click().run()
    if app.exception:
        print("FAILED after Predict:", app.exception[0].value)
        return 1

    labels = {m.label: m.value for m in app.metric}
    print("metrics:", labels)
    if "Net charge" not in labels:
        print("FAILED: no results were rendered")
        return 1
    if labels["Net charge"] != "+0":
        print(f"FAILED: ciprofloxacin at pH 7.4 should be a zwitterion (net 0), got {labels['Net charge']}")
        return 1

    # Streamlit names the editor "data_editor" from 1.66 and "dataframe" before that.
    editors = app.get("data_editor") or app.get("dataframe")
    if not editors:
        print("FAILED: the site table was not rendered")
        return 1
    rows = editors[0].value
    print(f"site table: {len(rows)} rows, columns {list(rows.columns)}")
    print(rows.to_string(index=False))

    downloads = [b.label for b in app.get("download_button")]
    print("downloads:", downloads)
    if len(downloads) != 3:
        print(f"FAILED: expected CSV, SDF and PDB buttons, got {downloads}")
        return 1

    # Untick every site: the molecule must fall back to neutral without an error.
    app.session_state[EDITOR_KEY] = {
        "edited_rows": {i: {"Apply": False} for i in range(len(rows))},
        "added_rows": [], "deleted_rows": [],
    }
    app.run()
    if app.exception:
        print("FAILED after clearing the selection:", app.exception[0].value)
        return 1
    neutral = {m.label: m.value for m in app.metric}
    print("after clearing:", neutral)
    if neutral["Net charge"] != "+0" or neutral["States applied"] != "0":
        print(f"FAILED: clearing the table should give 0 states and net 0, got {neutral}")
        return 1

    # A SMILES RDKit cannot read must be reported, not raised.
    bad = AppTest.from_file(APP, default_timeout=120).run()
    bad.text_area[0].input("not-a-molecule").run()
    bad.button[0].click().run()
    if bad.exception:
        print("FAILED on bad input:", bad.exception[0].value)
        return 1
    if not bad.error:
        print("FAILED: a SMILES RDKit cannot read produced no message")
        return 1
    if "not-a-molecule" not in bad.error[0].value:
        print(f"FAILED: the message does not quote the input: {bad.error[0].value}")
        return 1
    print("bad SMILES handled:", bad.error[0].value.replace("\n", " "))

    # A batch with a metal complex in it: the complex is set aside, the rest runs.
    mixed = AppTest.from_file(APP, default_timeout=180).run()
    mixed.text_area[0].input(
        "CC(=O)[O-].CC(=O)[O-].[Co+2] cobalt acetate\n"
        "[cH-]1cccc1.[cH-]1cccc1.[Fe+2] ferrocene\n"
        f"{SMILES} {NAME}").run()
    mixed.button[0].click().run()
    if mixed.exception:
        print("FAILED on the mixed batch:", mixed.exception[0].value)
        return 1
    if not mixed.warning:
        print("FAILED: the metal complexes were not reported")
        return 1
    banner = mixed.warning[0].value
    for token in ("cobalt acetate", "ferrocene", "Co", "Fe", "MCPB.py"):
        if token not in banner:
            print(f"FAILED: the banner does not mention {token!r}")
            return 1
    labels = {m.label: m.value for m in mixed.metric}
    if labels.get("Net charge") != "+0":
        print(f"FAILED: the organic molecule did not go through: {labels}")
        return 1
    print("mixed batch: 2 set aside, ciprofloxacin still predicted ->", labels)

    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
