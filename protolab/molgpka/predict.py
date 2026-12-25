#!/usr/bin/env python
# coding: utf-8
#
# From MolGpKa (https://github.com/Xundrug/MolGpKa), src/predict_pka.py, MIT licence.
# See LICENSE_MolGpKa.md.
#
# Changes from upstream: the two models are loaded once and kept, instead of being
# read from disk for every ionisable atom; weights are found next to this file; and
# the NumPy `GCNNet` from model.py replaces the torch-geometric one.

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

from .descriptor import mol2vec
from .ionization_group import get_ionization_aid
from .model import load_model

RDLogger.DisableLog("rdApp.*")


def model_pred(m2, aid, model):
    """Predict one site's pKa. The model is the cached acid or base network."""
    x, edge_index = mol2vec(m2, aid)
    return float(model(x, edge_index)[0][0])


def predict_acid(mol):
    model_acid = load_model("acid")
    return {aid: model_pred(mol, aid, model_acid) for aid in get_ionization_aid(mol, acid_or_base="acid")}


def predict_base(mol):
    model_base = load_model("base")
    return {aid: model_pred(mol, aid, model_base) for aid in get_ionization_aid(mol, acid_or_base="base")}


def predict(mol, uncharged=True):
    base_dict, acid_dict, _ = predict_for_protonate(mol, uncharged=uncharged)
    return base_dict, acid_dict


def predict_for_protonate(mol, uncharged=True):
    """Return (base pKa by atom index, acid pKa by atom index, the molecule they index).

    The indices belong to the returned molecule, not the one passed in: it is
    neutralised, round-tripped through SMILES (which can reorder atoms) and given
    explicit hydrogens. Base indices point at the heavy atom; acid indices point at
    the ionisable hydrogen, so its neighbour is the heavy atom that carries it.
    """
    if uncharged:
        un = rdMolStandardize.Uncharger()
        mol = un.uncharge(mol)
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    mol = AllChem.AddHs(mol)
    base_dict = predict_base(mol)
    acid_dict = predict_acid(mol)
    return base_dict, acid_dict, mol
