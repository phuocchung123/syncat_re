"""Unit tests for RDKit chemical feature extraction, caching, coverage, and scaling."""

import os
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chemical_features import (  # noqa: E402
    ChemicalFeatureCache,
    ChemicalFeatureConfig,
    DescriptorScaler,
    ELECTRONIC_DESCRIPTOR_NAMES,
    ELECTRONIC_RAW_DIM,
    PHYSCHEM_DESCRIPTOR_NAMES,
    PHYSCHEM_RAW_DIM,
    prepare_partition_features,
    split_reaction_slots,
)


def _full_feature_cfg(**kwargs) -> ChemicalFeatureConfig:
    params = {
        "use_morgan": True,
        "use_physchem": True,
        "use_electronic": True,
    }
    params.update(kwargs)
    return ChemicalFeatureConfig(**params)


def test_morgan_dimensions_determinism_and_count_log1p():
    cfg = _full_feature_cfg()
    cache1 = ChemicalFeatureCache(cfg)
    cache2 = ChemicalFeatureCache(cfg)
    smi = "CCOC(=O)c1cc(C)no1"
    f1 = cache1.get(smi)
    f2 = cache2.get(smi)

    assert f1.parse_ok and f1.morgan_valid
    assert f1.morgan.shape == (2048,)
    assert f1.morgan.dtype == np.float32
    np.testing.assert_array_equal(f1.morgan, f2.morgan)

    # Independent check against RDKit MorganGenerator count fingerprint + log1p
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    expected_counts = gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(smi))
    expected_log1p = np.log1p(expected_counts.astype(np.float32))
    np.testing.assert_allclose(f1.morgan, expected_log1p, atol=1e-6, rtol=1e-6)
    assert np.any(expected_counts > 1), "Expected at least one repeated Morgan feature"

    # Chirality flag changes enantiomer representation
    r_en = cache1.get("C[C@H](O)CC")
    s_en = cache1.get("C[C@@H](O)CC")
    assert r_en.morgan_valid and s_en.morgan_valid
    assert not np.array_equal(r_en.morgan, s_en.morgan)


def test_descriptor_ordering_dimensions_and_canonical_caching():
    assert PHYSCHEM_RAW_DIM == 14
    assert len(PHYSCHEM_DESCRIPTOR_NAMES) == 14
    assert PHYSCHEM_DESCRIPTOR_NAMES[0] == "mol_wt"
    assert PHYSCHEM_DESCRIPTOR_NAMES[-1] == "num_stereocenters"

    assert ELECTRONIC_RAW_DIM == 16
    assert len(ELECTRONIC_DESCRIPTOR_NAMES) == 16
    assert ELECTRONIC_DESCRIPTOR_NAMES[:7] == (
        "gasteiger_min",
        "gasteiger_max",
        "gasteiger_mean",
        "gasteiger_std",
        "gasteiger_pos_sum",
        "gasteiger_neg_sum",
        "gasteiger_max_abs",
    )

    cache = ChemicalFeatureCache(_full_feature_cfg())
    f_a = cache.get("OCC")
    f_b = cache.get("CCO")
    assert f_a.canonical_smiles == f_b.canonical_smiles == "CCO"
    assert cache.misses == 1
    assert cache.hits == 1
    assert len(cache) == 1
    assert f_a.physchem.shape == (14,)
    assert f_a.physchem_valid.shape == (14,)
    assert np.all(f_a.physchem_valid)
    assert f_a.electronic.shape == (16,)
    assert f_a.electronic_valid.shape == (16,)

    # Ethanol has O, no N, no halogen -> N and Hal stats MUST be NaN / False
    assert f_a.has_o and (not f_a.has_n) and (not f_a.has_halogen)
    assert np.all(f_a.electronic_valid[0:7])
    assert np.all(f_a.electronic_valid[10:13])
    assert not np.any(f_a.electronic_valid[7:10])
    assert np.all(np.isnan(f_a.electronic[7:10]))
    assert not np.any(f_a.electronic_valid[13:16])
    assert np.all(np.isnan(f_a.electronic[13:16]))


def test_disk_cache_roundtrip_and_key_mismatch(tmp_path):
    cfg = _full_feature_cfg()
    cache = ChemicalFeatureCache(cfg, cache_dir=str(tmp_path))
    f_orig = cache.get("Brc1cccnc1")
    path = cache.save_disk_cache()
    assert os.path.isfile(path)

    reloaded = ChemicalFeatureCache(cfg)
    assert reloaded.load_disk_cache(path) == 1
    f_loaded = reloaded.get("Brc1cccnc1")
    np.testing.assert_array_equal(f_orig.morgan, f_loaded.morgan)
    np.testing.assert_array_equal(f_orig.physchem_valid, f_loaded.physchem_valid)
    np.testing.assert_array_equal(f_orig.electronic_valid, f_loaded.electronic_valid)

    other_cfg = _full_feature_cfg(morgan_dim=1024)
    other_cache = ChemicalFeatureCache(other_cfg)
    with pytest.raises(ValueError, match="cache key mismatch"):
        other_cache.load_disk_cache(path)


def test_invalid_molecule_and_metal_catalyst_handling():
    cache = ChemicalFeatureCache(_full_feature_cfg())
    bad = cache.get("NOT_A_VALID_SMILES!!!")
    assert not bad.parse_ok
    assert not bad.morgan_valid
    assert not np.any(bad.physchem_valid)
    assert np.all(np.isnan(bad.physchem))
    assert not np.any(bad.electronic_valid)
    assert np.all(np.isnan(bad.electronic))

    # Buchwald-Hartwig Pd precatalyst (with '~' normalized to '-')
    pd_smi = "O=S(=O)(O[Pd]1c2ccccc2~c2ccccc2N~1)C(F)(F)F"
    pd_feat = cache.get(pd_smi)
    assert pd_feat.parse_ok
    # Metal-containing Gasteiger charge MUST either be strictly finite or explicitly invalid
    if not np.all(pd_feat.electronic_valid[0:7]):
        assert not np.any(pd_feat.electronic_valid)
        assert np.all(np.isnan(pd_feat.electronic))
        assert pd_feat.electronic_reason != ""
    else:
        assert np.all(np.isfinite(pd_feat.electronic[0:7]))


def test_missing_element_and_non_finite_gasteiger_masking_and_scaler(monkeypatch):
    import chemical_features as cf

    # Force a non-finite Gasteiger charge on a real molecule to verify rejection
    def _mock_compute(mol, nIter=12, throwOnParamFailure=True):
        del nIter, throwOnParamFailure
        for atom in mol.GetAtoms():
            atom.SetProp("_GasteigerCharge", "nan")

    monkeypatch.setattr(cf.AllChem, "ComputeGasteigerCharges", _mock_compute)
    cache = ChemicalFeatureCache(_full_feature_cfg())
    feat = cache.get("CCO")
    assert feat.parse_ok
    assert not np.any(feat.electronic_valid)
    assert np.all(np.isnan(feat.electronic))
    assert "non_finite_gasteiger_charge" in feat.electronic_reason

    # Zero-variance and all-invalid descriptor handling in DescriptorScaler
    raw = np.array([[5.0, np.nan, 1.0], [5.0, np.nan, 3.0]], dtype=np.float32)
    mask = np.array([[True, False, True], [True, False, True]], dtype=bool)
    scaler = DescriptorScaler("test", ("const", "missing", "var")).fit(raw, mask)
    assert scaler.zero_variance_mask.tolist() == [True, True, False]
    assert scaler.stds[0] == 1.0 and scaler.stds[1] == 1.0
    assert np.isclose(scaler.means[2], 2.0) and np.isclose(scaler.stds[2], 1.0)
    scaled, eff_mask = scaler.transform(raw, mask)
    assert eff_mask[:, 1].tolist() == [False, False]
    assert scaled[:, 0].tolist() == [0.0, 0.0]
    assert scaled[:, 1].tolist() == [0.0, 0.0]
    assert np.allclose(scaled[:, 2], [-1.0, 1.0])

    # Serialization roundtrip + ordering mismatch rejection
    payload = scaler.to_dict()
    restored = DescriptorScaler.from_dict(payload)
    restored.verify_compatible(payload)
    bad_payload = dict(payload, descriptor_names=["var", "missing", "const"])
    with pytest.raises(ValueError, match="descriptor_names mismatch"):
        restored.verify_compatible(bad_payload)


def test_prepare_partition_features_and_coverage_report():
    cfg = _full_feature_cfg()
    cache = ChemicalFeatureCache(cfg)
    rsmis = [
        "CCO.CC(=O)O>>CCOC(=O)C",
        "CCC.NOT_VALID>>CCC",
    ]
    r_masks = np.array([[True, True, False], [True, True, False]], dtype=bool)
    p_masks = np.array([[True], [True]], dtype=bool)
    pack = prepare_partition_features(
        rsmis, 3, 1, cfg, cache, r_masks=r_masks, p_masks=p_masks, fit_scalers=True
    )
    assert pack["r_mol_idx"].shape == (2, 3)
    assert np.all(pack["r_mol_idx"][:, 2] == 0)  # PAD slot strictly index 0
    assert np.all(pack["table"].morgan[0] == 0.0)
    assert not bool(pack["table"].morgan_valid[0])
    cov = pack["coverage"]
    assert cov["morgan"]["n_unsupported_molecules"] == 1
    assert cov["electronic"]["n_unsupported_molecules"] >= 1
    assert len(cov["electronic"]["unsupported_molecules"]) >= 1

    # Slot mismatch raises loudly
    with pytest.raises(ValueError, match="misalignment"):
        prepare_partition_features(
            rsmis, 3, 1, cfg, cache, r_masks=np.ones((2, 3), dtype=bool), p_masks=p_masks
        )
    r_slots, p_slots = split_reaction_slots("A.B>>C", 4, 2)
    assert r_slots == ["A", "B", "", ""] and p_slots == ["C", ""]
