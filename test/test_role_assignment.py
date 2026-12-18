"""Unit tests for chemical role assignment, role-pair indexing, and auditing."""

import json
import os
import sys

import numpy as np
import pytest
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from role_assignment import (  # noqa: E402
    BH_EXPECTED_SLOT_ROLES,
    ChemicalRole,
    BHRoleAssigner,
    GenericRoleAssigner,
    NUM_ROLES,
    NUM_UNORDERED_ROLE_PAIRS,
    SuzukiRoleAssigner,
    assign_batch_roles,
    audit_dataset_roles,
    build_role_assigner,
    collapse_roles_to_shared,
    compute_role_pair_ids,
    decode_role_pair_id,
    detect_ood_additive_overlap,
    extract_bh_additive_smiles,
    load_role_vocabulary,
    permute_roles_within_reactions,
    role_pair_id,
    role_pair_name,
    save_role_vocabulary,
)


SAMPLE_BH_RXN = (
    "Brc1cccnc1."
    "Cc1ccc(N)cc1."
    "O=S(=O)(O[Pd]1c2ccccc2-c2ccccc2N~1)C(F)(F)F."
    "CC(C)c1cc(C(C)C)c(-c2ccccc2P(C(C)(C)C)C(C)(C)C)c(C(C)C)c1."
    "CN(C)C(=NC(C)(C)C)N(C)C."
    "CCOC(=O)c1cc(C)no1"
    ">>Cc1ccc(Nc2cccnc2)cc1"
)

SAMPLE_BH_UNSEEN_ADDITIVE_RXN = (
    "Clc1ccc(OC)cc1."
    "Cc1ccc(N)cc1."
    "O=S(=O)(O[Pd]1c2ccccc2-c2ccccc2N-1)C(F)(F)F."
    "CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1."
    "CCN=P(N=P(N(C)C)(N(C)C)N(C)C)(N(C)C)N(C)C."
    "CC(C)c1cc(F)no1"
    ">>COc1ccc(Nc2ccc(C)cc2)cc1"
)

# Suzuki reaction with dppf (multi-fragment ligand) + BF3K + K3PO4 (origin-ambiguous [K+])
SAMPLE_SM_AMBIG_RXN = (
    "CC(=O)O~CC(=O)O~[Pd]."
    "CC(C)(C)P(C1=CC=C[CH]1)C(C)(C)C."
    "CC(C)(C)P(C1=CC=C[CH]1)C(C)(C)C."
    "CCc1cccc(CC)c1."
    "CO."
    "Cc1ccc2c(cnn2C2CCCCO2)c1[B-](F)(F)F."
    "Clc1ccc2ncccc2c1."
    "O."
    "O=P([O-])([O-])[O-]."
    "[Fe]."
    "[K+].[K+].[K+].[K+]"
    ">>Cc1ccc2c(cnn2C2CCCCO2)c1-c1ccc2ncccc2c1"
)

# Suzuki reaction with no ligand and no base (missing roles)
SAMPLE_SM_MISSING_ROLES_RXN = (
    "Brc1ccc2ncccc2c1."
    "CC(=O)O-CC(=O)O-[Pd]."
    "CCc1cccc(CC)c1."
    "CN(C)C=O."
    "Cc1ccc2c(cnn2C2CCCCO2)c1B1OC(C)(C)C(C)(C)O1."
    "O"
    ">>Cc1ccc2c(cnn2C2CCCCO2)c1-c1ccc2ncccc2c1"
)


def test_bh_role_assignment_canonical_and_unseen_additive():
    assigner = BHRoleAssigner(validate_structure=True, allow_reordered=False)
    res = assigner.assign(SAMPLE_BH_RXN)
    assert res.status == "ok"
    assert res.unknown_count == 0
    assert res.reactant_roles == BH_EXPECTED_SLOT_ROLES
    assert res.product_roles == (ChemicalRole.PRODUCT,)
    assert res.padded_reactant_role_ids(8) == [1, 2, 3, 4, 5, 6, 0, 0]
    res.validate_against_mask([True] * 6 + [False, False], [True])

    # Unseen substituted isoxazole additive generalizes without a lookup table
    res_unseen = assigner.assign(SAMPLE_BH_UNSEEN_ADDITIVE_RXN)
    assert res_unseen.status == "ok"
    assert res_unseen.reactant_roles == BH_EXPECTED_SLOT_ROLES


def test_bh_role_assignment_handles_reordering_and_strict_mode():
    left, right = SAMPLE_BH_RXN.split(">>")
    parts = left.split(".")
    reordered = ".".join([parts[5], parts[3], parts[0], parts[4], parts[2], parts[1]])
    reordered_rxn = f"{reordered}>>{right}"

    flexible = BHRoleAssigner(validate_structure=True, allow_reordered=True)
    res = flexible.assign(reordered_rxn)
    assert res.status == "ok"
    assert res.reactant_roles == (
        ChemicalRole.ADDITIVE,
        ChemicalRole.LIGAND,
        ChemicalRole.ELECTROPHILE,
        ChemicalRole.BASE,
        ChemicalRole.CATALYST,
        ChemicalRole.NUCLEOPHILE,
    )

    strict = BHRoleAssigner(validate_structure=True, allow_reordered=False)
    res_strict = strict.assign(reordered_rxn)
    assert res_strict.status == "failed"


def test_suzuki_role_assignment_multifragment_missing_and_ambiguity():
    assigner = SuzukiRoleAssigner(strict_local_only=False)
    res = assigner.assign(SAMPLE_SM_AMBIG_RXN)
    assert res.status == "ambiguous_origin"
    assert res.unknown_count == 0
    assert len(res.reactant_roles) == 14
    assert res.ambiguous_indices == (10, 11, 12, 13)
    assert res.reactant_roles.count(ChemicalRole.LIGAND) == 3  # 2x Cp-P + [Fe]
    assert res.reactant_roles.count(ChemicalRole.REAGENT) == 4  # 4x [K+]
    assert res.reactant_roles.count(ChemicalRole.SOLVENT) == 3  # Et2Ph + CO + O
    assert res.reactant_roles.count(ChemicalRole.CATALYST) == 1
    assert res.reactant_roles.count(ChemicalRole.ELECTROPHILE) == 1
    assert res.reactant_roles.count(ChemicalRole.NUCLEOPHILE) == 1
    assert res.reactant_roles.count(ChemicalRole.BASE) == 1

    # Strict local-only mode maps CCc1cccc(CC)c1 and ambiguous [K+] to UNKNOWN
    strict = SuzukiRoleAssigner(strict_local_only=True)
    res_strict = strict.assign(SAMPLE_SM_AMBIG_RXN)
    assert res_strict.status == "partial_unknown"
    assert res_strict.unknown_count == 5  # 1x Et2Ph + 4x ambiguous [K+]

    # Missing ligand and missing base handled cleanly
    res_min = assigner.assign(SAMPLE_SM_MISSING_ROLES_RXN)
    assert res_min.status == "ok"
    assert res_min.unknown_count == 0
    assert ChemicalRole.LIGAND not in res_min.reactant_roles
    assert ChemicalRole.BASE not in res_min.reactant_roles


def test_unknown_missing_multiple_roles_and_multiple_products():
    generic = GenericRoleAssigner()
    # Multiple solvents, two unknown organic substrates, two products
    rxn = "CCO.O.C1CCOC1.CC(=O)Cl.c1ccccc1N>>CC(=O)Nc1ccccc1.Cl"
    res = generic.assign(rxn)
    assert res.status == "partial_unknown"
    assert res.reactant_roles.count(ChemicalRole.SOLVENT) == 3
    assert res.reactant_roles.count(ChemicalRole.UNKNOWN) == 2
    assert res.product_roles == (ChemicalRole.PRODUCT, ChemicalRole.PRODUCT)

    # Invalid SMILES and missing '>>' are reported as failed without crashing
    bad_smiles = generic.assign("INVALID_SMILES.O>>CCO")
    assert bad_smiles.status == "failed"
    assert bad_smiles.reactant_roles[0] == ChemicalRole.UNKNOWN

    no_arrow = BHRoleAssigner().assign("CCO.O")
    assert no_arrow.status == "failed"
    assert no_arrow.reactant_roles == ()


def test_role_vocabulary_serialization_roundtrip(tmp_path):
    out_file = tmp_path / "role_vocab.json"
    saved = save_role_vocabulary(str(out_file), dataset="bh")
    loaded = load_role_vocabulary(str(out_file))
    assert loaded == saved
    assert loaded["num_roles"] == NUM_ROLES
    assert loaded["num_unordered_role_pairs"] == NUM_UNORDERED_ROLE_PAIRS
    assert loaded["roles"]["ELECTROPHILE"]["display_name"] == "ARYL_HALIDE"
    assert loaded["roles"]["NUCLEOPHILE"]["display_name"] == "AMINE"

    # Tampered vocabulary raises loudly
    bad_file = tmp_path / "bad_vocab.json"
    bad_payload = dict(loaded, num_roles=NUM_ROLES + 1)
    bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible role vocabulary"):
        load_role_vocabulary(str(bad_file))


def test_role_pair_id_bijection_symmetry_and_vectorized_parity():
    seen = set()
    # PAD with anything returns 0
    for r in range(NUM_ROLES):
        assert role_pair_id(0, r) == 0
        assert role_pair_id(r, 0) == 0
    assert decode_role_pair_id(0) == (ChemicalRole.PAD, ChemicalRole.PAD)

    for i in range(1, NUM_ROLES):
        for j in range(1, NUM_ROLES):
            pid_ij = role_pair_id(i, j)
            pid_ji = role_pair_id(j, i)
            assert pid_ij == pid_ji
            assert 1 <= pid_ij < NUM_UNORDERED_ROLE_PAIRS
            a, b = decode_role_pair_id(pid_ij)
            assert (int(a), int(b)) == (min(i, j), max(i, j))
            seen.add(pid_ij)
    assert len(seen) == NUM_UNORDERED_ROLE_PAIRS - 1

    # Vectorized PyTorch parity over every (i, j)
    grid = torch.arange(NUM_ROLES, dtype=torch.long)
    ri = grid.unsqueeze(1).expand(NUM_ROLES, NUM_ROLES)
    rj = grid.unsqueeze(0).expand(NUM_ROLES, NUM_ROLES)
    vec = compute_role_pair_ids(ri, rj)
    for i in range(NUM_ROLES):
        for j in range(NUM_ROLES):
            assert int(vec[i, j].item()) == role_pair_id(i, j)

    # Display naming for BH vs generic
    ah_add = role_pair_id(ChemicalRole.ELECTROPHILE, ChemicalRole.ADDITIVE)
    assert role_pair_name(ah_add, dataset="bh") == "ARYL_HALIDE__ADDITIVE"
    assert role_pair_name(ah_add, dataset="generic") == "ELECTROPHILE__ADDITIVE"


def test_bh_ood_additive_overlap_and_batch_helpers():
    # Same additive written with a non-canonical SMILES string still detected
    alt_add_rxn = SAMPLE_BH_RXN.replace("CCOC(=O)c1cc(C)no1", "O=C(OCC)c1cc(C)no1")
    assert extract_bh_additive_smiles(SAMPLE_BH_RXN) == extract_bh_additive_smiles(
        alt_add_rxn
    )

    overlap = detect_ood_additive_overlap(
        train_rsmis=[SAMPLE_BH_UNSEEN_ADDITIVE_RXN, alt_add_rxn],
        test_rsmis=[SAMPLE_BH_RXN],
    )
    assert overlap["n_excluded_train_rows"] == 1
    assert overlap["excluded_train_indices"] == [1]
    assert overlap["n_train_clean"] == 1
    assert overlap["overlapping_additives"] == ["CCOC(=O)c1cc(C)no1"]

    assigner = build_role_assigner("bh")
    r_mat, p_mat, assignments = assign_batch_roles(
        [SAMPLE_BH_RXN, SAMPLE_BH_UNSEEN_ADDITIVE_RXN],
        assigner,
        rmol_max_cnt=8,
        pmol_max_cnt=2,
    )
    assert r_mat.shape == (2, 8)
    assert p_mat.shape == (2, 2)
    assert len(assignments) == 2
    assert (r_mat[:, 6:] == 0).all()
    assert (p_mat[:, 1:] == 0).all()

    audit = audit_dataset_roles([SAMPLE_BH_RXN, SAMPLE_BH_UNSEEN_ADDITIVE_RXN], assigner)
    assert audit["n_reactions"] == 2
    assert audit["assignment_failures"] == 0
    assert audit["unknown_reactant_tokens"] == 0
    assert audit["reactant_known_coverage"] == 1.0


def test_role_control_transforms_shared_and_permuted():
    roles = torch.tensor([[1, 2, 3, 4, 0], [1, 5, 6, 0, 0]], dtype=torch.long)
    mask = roles > 0

    shared = collapse_roles_to_shared(roles, mask)
    expected = torch.tensor([[10, 10, 10, 10, 0], [10, 10, 10, 0, 0]], dtype=torch.long)
    assert torch.equal(shared, expected)

    perm1 = permute_roles_within_reactions(roles.numpy(), mask.numpy(), seed=123)
    perm2 = permute_roles_within_reactions(roles.numpy(), mask.numpy(), seed=123)
    np.testing.assert_array_equal(perm1, perm2)
    assert (perm1[~mask.numpy()] == 0).all()
    assert sorted(perm1[0, :4].tolist()) == [1, 2, 3, 4]
    assert sorted(perm1[1, :3].tolist()) == [1, 5, 6]
