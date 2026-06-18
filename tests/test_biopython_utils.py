"""Tests for protdbench/tools/biopython_utils.py.

These cover the pure (GPU-free, external-tool-free) helpers: sequence
composition checks, interface/clash detection, RMSD, and the secondary-structure
percentage arithmetic. DSSP-dependent paths (``calc_ss_percentage``) are not
covered here as they require the external ``dssp`` binary.
"""
import pytest


# ---------------------------------------------------------------------------
# calculate_percentages -- pure arithmetic for SS fractions
# ---------------------------------------------------------------------------
class TestCalculatePercentages:
    def test_basic_split(self, bu):
        # total=10, helix=5, sheet=3 -> loop=2
        assert bu.calculate_percentages(10, 5, 3) == (50.0, 30.0, 20.0)

    def test_zero_total_is_safe(self, bu):
        assert bu.calculate_percentages(0, 0, 0) == (0, 0, 0)

    def test_all_helix(self, bu):
        assert bu.calculate_percentages(4, 4, 0) == (100.0, 0.0, 0.0)

    def test_rounding_to_two_decimals(self, bu):
        h, s, l = bu.calculate_percentages(3, 1, 1)
        assert (h, s, l) == (33.33, 33.33, 33.33)


# ---------------------------------------------------------------------------
# validate_design_sequence -- composition notes
# ---------------------------------------------------------------------------
class TestValidateDesignSequence:
    def test_clean_high_absorption_no_notes(self, bu):
        notes = bu.validate_design_sequence("WWWWYYYY", 0, {"omit_AAs": ""})
        assert notes == ""

    def test_clash_note(self, bu):
        notes = bu.validate_design_sequence("WWWWYYYY", 3, {"omit_AAs": ""})
        assert "clashes" in notes

    def test_omitted_aa_flagged(self, bu):
        notes = bu.validate_design_sequence("WWCWYY", 0, {"omit_AAs": "C"})
        assert "Contains: C" in notes

    def test_low_absorption_suggests_tryptophan(self, bu):
        notes = bu.validate_design_sequence("AAAAGGGG", 0, {"omit_AAs": ""})
        assert "tryptophane" in notes.lower()


# ---------------------------------------------------------------------------
# get_interface_residue_id -- dict of interface residues -> "B12,B15" string
# ---------------------------------------------------------------------------
class TestGetInterfaceResidueId:
    def test_formats_chain_prefixed_ids(self, bu):
        out = bu.get_interface_residue_id({12: "A", 15: "W"}, binder_chain="B")
        assert out == "B12,B15"

    def test_respects_binder_chain(self, bu):
        out = bu.get_interface_residue_id({7: "G"}, binder_chain="C")
        assert out == "C7"

    def test_empty_is_empty_string(self, bu):
        assert bu.get_interface_residue_id({}, binder_chain="B") == ""


# ---------------------------------------------------------------------------
# calculate_clash_score -- CA / heavy-atom clash counting
# ---------------------------------------------------------------------------
class TestCalculateClashScore:
    def test_clean_structure_has_no_ca_clashes(self, bu, clean_pdb):
        assert bu.calculate_clash_score(clean_pdb, only_ca=True) == 0

    def test_detects_nonadjacent_ca_clash(self, bu, clashing_pdb):
        # Residues 1 and 3 (non-adjacent) have CAs 2.0 A apart, under the 2.4 default.
        assert bu.calculate_clash_score(clashing_pdb, only_ca=True) == 1

    def test_returns_int(self, bu, clean_pdb):
        assert isinstance(bu.calculate_clash_score(clean_pdb, only_ca=True), int)


# ---------------------------------------------------------------------------
# hotspot_residues -- interface detection between target (A) and binder (B)
# ---------------------------------------------------------------------------
class TestHotspotResidues:
    def test_detects_only_close_binder_residue(self, bu, two_chain_complex):
        result = bu.hotspot_residues(two_chain_complex, binder_chain="B")
        assert result == {1: "G"}

    def test_wider_cutoff_includes_far_residue(self, bu, two_chain_complex):
        result = bu.hotspot_residues(
            two_chain_complex, binder_chain="B", atom_distance_cutoff=25.0
        )
        assert set(result.keys()) == {1, 2}
        assert result[2] == "L"


# ---------------------------------------------------------------------------
# target_pdb_rmsd -- CA RMSD after superposition
# ---------------------------------------------------------------------------
class TestTargetPdbRmsd:
    def test_self_alignment_is_zero(self, bu, clean_pdb):
        assert bu.target_pdb_rmsd(clean_pdb, clean_pdb, "A") == 0.0
