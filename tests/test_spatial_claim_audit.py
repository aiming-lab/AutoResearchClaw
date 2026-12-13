"""Tests for the claim-level spatial audit.

The audit is not a parser. It checks whether a reader can tell which of three numbers a paper is
reporting: on a public British Columbia survey the same data gives AUC 0.931 under a random split,
0.881 under grouped folds on 1-degree blocks, and 0.856 when every training sample within 25 km of a
known deposit is withheld. A paper that reports the first without the second is not wrong about the
arithmetic, it is wrong about the claim.
"""

from __future__ import annotations

import pytest

from researchclaw.pipeline.spatial_claim_audit import (
    SpatialAuditResult,
    audit_spatial_claims,
    audit_spatial_claims_file,
)

FULL = """
We report three holdouts. A random 5-fold split gives an AUC of 0.931, grouped folds on
1 deg blocks give an AUC of 0.881, and withholding every training sample within 25 km of a
known deposit gives an AUC of 0.856. The model's residual has an effective range of 118.5 km,
which is why the block size changes the answer. Buffer precision is 31.2% [26.2, 43.2].
"""


class TestCleanCase:
    def test_full_report_passes(self):
        result = audit_spatial_claims(FULL)
        assert result.severity == "PASS"
        assert result.issues == []
        assert not result.rejected

    def test_text_with_no_numbers_passes(self):
        assert audit_spatial_claims("A qualitative discussion of survey design.").severity == "PASS"


class TestUnstatedSplit:
    def test_auc_without_any_split_is_rejected(self):
        result = audit_spatial_claims("We obtain an AUC of 0.931 and conclude the model is effective.")
        assert "auc_without_stated_split" in result.rule_names()
        assert result.rejected

    def test_alternate_phrasing_is_caught(self):
        # the value written before the metric name
        result = audit_spatial_claims("Our model reaches 0.931 AUC on held-out data.")
        assert "auc_without_stated_split" in result.rule_names()


class TestPairing:
    def test_random_without_blocked_is_rejected(self):
        text = "Under a random 5-fold split we obtain an AUC of 0.931."
        result = audit_spatial_claims(text)
        assert "unpaired_random_score" in result.rule_names()
        assert result.rejected

    def test_random_with_blocked_is_baseline(self):
        text = (
            "A random 5-fold split gives an AUC of 0.931 and grouped folds on 1 deg blocks "
            "give an AUC of 0.881. The residual range is 118.5 km."
        )
        result = audit_spatial_claims(text)
        assert "unpaired_random_score" not in result.rule_names()

    @pytest.mark.parametrize("phrasing", [
        "random split", "randomly split", "k-fold", "5-fold", "ten-fold", "shuffled folds",
    ])
    def test_random_phrasings_are_detected(self, phrasing):
        text = f"Using a {phrasing} we obtain an AUC of 0.931."
        assert "unpaired_random_score" in audit_spatial_claims(text).rule_names()


class TestBlockSize:
    def test_blocked_without_size_is_rejected(self):
        text = "We use spatial block cross-validation and obtain an AUC of 0.881."
        result = audit_spatial_claims(text)
        assert "block_size_unstated" in result.rule_names()
        assert result.rejected

    @pytest.mark.parametrize("size", ["1 deg", "1 degree", "100 km", "25 km"])
    def test_size_in_either_unit_satisfies_the_rule(self, size):
        text = (
            f"We use spatial block cross-validation with a {size} block and obtain an AUC of 0.881. "
            "The residual range is 118.5 km."
        )
        assert "block_size_unstated" not in audit_spatial_claims(text).rule_names()


class TestGapExplanation:
    def test_gap_without_range_or_buffer_warns(self):
        text = (
            "A random 5-fold split gives 0.931 and grouped folds on 1 deg blocks give 0.881."
        )
        result = audit_spatial_claims(text)
        assert "residual_range_missing" in result.rule_names()
        # a warning, not a rejection: the gap is reported, its cause is not
        assert not result.rejected

    def test_buffer_experiment_satisfies_the_rule(self):
        text = (
            "A random 5-fold split gives 0.931 and grouped folds on 1 deg blocks give 0.881. "
            "Withholding every training sample within 25 km of a known deposit gives 0.856."
        )
        assert "residual_range_missing" not in audit_spatial_claims(text).rule_names()


class TestLocatability:
    def test_without_grid_caveat_warns(self):
        text = FULL.replace("Buffer precision is", "Locatability is 3.2 times chance. Buffer precision is")
        assert "locatability_without_grid_caveat" in audit_spatial_claims(text).rule_names()

    def test_with_grid_caveat_passes(self):
        text = FULL.replace(
            "Buffer precision is",
            "Locatability is 3.2 times chance, but it depends on the grid used to define a position. "
            "Buffer precision is",
        )
        assert "locatability_without_grid_caveat" not in audit_spatial_claims(text).rule_names()


class TestIntervals:
    def test_proportion_without_interval_warns(self):
        text = FULL.replace("31.2% [26.2, 43.2]", "31.2%")
        assert "proportion_without_interval" in audit_spatial_claims(text).rule_names()

    def test_proportion_with_interval_passes(self):
        assert "proportion_without_interval" not in audit_spatial_claims(FULL).rule_names()

    def test_plus_minus_form_counts_as_an_interval(self):
        text = FULL.replace("31.2% [26.2, 43.2]", "31.2% ± 8.5")
        assert "proportion_without_interval" not in audit_spatial_claims(text).rule_names()


class TestResultShape:
    def test_summary_names_every_issue(self):
        result = audit_spatial_claims("We obtain an AUC of 0.931.")
        assert result.summary()
        for issue in result.issues:
            assert issue.rule in result.summary()

    def test_severity_prefers_reject(self):
        result = audit_spatial_claims("A random 5-fold split gives an AUC of 0.931.")
        assert result.rejected and result.severity == "REJECT"

    def test_issues_carry_a_line_number(self):
        result = audit_spatial_claims("Line one.\nWe obtain an AUC of 0.931.\n")
        assert result.issues[0].line_number == 2

    def test_checks_run_is_counted(self):
        assert audit_spatial_claims(FULL).checks_run >= 3

    def test_file_wrapper(self, tmp_path):
        path = tmp_path / "paper.tex"
        path.write_text(FULL, encoding="utf-8")
        assert audit_spatial_claims_file(str(path)).severity == "PASS"