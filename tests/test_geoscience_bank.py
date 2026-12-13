"""Tests for the geoscience prompt bank.

The bank exists for one reason: the ML bank's ``experiment_design`` asks for a train/test split and
a hyperparameter sweep, which on spatially autocorrelated data produces a number that is wrong by
construction. These tests assert that the override is real, that inheritance is complete, and that
the profile reaches the bank through the config path rather than falling back to ML.
"""

from __future__ import annotations

import pytest

from researchclaw.prompts import geoscience, ml
from researchclaw.prompts.manager import SUPPORTED_DOMAINS, _load_bank


class TestBankRegistration:
    def test_geoscience_is_supported(self):
        assert "geoscience" in SUPPORTED_DOMAINS

    def test_load_bank_returns_the_geoscience_module(self):
        stages, hyp, ana = _load_bank("geoscience")
        assert stages is geoscience.STAGES
        assert hyp == geoscience.DEBATE_ROLES_HYPOTHESIS
        assert ana == geoscience.DEBATE_ROLES_ANALYSIS

    def test_unknown_domain_still_falls_back_to_ml(self):
        stages, _, _ = _load_bank("a_domain_that_does_not_exist")
        assert stages is ml.STAGES


class TestInheritance:
    def test_every_ml_stage_is_present(self):
        # A geoscience run must be able to execute every stage, not only the overridden ones.
        assert set(ml.STAGES) <= set(geoscience.STAGES)

    def test_debate_roles_are_inherited(self):
        assert geoscience.DEBATE_ROLES_HYPOTHESIS == ml.DEBATE_ROLES_HYPOTHESIS
        assert geoscience.DEBATE_ROLES_ANALYSIS == ml.DEBATE_ROLES_ANALYSIS

    def test_inherited_stages_are_untouched(self):
        for name, prompt in ml.STAGES.items():
            if name in ("experiment_design", "code_generation", "result_analysis", "peer_review"):
                continue
            assert geoscience.STAGES[name] == prompt, f"{name} should be inherited unchanged"


class TestOverrides:
    OVERRIDDEN = ("experiment_design", "code_generation", "result_analysis", "peer_review")

    @pytest.mark.parametrize("stage", OVERRIDDEN)
    def test_stage_differs_from_ml(self, stage):
        assert geoscience.STAGES[stage] != ml.STAGES[stage]

    @pytest.mark.parametrize("stage", OVERRIDDEN)
    def test_stage_keeps_the_required_shape(self, stage):
        entry = geoscience.STAGES[stage]
        for key in ("system", "user", "max_tokens"):
            assert key in entry, f"{stage} lost its {key}"

    def test_experiment_design_demands_all_three_holdouts(self):
        text = geoscience.STAGES["experiment_design"]["user"].lower()
        assert "random" in text
        assert "block" in text
        assert "buffer" in text or "within" in text
        # the instruction must forbid the single-holdout protocol explicitly
        assert "only the first" in text

    def test_code_generation_carries_the_anti_patterns(self):
        text = geoscience.STAGES["code_generation"]["user"].lower()
        # the variogram trap
        assert "variogram" in text and "aggregate" in text
        # the crust-normalisation trap
        assert "average crust" in text
        # the degenerate charge balance
        assert "charge" in text and "degenerate" in text

    def test_result_analysis_forbids_a_bare_gap(self):
        text = geoscience.STAGES["result_analysis"]["user"].lower()
        assert "not a finding on its own" in text
        assert "kilometres" in text or "kilometers" in text

    def test_peer_review_checks_traceability(self):
        text = geoscience.STAGES["peer_review"]["user"].lower()
        assert "traced" in text or "trace" in text
        assert "colormap" in text

    @pytest.mark.parametrize("stage", OVERRIDDEN)
    def test_placeholders_are_preserved(self, stage):
        # The pipeline formats these; a dropped placeholder becomes a KeyError at run time.
        text = geoscience.STAGES[stage]["user"]
        assert "{preamble}" in text
        assert "{domain_design_context}" in text or "{data_context}" in text or "{paper_context}" in text or "{code_context}" in text