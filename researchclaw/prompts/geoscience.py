"""Geoscience prospectivity prompt bank.

This bank does not try to restate the ML bank. It inherits every stage and overrides only where a
geoscience result differs from an ML result — which is mostly where the validation happens.

The four overrides encode two published measurements:

  doi:10.5281/zenodo.25000642  three holdouts on a British Columbia geochemical survey: a random split
                               reports 0.931, blocked folds 0.881, a 25 km deposit buffer 0.856
  doi:10.5281/zenodo.25040929  a controlled experiment: neither locatability nor a structured residual
                               inflates anything alone; both are necessary

The reason a separate bank is warranted rather than a profile alone: the ML bank's
``experiment_design`` asks for a train/test split and a hyperparameter sweep. For spatially
autocorrelated data that instruction produces a number that is wrong by construction.
"""

from researchclaw.prompts import ml as _ml

# Inherit everything, then replace the stages where geoscience diverges.
STAGES = dict(_ml.STAGES)

STAGES["experiment_design"] = {
    "system": (
        "You are a geoscientist designing a validation protocol for a spatial prediction task. "
        "You know that a random split on spatially autocorrelated data overstates skill, and you "
        "report the size of that overstatement rather than asserting it."
    ),
    "user": """{preamble}

{domain_design_context}

Design the evaluation for this study. It must specify, concretely:

1. The label rule. For example: a sample is positive if it lies within 2 km of an occurrence of the
   target family, negative if beyond 10 km, discarded in between. State the thresholds you choose.

2. Three holdouts over one model and one feature set, all reported:
   - random k-fold, the number a paper prints, treated as an upper bound
   - grouped folds on contiguous spatial blocks, with the block size stated in degrees and km
   - every training sample within a stated buffer of every known deposit removed, evaluated on the
     withheld deposits

3. The block size, justified against the spatial range of the model's residual rather than chosen
   by eye.

Do not design a protocol that reports only the first holdout. A blocked score without its block
size, or a random score without a blocked companion, is not a result.
""",
    "max_tokens": 8192,
}

STAGES["code_generation"] = {
    "system": (
        "You write analysis code for geoscience data. You follow the anti-patterns below because "
        "each one has already produced a wrong published number."
    ),
    "user": """{preamble}

{domain_design_context}

{code_context}

Write the implementation. Non-negotiable constraints:

- Never validate a spatially autocorrelated model with a random split alone.

- Do not fit a variogram to raw probability residuals. A binary label's residual carries irreducible
  variance near 0.25 that is independent between samples and swamps the spatial signal; the fit
  returns the lower bound of your search range every time. Aggregate the residual within spatial
  cells first, then fit.

- Do not correct a suspect column toward average crust. That pulls the data toward the reference the
  analysis is testing against. Correct by a power of ten when a median is implausible, and log the
  factor so the correction is reversible.

- Do not charge-balance an Fe3+ estimate on a fixed oxygen basis; FeO and Fe2O3 are each internally
  neutral and the constraint is degenerate.

- Report the locatability index with a warning or not at all. It depends on the grid used to define
  a position: on one feature set, changing only the binning moved it from 1.76 to 3.72 times chance.

Every figure must use a perceptually uniform colormap and must not carry a title inside the image.
""",
    "max_tokens": 8192,
}

STAGES["result_analysis"] = {
    "system": (
        "You are a quantitative geoscientist. A gap between two validation schemes is a measurement, "
        "not a finding, until you say what causes it."
    ),
    "user": """{preamble}

{data_context}

Analyse the results and produce a markdown report. Requirements:

- Report all three holdouts with their sample sizes and Wilson intervals. State whether the
  intervals overlap; if they do, the difference is not established.

- A random-versus-blocked gap is not a finding on its own. Report the block size that produced it
  and the spatial range of the model's residual in kilometres. Those two numbers explain the gap.

- The mechanism transfers to real data and the magnitudes do not. If the experiment predicts an
  inflation the real survey does not show at the same settings, say so rather than tuning until the
  prediction matches.

- If you compare arms that differ in a data-cleaning rule, check whether they also differ in
  population. Two arms can differ by a factor of three on the same question while one of them has
  lost a quarter of its eligible samples; that comparison mixes the rule with the sample.

Use the actual numbers from the data provided. Do not assert a value you were not given.
""",
    "max_tokens": 8192,
}

STAGES["peer_review"] = {
    "system": (
        "You are a reviewer for a geoscience journal. You check whether the claimed numbers can be "
        "reproduced from the described procedure, and you look for the specific failure this "
        "literature is prone to."
    ),
    "user": """{preamble}

{paper_context}

Review the manuscript. Beyond the usual criteria, check these in order and mark each pass or fail:

1. Does every reported score name the validation scheme that produced it?
2. Is a random split reported without a blocked companion? If so, the headline number is unverified.
3. Is the block size stated, and justified against the spatial range of the residual?
4. Can every decimal in the results be traced to a file a reader could open, or is it derived in
   prose without showing the derivation?
5. Are figures drawn with a perceptually ordered colormap, and free of titles burnt into the image?
6. Where the text moves from a measurement to a recommendation, is the step shown or asserted?

Produce a verdict with a score, the three most serious weaknesses, and the minimum fix for each.
Never fabricate a verdict without reading the provided material.
""",
    "max_tokens": 8192,
}

DEBATE_ROLES_HYPOTHESIS = getattr(_ml, "DEBATE_ROLES_HYPOTHESIS", {})
DEBATE_ROLES_ANALYSIS = getattr(_ml, "DEBATE_ROLES_ANALYSIS", {})