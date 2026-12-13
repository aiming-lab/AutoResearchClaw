"""Claim-level audit for papers that report a spatial prediction score.

``paper_verifier.verify_paper`` answers "is this number grounded in the experiment data". That is a
different question from "is this number reported in a way a reader can act on". A score can trace
perfectly to a result file and still mislead, because the same data supports three different numbers
depending on how the split was drawn: on a public British Columbia geochemical survey, a random
5-fold split gives 0.931, grouped folds on 1-degree blocks give 0.881, and withholding every training
sample within 25 km of a known deposit gives 0.856.

This module checks the reporting, not the arithmetic. It reads LaTeX and flags the specific ways a
spatial result is presented so that the reader cannot tell which of the three they are looking at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ClaimIssue:
    """One way the reporting falls short."""

    rule: str          # stable identifier, for tests and for allow-listing
    severity: str      # "REJECT" | "WARN"
    line_number: int
    context: str       # the text that triggered it, truncated
    detail: str        # what to add or remove


@dataclass
class SpatialAuditResult:
    """Outcome of a claim-level audit."""

    issues: list[ClaimIssue] = field(default_factory=list)
    checks_run: int = 0

    @property
    def rejected(self) -> bool:
        return any(i.severity == "REJECT" for i in self.issues)

    @property
    def severity(self) -> str:
        if self.rejected:
            return "REJECT"
        return "WARN" if self.issues else "PASS"

    def rule_names(self) -> set[str]:
        return {i.rule for i in self.issues}

    def summary(self) -> str:
        if not self.issues:
            return f"{self.checks_run} claim checks run, none triggered."
        lines = [f"{self.checks_run} claim checks run, {len(self.issues)} triggered:"]
        for issue in self.issues:
            lines.append(f"  [{issue.severity}] {issue.rule} (line {issue.line_number}): {issue.detail}")
        return "\n".join(lines)


# A reported score. Only AUC-family metrics, because that is what the rule is about; capture rates and
# precision are consequences of a threshold and do not carry the same ambiguity.
_AUC_RE = re.compile(r"\b(?:AUC|auROC|AUROC|auroc)\b[^.\n]{0,40}?(0?\.\d{2,4})", re.IGNORECASE)
_AUC_RE_ALT = re.compile(r"(0?\.\d{2,4})[^.\n]{0,20}?\b(?:AUC|auROC|AUROC)\b", re.IGNORECASE)

_NUMWORD = r"(?:k|\d+|two|three|four|five|six|seven|eight|nine|ten|twelve)"
_FOLD = _NUMWORD + r"\s*[- ]?fold"
_RANDOM_WORDS = re.compile(
    r"(?:\brandom(?:ly)?\s+(?:\w+\s+){0,3}?(?:split|cross[- ]?validation|partition|folds?|"
    + _FOLD + r")"
    r"|\b" + _FOLD + r"\b"
    r"|\bleave[- ]one[- ]out\b"
    r"|\bshuffl\w*\s+(?:split|folds?))",
    re.IGNORECASE,
)
_BLOCKED_WORDS = re.compile(
    r"(?:\bblock(?:ed)?\s*(?:cv|cross[- ]?validation|folds?|partition|split)?\b"
    r"|\bspatial(?:ly)?\s+(?:block(?:ed)?|grouped|aware)\b"
    r"|\bgrouped\s+(?:cv|cross[- ]?validation|folds?)\b"
    r"|\bcontiguous\s+(?:blocks?|folds?)\b)",
    re.IGNORECASE,
)
_BUFFER_WORDS = re.compile(
    r"\b(buffer(?:ed)?|withhold\w*|held[- ]out\s+deposits?|target[- ]withhold\w*|"
    r"distance[- ]threshold\w*|excluded?\s+within)\b",
    re.IGNORECASE,
)
_BLOCK_SIZE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:deg(?:ree)?s?\b|°)|"
    r"\b\d+(?:\.\d+)?\s*km\b",
    re.IGNORECASE,
)
_RANGE_WORDS = re.compile(
    r"\b(?:range|correlation\s+length|variogram|effective\s+range)\b[^.\n]{0,40}?\bkm\b",
    re.IGNORECASE,
)
_LOCATABILITY_RE = re.compile(r"\blocatabilit\w*\b", re.IGNORECASE)
_GRID_CAVEAT_RE = re.compile(
    r"(?:\b(?:grid|bin(?:ning|size)?|resolution)\b[^.\n]{0,80}?"
    r"\b(?:depend\w*|sensitive|varies|not\s+comparable)\b"
    r"|\b(?:depend\w*|sensitive|varies)\b[^.\n]{0,80}?"
    r"\b(?:grid|bin(?:ning|size)?|resolution)\b)",
    re.IGNORECASE,
)
_INTERVAL_RE = re.compile(r"\[\s*\d*\.?\d+\s*,\s*\d*\.?\d+\s*\]|±\s*\d")


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _context(text: str, offset: int, width: int = 90) -> str:
    start = max(0, offset - width // 2)
    snippet = text[start:start + width].replace("\n", " ")
    return re.sub(r"\s+", " ", snippet).strip()


def audit_spatial_claims(tex_text: str) -> SpatialAuditResult:
    """Check how a spatial prediction result is reported.

    Five rules, each drawn from a failure this line of work hit and measured:

    ``unpaired_random_score``
        A random-split score reported with no blocked score beside it. The reader cannot tell whether
        the headline number is the 0.931 or the 0.881.

    ``block_size_unstated``
        A blocked score with no block size. A blocked number without its block size cannot be
        reproduced or compared.

    ``residual_range_missing``
        Neither a residual range nor a buffer experiment reported. Without one of the two, the paper
        says a gap exists but not what sets its size.

    ``locatability_without_grid_caveat``
        The locatability index reported without noting that it depends on the grid used to define a
        position. On one feature set, changing only the binning moved it from 1.76 to 3.72 times
        chance, so it is not comparable across studies as usually written.

    ``proportion_without_interval``
        A proportion reported without an interval. With 117 deposit samples a rate like 34.2% carries
        a Wilson interval of roughly [26.2, 43.2], and a difference inside that interval is not a
        difference.
    """
    result = SpatialAuditResult()
    text = tex_text

    def add(rule: str, severity: str, pattern_match: re.Match | None, detail: str) -> None:
        offset = pattern_match.start() if pattern_match else 0
        result.issues.append(
            ClaimIssue(
                rule=rule,
                severity=severity,
                line_number=_line_of(text, offset),
                context=_context(text, offset),
                detail=detail,
            )
        )

    # --- rule 1 and 2: the pairing of split schemes -------------------------
    random_hits = list(_RANDOM_WORDS.finditer(text))
    blocked_hits = list(_BLOCKED_WORDS.finditer(text))
    buffer_hits = list(_BUFFER_WORDS.finditer(text))
    result.checks_run += 3

    # --- rule 0: a score with no stated scheme at all ----------------------
    auc_hit = _AUC_RE.search(text) or _AUC_RE_ALT.search(text)
    if auc_hit and not random_hits and not blocked_hits and not buffer_hits:
        add(
            "auc_without_stated_split",
            "REJECT",
            auc_hit,
            "an AUC is reported and no validation scheme is described anywhere in the text; name the "
            "split, because on spatially autocorrelated data the same data gives 0.931 shuffled and "
            "0.881 blocked",
        )

    if random_hits and not blocked_hits:
        add(
            "unpaired_random_score",
            "REJECT",
            random_hits[0],
            "a random split is reported and no blocked split appears anywhere in the text; "
            "report grouped folds on contiguous blocks alongside it",
        )

    if blocked_hits and not _BLOCK_SIZE_RE.search(text):
        add(
            "block_size_unstated",
            "REJECT",
            blocked_hits[0],
            "blocked validation is reported without a block size; state it in degrees and in "
            "kilometres",
        )

    # --- rule 3: what sets the size of the gap ------------------------------
    if (blocked_hits or random_hits) and not _RANGE_WORDS.search(text) and not buffer_hits:
        add(
            "residual_range_missing",
            "WARN",
            blocked_hits[0] if blocked_hits else random_hits[0],
            "neither a residual range in kilometres nor a buffer experiment is reported; without one "
            "the paper establishes that a gap exists but not what sets its size",
        )

    # --- rule 4: the locatability index -------------------------------------
    loc = _LOCATABILITY_RE.search(text)
    if loc:
        result.checks_run += 1
        if not _GRID_CAVEAT_RE.search(text):
            add(
                "locatability_without_grid_caveat",
                "WARN",
                loc,
                "the locatability index is reported without its grid dependence; the same features "
                "gave 1.76x and 3.72x under different binning, so it is not comparable across papers",
            )

    # --- rule 5: proportions need intervals ---------------------------------
    for m in re.finditer(r"(\d{1,3}(?:\.\d)?)\s*%", text):
        result.checks_run += 1
        window = text[max(0, m.start() - 120):m.end() + 120]
        if not _INTERVAL_RE.search(window):
            add(
                "proportion_without_interval",
                "WARN",
                m,
                f"the proportion {m.group(1)}% is reported without an interval; with small positive "
                "counts the interval is wide enough that differences inside it are not differences",
            )
            break  # one instance is enough to make the point

    return result


def audit_spatial_claims_file(path: str) -> SpatialAuditResult:
    """Read a file and audit it. Convenience wrapper for the CLI."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return audit_spatial_claims(handle.read())