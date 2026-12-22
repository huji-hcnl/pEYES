"""
The statements of the article and its supplement that rest on the pairwise post-hoc tables of Friedman tests, encoded
as checkable conditions on pairs of detectors and evaluated on the published-equivalent arm twice: with the article's
post-hoc procedure (which reproduces the printed tables) and with the block-aware one, plus once on the corrected arm
with the block-aware procedure. Only statements that name the pairs involved are encoded; vague ones ("a similar
pattern", "less sensitive") are not. Each statement is paraphrased, with the location it comes from.

Statements are evaluated for both ground-truth annotators. On Lund2013 the article gives them for RA and says the other
annotator follows a similar pattern, so the MN entries are extensions (`stated` False); the supplement states the HFC ones
for both annotators.

Rule kinds (subject, objects are detector keys):
    ahead             every subject is significantly ahead of every object (p < 0.05 and the higher rank)
    same              no subject differs significantly from any object
    not_outperformed  no object is significantly ahead of any subject
    not_consistent    across the claim's tests, no subject-object pair is significantly ahead in every test
                      (the exclusive half of "consistently significant only for ...")
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from analysis.v1_audit.builders import posthoc as ph

IVT, IVVT, IDT, IDVT, ENG, NH, REM = ph.DETECTORS
OTHERS_OF = {d: tuple(o for o in ph.DETECTORS if o != d) for d in ph.DETECTORS}
BOTH = ("RA", "MN")


@dataclass(frozen=True)
class FriedmanTest:
    item: str
    measure_key: str
    event: Optional[str] = None
    channel: Optional[str] = None


@dataclass(frozen=True)
class Rule:
    kind: str
    subject: Tuple[str, ...]
    objects: Tuple[str, ...]
    exclude: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Claim:
    key: str
    where: str
    source: str
    statement: str
    dataset: str
    tests: Tuple[FriedmanTest, ...]
    rules: Tuple[Rule, ...]
    gts: Tuple[str, ...] = BOTH


FIG2 = "Fig. 2 / Appendix D2"
APP_E = "Appendix E2"
FIG4 = "Fig. 4 / Appendix G2"
FIG5 = "Fig. 5 / Appendix H2"
HFC_I = "Appendix I2 (Table 23)"
HFC_K = "Appendix K3 (Table 29)"
HFC_I_TESTS = tuple(FriedmanTest(HFC_I, key) for key in ("cohen's_kappa", "mcc", "complement_nld", "fixation_d_prime"))

CLAIMS: Tuple[Claim, ...] = (
    Claim("C1", "Fig. 2, sample agreement (Cohen's kappa)", "article, p. 7",
          "I-VT, I-VVT and Engbert (the top subset) each significantly outperform I-DT and I-DVT (the bottom subset)",
          "lund2013", (FriedmanTest(FIG2, "cohen's_kappa"),), (Rule("ahead", (IVT, IVVT, ENG), (IDT, IDVT)),)),
    Claim("C2", "Fig. 2, sample agreement (Cohen's kappa)", "article, p. 7",
          "NH and REMoDNaV (the middle subset) differ significantly from none of the other five detectors",
          "lund2013", (FriedmanTest(FIG2, "cohen's_kappa"),), (Rule("same", (NH, REM), (IVT, IVVT, ENG, IDT, IDVT)),)),
    Claim("C3", "Sample-level saccade d' (Appendix E)", "article, p. 8",
          "REMoDNaV and Engbert each significantly outperform I-DT and I-DVT",
          "lund2013", (FriedmanTest(APP_E, "saccade_d_prime"),), (Rule("ahead", (REM, ENG), (IDT, IDVT)),)),
    Claim("C4", "Sample-level fixation d' (Appendix E)", "article, p. 8",
          "I-VT significantly outperforms REMoDNaV, NH and I-DT",
          "lund2013", (FriedmanTest(APP_E, "fixation_d_prime"),), (Rule("ahead", (IVT,), (REM, NH, IDT)),)),
    Claim("C5", "Fig. 4, fixation onset d'", "article, p. 11",
          "every other detector significantly outperforms I-DT and I-DVT",
          "lund2013", (FriedmanTest(FIG4, "d_prime", "fixation", "onset"),), (Rule("ahead", (IVT, IVVT, ENG, NH, REM), (IDT, IDVT)),)),
    Claim("C6", "Fig. 4, fixation onset and offset d'", "article, p. 11",
          "Engbert performs as well as or better than every other detector (none is significantly ahead of it)",
          "lund2013", (FriedmanTest(FIG4, "d_prime", "fixation", "onset"), FriedmanTest(FIG4, "d_prime", "fixation", "offset")),
          (Rule("not_outperformed", (ENG,), OTHERS_OF[ENG]),)),
    Claim("C7", "Fig. 5, saccade onset d'", "article, p. 11",
          "I-VT, I-VVT, Engbert and REMoDNaV each significantly outperform I-DT, I-DVT and NH",
          "lund2013", (FriedmanTest(FIG5, "d_prime", "saccade", "onset"),), (Rule("ahead", (IVT, IVVT, ENG, REM), (IDT, IDVT, NH)),)),
    Claim("C8", "Fig. 5, saccade offset d'", "article, p. 11",
          "REMoDNaV, NH, I-VT and I-VVT each significantly outperform I-DT and I-DVT",
          "lund2013", (FriedmanTest(FIG5, "d_prime", "saccade", "offset"),), (Rule("ahead", (REM, NH, IVT, IVVT), (IDT, IDVT)),)),
    Claim("C9", "Fig. 5, saccade offset d'", "article, p. 11",
          "REMoDNaV, the top performer, significantly outperforms Engbert",
          "lund2013", (FriedmanTest(FIG5, "d_prime", "saccade", "offset"),), (Rule("ahead", (REM,), (ENG,)),)),
    Claim("C10", "Fig. 5, saccade offset d'", "article, p. 11",
          "Engbert does not differ significantly from the remaining detectors (NH, I-VT, I-VVT, I-DT, I-DVT)",
          "lund2013", (FriedmanTest(FIG5, "d_prime", "saccade", "offset"),), (Rule("same", (ENG,), (NH, IVT, IVVT, IDT, IDVT)),)),
    Claim("C11", "HFC sample-level measures (Appendix I)", "supplement, Appendix I",
          "Engbert and NH each significantly outperform REMoDNaV, I-VT and I-VVT on all four measures",
          "hfc", HFC_I_TESTS, (Rule("ahead", (ENG, NH), (REM, IVT, IVVT)),)),
    Claim("C12", "HFC sample-level measures (Appendix I)", "supplement, Appendix I",
          "I-DVT outperforms I-VVT consistently significantly on all four measures, and no other I-DT/I-DVT comparison with "
          "REMoDNaV, I-VT or I-VVT is consistently significant",
          "hfc", HFC_I_TESTS, (Rule("ahead", (IDVT,), (IVVT,)),
                               Rule("not_consistent", (IDT, IDVT), (REM, IVT, IVVT), exclude=((IDVT, IVVT),)))),
    Claim("C13", "HFC fixation onset and offset d' (Appendix K)", "supplement, Appendix K",
          "Engbert and NH each significantly outperform I-VT and I-VVT",
          "hfc", (FriedmanTest(HFC_K, "d_prime", "fixation", "onset"), FriedmanTest(HFC_K, "d_prime", "fixation", "offset")),
          (Rule("ahead", (ENG, NH), (IVT, IVVT)),)),
    Claim("C14", "HFC fixation onset and offset d' (Appendix K)", "supplement, Appendix K",
          "Engbert and NH perform similarly well (do not differ significantly)",
          "hfc", (FriedmanTest(HFC_K, "d_prime", "fixation", "onset"), FriedmanTest(HFC_K, "d_prime", "fixation", "offset")),
          (Rule("same", (ENG,), (NH,)),)),
)


def _row(rows: List[dict], ref: FriedmanTest, gt: str) -> Optional[dict]:
    meta = {"item": ref.item, "measure_key": ref.measure_key, "event": ref.event, "channel": ref.channel}
    return ph._find_row(rows, meta, gt)


def _directed(res: dict, procedure: str, a: str, b: str) -> dict:
    """ `a` against `b` under one procedure: the p-value, and which one has the higher rank in the ranks it compares. """
    ranks = ph._ranks(res, procedure)
    return {"a": a, "b": b, "p": ph._matrix_p(res, procedure, a, b), "a_ahead": ranks[a] > ranks[b], "b_ahead": ranks[b] > ranks[a]}


def _significantly_ahead(check: dict) -> bool:
    return check["p"] < ph.ALPHA and check["a_ahead"]


def _rule_checks(rule: Rule, per_test: List[Tuple[str, dict]], procedure: str) -> List[dict]:
    """ One record per required (pair, test) comparison: whether it holds, with the p-value that decides it. """
    out = []
    if rule.kind == "not_consistent":
        for a in rule.subject:
            for b in rule.objects:
                if (a, b) in rule.exclude:
                    continue
                checks = [(measure, _directed(res, procedure, a, b)) for measure, res in per_test]
                out.append({"kind": rule.kind, "a": a, "b": b, "p": max(c["p"] for _, c in checks),
                            "ok": not all(_significantly_ahead(c) for _, c in checks), "measure": "all measures"})
        return out
    for measure, res in per_test:
        for a in rule.subject:
            for b in rule.objects:
                if a == b:
                    continue
                c = _directed(res, procedure, a, b)
                if rule.kind == "ahead":
                    ok = _significantly_ahead(c)
                elif rule.kind == "same":
                    ok = c["p"] >= ph.ALPHA
                else:       # not_outperformed: b must not be significantly ahead of a
                    ok = not (c["p"] < ph.ALPHA and c["b_ahead"])
                out.append({"kind": rule.kind, "a": a, "b": b, "p": c["p"], "a_ahead": c["a_ahead"], "b_ahead": c["b_ahead"],
                            "ok": ok, "measure": measure})
    return out


def _summary(checks: List[dict]) -> Dict:
    failures = [c for c in checks if not c["ok"]]
    return {"n": len(checks), "ok": len(checks) - len(failures), "failures": failures}


def evaluate_claims(dataset: str, rows: List[dict]) -> List[dict]:
    """ Every claim of `dataset` per ground truth: how many of its required pair comparisons hold as printed (the article's
    procedure, published arm), with the block-aware procedure (published arm), and with the block-aware procedure on the
    corrected arm. """
    out = []
    for claim in CLAIMS:
        if claim.dataset != dataset:
            continue
        for gt in claim.gts:
            rows_of_tests = [(t, _row(rows, t, gt)) for t in claim.tests]
            if any(r is None for _, r in rows_of_tests):
                continue
            entry = {"key": claim.key, "where": claim.where, "source": claim.source, "statement": claim.statement,
                     "dataset": dataset, "gt": gt, "stated": dataset == "hfc" or gt == "RA", "n_tests": len(claim.tests)}
            for name, arm, procedure in (("article", "pub", "article"), ("block", "pub", "block"), ("block_new", "new", "block")):
                per_test = [(r["measure"], r["arms"][arm]) for _, r in rows_of_tests if arm in r["arms"]]
                if len(per_test) != len(rows_of_tests):
                    continue
                entry[name] = _summary([c for rule in claim.rules for c in _rule_checks(rule, per_test, procedure)])
            out.append(entry)
    return out


def claim_outcome(entry: dict) -> str:
    """ "both" | "only_correct" | "only_printed" | "neither": does the statement hold as printed, with the correct test. """
    printed, correct = entry["article"]["ok"] == entry["article"]["n"], entry["block"]["ok"] == entry["block"]["n"]
    if printed and correct:
        return "both"
    if correct:
        return "only_correct"
    if printed:
        return "only_printed"
    return "neither"


def claim_v1_outcome(entry: dict) -> str:
    """ "holds" | "fails": whether the statement holds under the correct block-aware post-hoc test on pEYES v1.0. """
    if "block_new" not in entry:
        return "unknown"
    return "holds" if entry["block_new"]["ok"] == entry["block_new"]["n"] else "fails"
