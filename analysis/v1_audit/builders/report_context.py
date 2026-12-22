"""
Dataset-generic building blocks of the report-data scripts, bound to one dataset's arm configuration so that
lund2013_report_data.py and hfc_report_data.py run the identical code paths (only the notebook each section mirrors,
and the published values it is checked against, differ).
"""
from dataclasses import dataclass
import os
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import analysis.utils as u
from analysis.v1_audit.builders import report_common as rc
from analysis.v1_audit.builders.posthoc_corrected import (
    block_aware_friedman_posthoc,
    independent_groups_friedman_posthoc,
)
from analysis.v1_audit.builders.committed_reference import matches_exact

ALIGNMENT_METRICS = ["num_gt", "num_pred", "num_matches", "hit_rate", "ppv", "f1", "RTO", "RTD"]


@dataclass
class DatasetContext:
    dataset: str
    v1_dir: str
    frozen_main_dir: str
    frozen_pub_dir: str
    gt_cols: Sequence[str]
    keys: Dict[str, List[str]]          # arm -> its 7 detector column names
    multi_comp: str
    printed_rto_is_absolute: bool = False   # HFC's Table 28 lists |RTO| (signs dropped), unlike Table 4

    # ------------------------------------------------------------------ loading
    def has_frozen_pub_dirs(self) -> bool:
        return os.path.isdir(self.frozen_main_dir) and os.path.isdir(self.frozen_pub_dir)

    def load(self, loader: Callable, **kwargs) -> pd.DataFrame:
        """ Loads the v1 run and, when the frozen PUB-arm caches are available on disk, merges them via `rc.merge_pub_arm`. """
        if self.has_frozen_pub_dirs():
            return rc.merge_pub_arm(*(loader(self.dataset, directory, **kwargs)
                                      for directory in (self.v1_dir, self.frozen_main_dir, self.frozen_pub_dir)))
        return loader(self.dataset, self.v1_dir, **kwargs)

    def arm_frames(self, frame: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """ One restricted frame per arm whose 7 detectors are all present in `frame`. """
        present = set(frame.columns.get_level_values(u.PRED_STR))
        return {arm: rc.restrict(frame, keys, self.gt_cols) for arm, keys in self.keys.items() if set(keys) <= present}

    def arm_name(self, detector: str, arm: str) -> str:
        """ The detector's actual column name in `arm` (the other human keeps its own initials). """
        if detector in self.gt_cols:
            return detector
        return next(k for k in self.keys[arm] if rc.canon(k) == detector)

    # ------------------------------------------------------------------ omnibus rows
    def friedman_rows(
            self, frames: Dict[str, pd.DataFrame], runner: Callable, single_level: Callable, measures: Dict[str, str],
            item: str, published: Dict, published_key: Callable, committed_key: Callable,
            extra: Callable = lambda key, gt: {},
    ) -> List[dict]:
        """ `runner(sub)` is the article's own Friedman call for one arm's frame; `single_level(sub)` is that frame
        with a single-level metric index (what `_statistical_analysis` sees), from which Kendall's W / mean ranks
        are computed on the very same trials x detectors matrix. """
        with independent_groups_friedman_posthoc():
            results = {arm: runner(sub) for arm, sub in frames.items()}
        with block_aware_friedman_posthoc():
            block_results = {arm: runner(sub) for arm, sub in frames.items()}
        for arm in frames:
            pd.testing.assert_frame_equal(block_results[arm][0], results[arm][0])      # same Friedman statistics
            pd.testing.assert_frame_equal(block_results[arm][1], results[arm][1])      # same Friedman p-values
        rows = []
        for key, label in measures.items():
            for gt in self.gt_cols:
                arms = {}
                for arm, sub in frames.items():
                    q, p = results[arm][0], results[arm][1]
                    if key not in q.index:
                        continue
                    matrix = rc.metric_matrix(single_level(sub), gt, key, self.gt_cols)
                    arms[arm] = rc.friedman_arm_result(matrix, q.loc[key, gt], p.loc[key, gt],
                                                       results[arm][2].loc[key, gt], block_results[arm][2].loc[key, gt])
                rows.append(rc.make_row(
                    self.dataset, item, "Friedman", key, label, gt, arms, published=published.get(published_key(key, gt)),
                    committed_key=committed_key(key), **extra(key, gt),
                ))
        return rows

    # ------------------------------------------------------------------ alignment cells
    def alignment_cell_row(self, item: str, event: str, channel: str, gt: str, detector: str,
                           alignment: pd.DataFrame, published) -> dict:
        arms = {}
        present_preds = set(alignment.columns.get_level_values(u.PRED_STR))
        for arm in self.keys:
            if not set(self.keys[arm]) <= present_preds and detector not in self.gt_cols:
                continue
            cell = rc.alignment_cell(alignment, channel, gt, self.arm_name(detector, arm))
            if np.isfinite(cell["hit_rate"]):
                arms[arm] = cell
        return descriptive_alignment_row(self.dataset, item, event, channel, gt, detector, arms, published)

    # ------------------------------------------------------------------ reproduction checks
    def _alignment_deviations(self, cell: dict, arm: str, committed: dict) -> List[str]:
        values = cell["arms"][arm]
        bad = []
        for metric in ALIGNMENT_METRICS:
            # the notebooks' outputs name detectors canonically ("idt"), whichever arm's column produced the values
            ref = committed["alignment"].get((cell["gt"], cell["channel"], cell["event"], cell["detector"], metric))
            if ref is not None and not matches_exact(values[metric], ref):
                bad.append(metric)
        return bad

    def reproduction_checks(self, omnibus_rows: List[dict], cells: List[dict], committed: dict) -> List[dict]:
        """ Every number the PUB arm is expected to reproduce, against (a) the value printed in the article (to its
        printed precision) and (b) the authors' committed notebook output (to its recorded precision). `printed_ok` /
        `exact_ok` are None when that reference doesn't exist for the entry. """
        checks = []
        for row in omnibus_rows:
            pub = row["arms"].get("pub")
            if pub is None:
                continue
            record = {"dataset": self.dataset, "item": row["item"], "measure": row["measure"], "gt": row["gt"],
                      "kind": "omnibus", "printed": row["published"], "exact": None, "computed": pub["stat"],
                      "printed_ok": None, "exact_ok": None, "note": ""}
            if row["test"] == "Wilcoxon signed-rank":
                full = row["published_full"]
                ref = committed["wilcoxon"].get((row["event"], row["gt"]))
                record["printed"] = full
                record["printed_ok"] = bool(
                    pub["n"] == full[0] and np.isclose(pub["stat"], full[3])
                    and round(pub["median_onset"], 1) == full[1] and round(pub["median_offset"], 1) == full[2])
                record["note"] = (f"N={pub['n']}, W={pub['stat']:g}, medians {pub['median_onset']:.3f}/"
                                  f"{pub['median_offset']:.3f} (printed N={full[0]}, W={full[3]:g}, medians "
                                  f"{full[1]}/{full[2]})")
                if ref:
                    record["exact"] = ref
                    record["exact_ok"] = bool(
                        pub["n"] == ref["N"] and np.isclose(pub["stat"], ref["W"])
                        and abs(pub["median_onset"] - ref["median_onset"]) < 5.1e-4
                        and abs(pub["median_offset"] - ref["median_offset"]) < 5.1e-4)
            else:
                if row["published"] is not None:
                    record["printed_ok"] = rc.reproduces_published(pub["stat"], row["published"], 1)
                ref = committed["stats"].get((*row["committed_key"], row["gt"])) if row.get("committed_key") else None
                if ref is not None:
                    record["exact"] = ref[0]
                    record["exact_ok"] = matches_exact(pub["stat"], ref[0])
                    record["note"] = f"committed {ref[0]:.6f} vs computed {pub['stat']:.6f} ({pub['stat'] - ref[0]:+.2e})"
            checks.append(record)
        for cell in cells:
            pub = cell["arms"].get("pub")
            if pub is None:
                continue
            has_ref = any(
                (cell["gt"], cell["channel"], cell["event"], cell["detector"], m) in committed["alignment"]
                for m in ALIGNMENT_METRICS)
            record = {"dataset": self.dataset, "item": cell["item"],
                      "measure": f"{cell['detector']} {cell['event']} {cell['channel']}", "gt": cell["gt"],
                      "kind": "alignment", "printed": cell["published"], "exact": None,
                      "computed": (round(100 * pub["hit_rate"], 1), round(pub["RTO"], 1), round(pub["RTD"], 1)),
                      "printed_ok": None, "exact_ok": None, "note": ""}
            if cell["published"] is not None:
                hit, rto, rtd = cell["published"]
                computed_rto = abs(round(pub["RTO"], 1)) if self.printed_rto_is_absolute else round(pub["RTO"], 1)
                record["printed_ok"] = bool(round(100 * pub["hit_rate"], 1) == hit and computed_rto == rto
                                            and round(pub["RTD"], 1) == rtd)
            if has_ref:
                bad = self._alignment_deviations(cell, "pub", committed)
                record["exact_ok"] = not bad
                record["note"] = ("differs from committed in: " + ", ".join(bad)) if bad else ""
            checks.append(record)
        return checks


def descriptive_alignment_row(dataset: str, item: str, event: str, channel: str, gt: str, det: str,
                              arms: Dict[str, dict], published) -> dict:
    """ Old->new change of one Table 4 / Table 28 cell: Cohen's h for the hit rate, Cohen's d for RTO (pooled SD of the
    matched time differences), sign change of RTO at the article's printed precision, relative change of RTD. """
    row = {"dataset": dataset, "item": item, "event": event, "channel": channel, "gt": gt, "detector": det,
           "published": published, "arms": arms}
    a, b = arms.get("pub"), arms.get("new")
    if a and b:
        h = rc.cohens_h(a["hit_rate"], b["hit_rate"])
        d = rc.cohens_d(a["RTO"], a["RTD"], a["num_matches"], b["RTO"], b["RTD"], b["num_matches"])
        rto_a, rto_b = round(a["RTO"], 1), round(b["RTO"], 1)
        sign_change = bool(rto_a != 0 and rto_b != 0 and np.sign(rto_a) != np.sign(rto_b))
        row["change"] = {
            "hit_rate_h": h, "hit_rate_category": rc.effect_category(h, "h"),
            "RTO_d": d, "RTO_category": rc.effect_category(d, "d"), "RTO_sign_change": sign_change,
            "RTD_relative": (b["RTD"] - a["RTD"]) / a["RTD"] if a["RTD"] else float("nan"),
        }
        row["meaningful"] = bool(
            row["change"]["hit_rate_category"] not in (None, "negligible")
            or row["change"]["RTO_category"] not in (None, "negligible")
        )
    return row


def attach_frozen_pub_arm(omnibus: List[dict], alignment_cells: List[dict], frozen_bundle: Optional[dict]) -> None:
    """ Populates `arms['pub']` from `frozen_bundle` when the raw PUB pipeline caches are absent on disk. """
    if frozen_bundle is None:
        return
    frozen_omni = {
        (r["item"], r["test"], r["measure_key"], r.get("event"), r.get("channel"), r["gt"]): r["arms"]["pub"]
        for r in frozen_bundle.get("omnibus", [])
        if "pub" in r.get("arms", {})
    }
    for row in omnibus:
        if "pub" not in row["arms"]:
            key = (row["item"], row["test"], row["measure_key"], row.get("event"), row.get("channel"), row["gt"])
            if key in frozen_omni:
                row["arms"] = {"pub": frozen_omni[key], **row["arms"]}
                row["flags"] = rc.compare_arms(row["arms"])

    frozen_align = {
        (c["item"], c["event"], c["channel"], c["gt"], c["detector"]): c["arms"]["pub"]
        for c in frozen_bundle.get("alignment_cells", [])
        if "pub" in c.get("arms", {})
    }
    for idx, cell in enumerate(alignment_cells):
        if "pub" not in cell["arms"]:
            key = (cell["item"], cell["event"], cell["channel"], cell["gt"], cell["detector"])
            if key in frozen_align:
                arms = {"pub": frozen_align[key], **cell["arms"]}
                alignment_cells[idx] = descriptive_alignment_row(
                    cell["dataset"], cell["item"], cell["event"], cell["channel"], cell["gt"], cell["detector"],
                    arms, cell["published"],
                )


def print_omnibus_rows(rows: List[dict]):
    for row in rows:
        parts = []
        for arm in rc.ARMS:
            res = row["arms"].get(arm)
            if res:
                parts.append(f"{arm}: {res['stat']:.2f} (p={res['p']:.2g}, {res['effect_kind']}={res['effect']:.3f} "
                             f"{res['category']})")
        print(f"  {row['measure']:<40} GT={row['gt']} | printed={row['published']} | " + " | ".join(parts)
              + (f" | FLAGS {row['flags']}" if row["flags"]["meaningful"] else ""))


def print_check_summary(checks: List[dict]):
    for label, field in (("printed article value", "printed_ok"), ("authors' committed notebook output", "exact_ok")):
        checked = [c for c in checks if c[field] is not None]
        failed = [c for c in checked if not c[field]]
        print(f"\nPUB-arm reproduction vs {label}: {len(checked) - len(failed)}/{len(checked)} reproduce")
        for c in failed:
            print(f"  NOT reproduced: {c['item']} | {c['measure']} | GT={c['gt']} | printed={c['printed']} | "
                  f"computed={c['computed']} {c['note']}")
