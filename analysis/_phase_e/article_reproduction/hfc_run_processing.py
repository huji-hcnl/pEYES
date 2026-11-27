"""
Populates the on-disk pipeline cache of the v1.0 arm on real HFC-image: the seven detectors of hfc_helpers.DETECTORS
(plain `peyes.create_detector`) into `PROCESSED_DATA_DIR`, in one pipeline pass. The published arm is not run: it is read
from the frozen caches. Mirrors `analysis/_article_results/hfc/run_processing.py`, including that it runs only GLOBAL +
FIXATION (no SACCADE step - HFC has no saccade ground truth) and passes HFC's own smaller `MATCHING_SCHEMES` explicitly.

Refuses to start if `PROCESSED_DATA_DIR` already holds pipeline pickles (`full_pipeline` would reuse them).
Requires the floor-pinned venv (NHDetector crashes on 1/10 real HFC-image trials under this shared venv's current/latest
scipy) and PYTHONPATH pointed at this worktree - see this repo's CLAUDE.md on the editable-install trap. The raw HFC
dataset is at `<PEYES_ANALYSIS_BASE_DIR>/datasets/HFC.pkl`.
"""
import time

from analysis._phase_e.article_reproduction.hfc_helpers import (
    DATASET_NAME, PROCESSED_DATA_DIR, DETECTORS, MATCHING_SCHEMES,
)
from analysis._phase_e.article_reproduction.report_common import refuse_populated_dir
from analysis.process.full_pipeline import full_pipeline

###################

refuse_populated_dir(PROCESSED_DATA_DIR)
start = time.time()
print(f"Processing '{DATASET_NAME}' with {len(DETECTORS)} detectors: {list(DETECTORS.keys())}")

print("(1) GLOBAL pipeline")
results = full_pipeline(
    output_dir=PROCESSED_DATA_DIR,
    dataset_name=DATASET_NAME,
    detectors=DETECTORS.values(),
    matching_schemes=MATCHING_SCHEMES,
    num_iterations=1,
    verbose=True,
)
end = time.time()
print(f"\tCompleted GLOBAL pipeline in {end - start:.2f}s")

print("(2) FIXATION pipeline")
fix_results = full_pipeline(
    output_dir=PROCESSED_DATA_DIR,
    dataset_name=DATASET_NAME,
    detectors=DETECTORS.values(),
    matching_schemes=MATCHING_SCHEMES,
    pos_labels=1,
    num_iterations=1,
    verbose=True,
)
print(f"\tCompleted FIXATION pipeline in {time.time() - end:.2f}s")

print(f"Total: {time.time() - start:.2f}s")
