"""
Populates the on-disk pipeline cache for the merged article-reproduction comparison on real HFC-image - both the
OLD (byte-identical to `analysis/_article_results/hfc/`) and NEW (all six still-deferred Phase E fixes merged)
detector sets, in one pipeline pass. Mirrors `analysis/_article_results/hfc/run_processing.py` exactly, including
that it runs only GLOBAL + FIXATION (no SACCADE step - HFC has no saccade ground truth) and passes HFC's own
smaller `MATCHING_SCHEMES` explicitly.

Requires the floor-pinned venv (NHDetector crashes on 1/10 real HFC-image trials under this shared venv's
current/latest scipy - confirmed directly) and PYTHONPATH pointed at this worktree - see this repo's CLAUDE.md
on the editable-install trap. The raw HFC dataset is already downloaded to
`<PEYES_ANALYSIS_BASE_DIR>/datasets/HFC.pkl` (confirmed working under the shared venv - the download itself
needs no floor-pinned dependency, only NHDetector's own scipy call does).
"""
import time

from analysis._phase_e.article_reproduction.hfc_helpers import (
    DATASET_NAME, PROCESSED_DATA_DIR, DETECTORS, MATCHING_SCHEMES,
)
from analysis.process.full_pipeline import full_pipeline

###################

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
