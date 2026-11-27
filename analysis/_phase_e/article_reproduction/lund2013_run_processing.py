"""
Populates the on-disk pipeline cache (labels/events/matches/metrics) of the v1.0 arm on real Lund2013: the seven detectors
of lund2013_helpers.DETECTORS (plain `peyes.create_detector`) into `PROCESSED_DATA_DIR`, in one pipeline pass. The
published arm is not run: it is read from the frozen caches. Mirrors `analysis/_article_results/lund2013/run_processing.py`,
including that it does NOT filter to the image-stimulus subset here - all 63 real trials are processed and stimulus-type
filtering is left to each downstream report script.

Refuses to start if `PROCESSED_DATA_DIR` already holds pipeline pickles (`full_pipeline` would reuse them).
Requires the floor-pinned venv (NHDetector crashes on 5/63 real trials, 3 of them in the image-stimulus subset, under this
shared venv's current/latest scipy) and PYTHONPATH pointed at this worktree - see this repo's CLAUDE.md on the
editable-install trap.
"""
import time

from analysis._phase_e.article_reproduction.lund2013_helpers import DATASET_NAME, PROCESSED_DATA_DIR, DETECTORS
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
    num_iterations=1,
    pos_labels=1,
    verbose=True,
)
print(f"\tCompleted FIXATION pipeline in {time.time() - end:.2f}s")
end = time.time()

print("(3) SACCADE pipeline")
sac_results = full_pipeline(
    output_dir=PROCESSED_DATA_DIR,
    dataset_name=DATASET_NAME,
    detectors=DETECTORS.values(),
    num_iterations=1,
    pos_labels=2,
    verbose=True,
)
print(f"\tCompleted SACCADE pipeline in {time.time() - end:.2f}s")

print(f"Total: {time.time() - start:.2f}s")
