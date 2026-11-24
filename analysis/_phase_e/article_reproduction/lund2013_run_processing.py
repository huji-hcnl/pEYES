"""
Populates the on-disk pipeline cache (labels/events/matches/metrics) for the merged article-reproduction
comparison on real Lund2013 - both the OLD (byte-identical to `analysis/_article_results/lund2013/`) and NEW
(all six still-deferred Phase E fixes merged) detector sets, in one pipeline pass. Mirrors
`analysis/_article_results/lund2013/run_processing.py` exactly, including that it does NOT filter to the
image-stimulus subset here - the real pipeline processes all 63 real trials (image/video/moving_dot) and leaves
stimulus-type filtering to each downstream notebook/report script, so this does the same for a faithful
apples-to-apples cache.

Requires the floor-pinned venv (NHDetector crashes on 5/63 real trials, 3 of which are in the image-stimulus
subset, under this shared venv's current/latest scipy - confirmed directly) and PYTHONPATH pointed at this
worktree - see this repo's CLAUDE.md on the editable-install trap.
"""
import time

from analysis._phase_e.article_reproduction.lund2013_helpers import DATASET_NAME, PROCESSED_DATA_DIR, DETECTORS
from analysis.process.full_pipeline import full_pipeline

###################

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
