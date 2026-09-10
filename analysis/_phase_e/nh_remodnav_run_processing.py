"""
Populates the on-disk pipeline cache (labels/events/matches/metrics) for both NH and REMoDNaV variants, plus the
untouched ivt/ivvt/idt/idvt/engbert (the real article's own 7-detector set), against real Lund2013 data, so
analysis/_phase_e/nh_remodnav_impact.py can read it back via analysis.statistics.*'s load functions - mirrors
analysis/_phase_e/run_processing.py and analysis/_article_results/lund2013/run_processing.py exactly (same
full_pipeline call graph, same 3-call global/fixation/saccade shape).

Requires PEYES_ANALYSIS_BASE_DIR to be set (analysis/utils.py's default points at a lab-shared network drive
not available in this environment) and PYTHONPATH pointed at this worktree specifically - see this repo's
CLAUDE.md on the editable-install trap.
"""
import time

from analysis._phase_e.nh_remodnav_helpers import DATASET_NAME, PROCESSED_DATA_DIR, DETECTORS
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
