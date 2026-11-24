"""
Runs the real HFC pipeline for the published-equivalent `idt_pub`/`idvt_pub` detectors only (HEAD's IDT/IDVT
minus D-10, see published_detectors.py), into their own output directory - see lund2013_run_processing_pub.py for
why only these two. Same `full_pipeline` calls as `hfc_run_processing.py` (GLOBAL + FIXATION only, HFC's own
`MATCHING_SCHEMES`), same floor-pinned venv / PYTHONPATH requirements.
"""
import time

from analysis._phase_e.article_reproduction.hfc_helpers import (
    DATASET_NAME, PUB_PROCESSED_DATA_DIR, PUB_DETECTORS, MATCHING_SCHEMES,
)
from analysis.process.full_pipeline import full_pipeline

###################

start = time.time()
print(f"Processing '{DATASET_NAME}' with published-equivalent detectors: {list(PUB_DETECTORS.keys())}")

for step, pos_labels in (("(1) GLOBAL", None), ("(2) FIXATION", 1)):
    step_start = time.time()
    print(f"{step} pipeline")
    full_pipeline(
        output_dir=PUB_PROCESSED_DATA_DIR,
        dataset_name=DATASET_NAME,
        detectors=PUB_DETECTORS.values(),
        matching_schemes=MATCHING_SCHEMES,
        num_iterations=1,
        pos_labels=pos_labels,
        verbose=True,
    )
    print(f"\tCompleted {step} pipeline in {time.time() - step_start:.2f}s")

print(f"Total: {time.time() - start:.2f}s")
