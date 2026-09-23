"""
Runs the real Lund2013 pipeline for the published-equivalent `idt_pub`/`idvt_pub` detectors only (HEAD's IDT/IDVT
minus D-10, see published_detectors.py), into their own output directory. The five other published-equivalent
detectors (ivt, ivvt, engbert, nh, remodnav) are bit-identical to HEAD's, so the report scripts read their columns
from the main run (`lund2013_run_processing.py`) and only these two from here. Same three `full_pipeline` calls as
`lund2013_run_processing.py`, same floor-pinned venv / PYTHONPATH requirements.
"""
import time

from analysis._phase_e.article_reproduction.lund2013_helpers import (
    DATASET_NAME, PUB_PROCESSED_DATA_DIR, PUB_DETECTORS,
)
from analysis.process.full_pipeline import full_pipeline

###################

start = time.time()
print(f"Processing '{DATASET_NAME}' with published-equivalent detectors: {list(PUB_DETECTORS.keys())}")

for step, pos_labels in (("(1) GLOBAL", None), ("(2) FIXATION", 1), ("(3) SACCADE", 2)):
    step_start = time.time()
    print(f"{step} pipeline")
    full_pipeline(
        output_dir=PUB_PROCESSED_DATA_DIR,
        dataset_name=DATASET_NAME,
        detectors=PUB_DETECTORS.values(),
        num_iterations=1,
        pos_labels=pos_labels,
        verbose=True,
    )
    print(f"\tCompleted {step} pipeline in {time.time() - step_start:.2f}s")

print(f"Total: {time.time() - start:.2f}s")
