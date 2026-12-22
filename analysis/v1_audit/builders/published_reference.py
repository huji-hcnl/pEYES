"""
Numbers printed in Nir & Deouell (2026, Behavior Research Methods 58:109, doi:10.3758/s13428-026-02983-5) and its
supplement (ESM 1), transcribed by hand from the published PDF/DOCX text - used only as a reproduction check on
the PUB arm (never as an input to any comparison). Each entry names the exact table/appendix it comes from.

Known transcription-level discrepancy inside the supplement itself: Appendix D2 (Table 5) lists the MCC and 1-NLD
columns in the opposite order to the authors' own committed notebook output
(`analysis/_article_results/lund2013/detector_analysis/fig2-sample_level_agreement.ipynb`, cell 6), i.e. the
printed "MCC" values (RA 81.8, MN 58.6) are the notebook's `complement_nld` values and the printed "1-NLD" values
(RA 80.2, MN 62.8) are its `mcc` values. `FIG2_NOTEBOOK_OUTPUT` below carries the notebook's exact numbers.
"""
from typing import Dict, Tuple

# (statistic, printed decimals) keyed by (measure, gt); "<0.001" p-values are implicit for every test below.
SAMPLE_AGREEMENT_FRIEDMAN_Q = {   # Appendix D2, Table 5 (as printed - MCC/1-NLD columns appear transposed, see above)
    ("cohen's_kappa", "RA"): 76.5, ("cohen's_kappa", "MN"): 61.6,
    ("mcc", "RA"): 81.8, ("mcc", "MN"): 58.6,
    ("complement_nld", "RA"): 80.2, ("complement_nld", "MN"): 62.8,
}

# Exact values from the authors' committed notebook output (fig2-sample_level_agreement.ipynb, cell 6).
FIG2_NOTEBOOK_OUTPUT = {
    ("cohen's_kappa", "MN"): (61.600000, 2.128058e-11), ("cohen's_kappa", "RA"): (76.525561, 1.861656e-14),
    ("complement_nld", "MN"): (58.575096, 8.760943e-11), ("complement_nld", "RA"): (81.838275, 1.489657e-15),
    ("mcc", "MN"): (62.769231, 1.229975e-11), ("mcc", "RA"): (80.152466, 3.322933e-15),
}

SAMPLE_SENSITIVITY_FRIEDMAN_Q = {   # Appendix E2, Table 9 (fixation/saccade sample-level d')
    ("fixation_d_prime", "RA"): 70.5, ("fixation_d_prime", "MN"): 54.0,
    ("saccade_d_prime", "RA"): 78.6, ("saccade_d_prime", "MN"): 56.2,
}

TEMPORAL_ALIGNMENT_KRUSKAL_H = {    # Appendix F2, Table 12 (and main text)
    ("fixation", "onset", "RA"): 997.7, ("fixation", "onset", "MN"): 751.9,
    ("fixation", "offset", "RA"): 2070.3, ("fixation", "offset", "MN"): 1394.4,
    ("saccade", "onset", "RA"): 2375.9, ("saccade", "onset", "MN"): 1527.6,
    ("saccade", "offset", "RA"): 1301.5, ("saccade", "offset", "MN"): 793.3,
}

BOUNDARY_SENSITIVITY_FRIEDMAN_Q = {  # Appendix G2 (Table 17, fixation) and H2 (Table 20, saccade), d' at dt<=5
    ("fixation", "onset", "RA"): 84.6, ("fixation", "onset", "MN"): 66.0,
    ("fixation", "offset", "RA"): 79.4, ("fixation", "offset", "MN"): 59.1,
    ("saccade", "onset", "RA"): 86.9, ("saccade", "onset", "MN"): 64.1,
    ("saccade", "offset", "RA"): 73.7, ("saccade", "offset", "MN"): 32.0,
}

# Appendix L3, Table 32: (dataset, event) -> gt -> (N_pairs, median onset d', median offset d', W)
ONSET_OFFSET_WILCOXON = {
    ("lund2013", "saccade"): {"RA": (140, 3.2, 1.9, 9348.0), "MN": (98, 3.3, 1.6, 4671.0)},
    ("lund2013", "fixation"): {"RA": (140, 2.0, 2.0, 710.5), "MN": (98, 2.8, 2.8, 262.0)},
    ("hfc", "fixation"): {"RA": (70, 0.8, 1.9, 161.0), "MN": (70, 1.1, 2.0, 284.0)},
}

HFC_SAMPLE_FRIEDMAN_Q = {           # Appendix I2, Table 23
    ("cohen's_kappa", "RA"): 56.0, ("cohen's_kappa", "MN"): 55.6,
    ("mcc", "RA"): 55.8, ("mcc", "MN"): 55.6,
    ("complement_nld", "RA"): 58.8, ("complement_nld", "MN"): 58.8,
    ("fixation_d_prime", "RA"): 54.2, ("fixation_d_prime", "MN"): 52.8,
}
HFC_BOUNDARY_SENSITIVITY_FRIEDMAN_Q = {   # Appendix K3, Table 29
    ("fixation", "onset", "RA"): 55.9, ("fixation", "onset", "MN"): 53.1,
    ("fixation", "offset", "RA"): 58.4, ("fixation", "offset", "MN"): 56.3,
}

# Table 4 (main text): {gt: {detector: {(event, boundary): (hit_rate_pct, RTO, RTD)}}}; "2nd annotator" is keyed
# by the other human's initials. RTO/RTD in samples.
_B = ("fixation", "onset"), ("fixation", "offset"), ("saccade", "onset"), ("saccade", "offset")


def _row(*vals: float) -> Dict[Tuple[str, str], Tuple[float, float, float]]:
    return {b: (vals[3 * i], vals[3 * i + 1], vals[3 * i + 2]) for i, b in enumerate(_B)}


TABLE4 = {
    "RA": {
        "MN": _row(95.9, -0.9, 4.0, 95.2, 0.0, 1.4, 98.7, 0.0, 1.2, 98.4, -0.7, 2.9),
        "ivt": _row(92.2, -4.0, 4.4, 93.8, -1.3, 1.5, 93.7, 1.3, 1.2, 93.1, 2.6, 5.0),
        "ivvt": _row(97.5, -0.4, 4.2, 98.0, 0.4, 1.6, 96.0, 1.2, 1.2, 95.5, 1.7, 4.3),
        "idt": _row(39.3, -12.1, 5.8, 55.6, 3.0, 3.7, 52.2, 2.8, 3.9, 52.0, -7.0, 3.6),
        "idvt": _row(39.3, -12.1, 5.8, 55.6, 3.0, 3.7, 52.9, 3.3, 1.7, 52.7, -6.9, 3.9),
        "engbert": _row(98.0, -1.4, 3.7, 99.0, -0.8, 1.4, 99.1, -0.7, 1.2, 98.7, 5.1, 5.4),
        "nh": _row(75.0, -0.3, 5.9, 76.9, -4.9, 3.4, 76.8, -5.1, 2.7, 75.2, 3.1, 5.1),
        "remodnav": _row(86.1, 0.5, 5.2, 72.6, -1.4, 2.4, 98.2, -1.3, 1.6, 98.0, 1.8, 4.5),
    },
    "MN": {
        "RA": _row(92.8, 0.9, 4.0, 95.0, 0.0, 1.4, 97.9, 0.0, 1.2, 97.6, 0.7, 2.9),
        "ivt": _row(94.1, -3.8, 4.8, 95.3, 1.2, 1.4, 95.0, 1.3, 1.3, 93.6, 3.4, 5.7),
        "ivvt": _row(97.8, -0.1, 4.3, 98.3, 0.3, 1.6, 97.6, 1.2, 1.3, 96.6, 2.1, 5.3),
        "idt": _row(43.3, -12.9, 6.3, 55.9, 3.0, 3.2, 52.3, 2.9, 3.6, 52.5, -6.2, 4.5),
        "idvt": _row(43.1, -13.0, 6.1, 55.9, 3.0, 3.2, 53.1, 3.4, 2.0, 53.1, -6.1, 4.5),
        "engbert": _row(99.0, -1.3, 4.1, 99.2, -0.7, 1.5, 98.9, -0.7, 1.2, 98.4, 6.1, 5.7),
        "nh": _row(72.5, -0.2, 5.8, 76.0, -5.0, 3.8, 74.0, -5.3, 2.8, 72.9, 3.7, 4.8),
        "remodnav": _row(82.9, 0.7, 5.5, 70.0, -1.3, 2.1, 97.6, -1.4, 1.6, 97.3, 2.3, 4.4),
    },
}

# Appendix J1, Table 28 (HFC fixations): {gt: {detector: {boundary: (hit_rate_pct, RTO, RTD)}}}
TABLE28 = {
    "RA": {
        "MN": {"onset": (93.8, 0.3, 3.5), "offset": (93.8, 0.4, 2.3)},
        "ivt": {"onset": (62.5, 3.5, 8.7), "offset": (65.1, 3.1, 7.5)},
        "ivvt": {"onset": (38.2, 2.8, 10.3), "offset": (38.2, 4.4, 8.8)},
        "idt": {"onset": (52.9, 5.7, 5.0), "offset": (52.2, 1.7, 5.7)},
        "idvt": {"onset": (55.3, 5.7, 4.9), "offset": (55.5, 2.2, 5.2)},
        "engbert": {"onset": (99.0, 1.5, 3.5), "offset": (98.8, 0.9, 2.5)},
        "nh": {"onset": (77.6, 2.2, 4.0), "offset": (76.9, 1.5, 2.7)},
        "remodnav": {"onset": (81.0, 1.7, 4.3), "offset": (73.3, 1.5, 3.9)},
    },
    "MN": {
        "RA": {"onset": (94.9, 0.3, 3.5), "offset": (94.9, 0.4, 2.3)},
        "ivt": {"onset": (64.5, 3.3, 9.0), "offset": (65.2, 2.6, 7.2)},
        "ivvt": {"onset": (39.2, 3.4, 10.5), "offset": (39.2, 3.3, 9.4)},
        "idt": {"onset": (52.8, 6.1, 4.5), "offset": (52.8, 2.5, 4.3)},
        "idvt": {"onset": (55.2, 6.1, 4.4), "offset": (56.4, 2.9, 4.2)},
        "engbert": {"onset": (99.0, 2.0, 2.5), "offset": (99.0, 1.3, 1.7)},
        "nh": {"onset": (78.8, 2.5, 3.1), "offset": (78.8, 1.1, 2.5)},
        "remodnav": {"onset": (81.1, 2.0, 3.4), "offset": (71.5, 2.0, 3.0)},
    },
}

# Table 2 (main text), lund2013+ annotations: {(stimulus, annotator): (subjects, sessions, samples, events,
# pct_labels[U/I, FIX, SAC, PSO, SP, BLI], pct_events[FIX, SAC, PSO, SP, BLI])}
TABLE2 = {
    ("all", "RA"): (30, 62, 381886, 5327, (0.1, 42.4, 5.3, 3.0, 46.8, 2.1), (22.4, 34.4, 25.2, 16.9, 1.2)),
    ("all", "MN"): (20, 34, 104745, 6939, (0.3, 61.5, 7.2, 4.4, 22.6, 4.1), (30.7, 33.7, 27.4, 6.5, 1.7)),
    ("image", "RA"): (18, 20, 87790, 1586, (0.1, 76.5, 9.2, 4.8, 4.8, 4.7), (35.5, 34.8, 26.4, 1.9, 1.5)),
    ("image", "MN"): (13, 14, 63849, 1118, (0.2, 79.6, 8.6, 5.2, 0.9, 5.5), (36.2, 33.7, 27.9, 0.3, 2.0)),
    ("video", "RA"): (18, 19, 274096, 3495, (0.1, 33.6, 4.4, 2.6, 57.9, 1.4), (17.1, 34.1, 25.2, 22.4, 1.2)),
    ("video", "MN"): (9, 9, 29029, 350, (0.1, 43.0, 5.2, 3.4, 46.4, 2.0), (23.1, 33.4, 27.7, 14.6, 1.1)),
    ("moving_dot", "RA"): (19, 23, 20000, 246, (1.0, 12.8, 4.7, 1.4, 79.5, 0.5), (13.0, 34.6, 16.7, 35.4, 0.4)),
    ("moving_dot", "MN"): (10, 11, 11867, 144, (1.4, 9.0, 4.5, 2.0, 81.6, 1.4), (6.9, 34.0, 22.9, 35.4, 0.7)),
}

# Table 3 (main text): threshold coverage (%), lund2013+-image, both annotators pooled.
TABLE3 = {
    ("fixation", "duration"): 98.24, ("fixation", "dispersion"): 98.76, ("fixation", "peak_velocity"): 71.66,
    ("saccade", "duration"): 97.2, ("saccade", "dispersion"): 79.22, ("saccade", "peak_velocity"): 99.57,
    ("saccade", "min_velocity"): 23.36, ("pso", "duration"): 92.5, ("blink", "duration"): 100.0,
}

# Table 1 (main text), in the printed row order: detector key -> (printed name, threshold type, reference as printed,
# EM types marked with a check: FIX, SAC, PSO, SP, BLI). The marks say which EM types a detector is designed to detect.
TABLE1 = {
    "ivt": ("I-VT", "Global", "Salvucci & Goldberg, 2000", ("FIXATION", "SACCADE", "BLINK")),
    "idt": ("I-DT", "Global", "Salvucci & Goldberg, 2000", ("FIXATION", "SACCADE", "BLINK")),
    "ivvt": ("I-VVT", "Global", "Komogortsev & Karpov, 2013", ("FIXATION", "SACCADE", "SMOOTH_PURSUIT", "BLINK")),
    "idvt": ("I-DVT", "Global", "Komogortsev & Karpov, 2013", ("FIXATION", "SACCADE", "SMOOTH_PURSUIT", "BLINK")),
    "engbert": ("Engbert", "Adaptive", "Engbert & Kliegl, 2003; Engbert & Mergenthaler, 2006", ("FIXATION", "SACCADE", "BLINK")),
    "nh": ("NH", "Adaptive", "Nyström & Holmqvist, 2010", ("FIXATION", "SACCADE", "PSO", "BLINK")),
    "remodnav": ("REMoDNaV", "Adaptive", "Dar et al., 2021", ("FIXATION", "SACCADE", "PSO", "SMOOTH_PURSUIT", "BLINK")),
}

# HFC-image annotation statistics quoted in the results text (HFC section): RA/MN fixation-sample share and the
# number of distinct fixation events.
HFC_TEXT = {"RA": (82.0, 753), "MN": (84.0, 750)}
