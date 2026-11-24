"""
Diagnostic-only subclasses implementing D-2/D-5/D-6/D-7/D-8 (NHDetector) and D-5/D-24 (REMoDNaVDetector) - see
docs/CODE_REVIEW.md. Mirrors engbert_corrected.py's pattern exactly: these live outside peyes/, are never
registered in peyes.create_detector's factory, and the shipped NHDetector/REMoDNaVDetector are never touched.

Each overridden method is the current pEYES method's body copied verbatim except for the one fix it exists to
apply, specifically to minimize the risk of introducing any behavior difference beyond the named bugs. Two
name-mangled attributes (NHDetector.__find_local_minimum_index, REMoDNaVDetector.__LABEL_MAPPING) can't be
overridden/accessed the normal way from a subclass - see the inline notes at each site.
"""
import copy
from typing import Dict, Optional, Tuple

import numpy as np
import remodnav
from scipy.signal import savgol_filter

import peyes._utils.constants as cnst
from peyes._DataModels.Detector import NHDetector, REMoDNaVDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils.pixel_utils import pixels_to_visual_angle
from peyes._utils.vector_utils import get_chunk_indices


class CorrectedNHDetector(NHDetector):
    """ NHDetector with D-2, D-5, D-6, D-7, and D-8 fixed. Diagnostic-only - see module docstring. """

    @staticmethod
    def _find_local_minimum_index_or_none(
            arr: np.ndarray, idx: int, min_thresh=np.inf, move_back: bool = False
    ) -> Optional[int]:
        """
        Same search as NHDetector.__find_local_minimum_index (name-mangled, can't be overridden from here - see
        module docstring), but returns None instead of a bogus edge index when the loop exhausts without finding
        a genuine local minimum. idx==0/idx==len(arr)-1 are never actually tested as minima by the while-guard
        below, so the original's unconditional `return idx` made that fallback indistinguishable from a real
        minimum found exactly at the edge (D-8).
        """
        while 0 < idx < len(arr) - 1:
            if arr[idx] < min_thresh and arr[idx] < arr[idx + 1] and arr[idx] < arr[idx - 1]:
                return idx
            idx = idx - 1 if move_back else idx + 1
        return None

    def _velocities_and_accelerations(self, x: np.ndarray, y: np.ndarray, vd, ps) -> (np.ndarray, np.ndarray):
        """
        Calculates the 1st and 2nd derivatives of the gaze data, using the Savitzky-Golay filter. Then calculates the
        velocity and acceleration from the derivatives.

        Note the original paper calculates the velocity and acceleration using:
            v = sr * sqrt[(x')^2 + (y')^2] * pixel-to-angle-constant
            a = sr * sqrt[(x'')^2 + (y'')^2] * pixel-to-angle-constant
        We use `delta=1/self.sr` when calculating the derivatives, to account for sampling time, so we don't need to
        multiply by sr when computing `v` and `a`. See more in the scipy documentation and in the following links:
            - https://stackoverflow.com/q/56168730/8543025
            - https://github.com/scipy/scipy/issues/9910

        :param x: 1D array of x coordinates
        :param y: 1D array of y coordinates
        :return: angular velocity and acceleration of each point
        """
        px_to_deg_constant = pixels_to_visual_angle(1, vd, ps, False)
        ws = self._calc_num_samples(self.filter_duration_ms, self.sr)
        if ws <= self.filter_polyorder:
            raise RuntimeError(
                f"Cannot compute {self.filter_polyorder}-order Savitzky-Golay filter with window of duration "
                f"{ws} samples and sampling rate of {self.sr}Hz"
            )
        if ws % 2 == 0:
            # D-6: scipy accepts an even window but computes a genuinely different result than an odd one of
            # equal or neighboring length - round up (not down/nearest, which don't disambiguate an equidistant
            # even number anyway) so filter_duration_ms is honored as a floor, not silently under-smoothed.
            ws += 1
        # calculate angular velocity (deg/s): v = sqrt((x')^2 + (y')^2) * pixel-to-angle-constant:
        dx = savgol_filter(x, ws, self._filter_polyorder, deriv=1, delta=1 / self.sr)
        dy = savgol_filter(y, ws, self._filter_polyorder, deriv=1, delta=1 / self.sr)
        v = np.sqrt(dx ** 2 + dy ** 2) * px_to_deg_constant
        # calculate angular acceleration (deg/s^2): a = sqrt((x'')^2 + (y'')^2) * pixel-to-angle-constant:
        ddx = savgol_filter(x, ws, self._filter_polyorder, deriv=2, delta=1 / self.sr)
        ddy = savgol_filter(y, ws, self._filter_polyorder, deriv=2, delta=1 / self.sr)
        a = np.sqrt(ddx ** 2 + ddy ** 2) * px_to_deg_constant
        return v, a

    def _calculate_saccade_thresholds(self, v: np.ndarray, max_iters: int = 100) -> (float, float):
        """
        Calculates the threshold velocities for saccade peaks (PT) and saccade onsets (OnT):
        1. Initialize PT as the maximal value (in range 75-300 deg/s) that has at least one sample with higher velocity.
        2. Iteratively update PT until convergence:
            a. Find samples with velocity below PT.
            b. If enforce_min_dur is True:
                - ignore samples that aren't part of a chunk of length >= min_fixation_samples.
                - chunks of sufficient length are shortened by min_saccade_samples // 3 samples at each edge, to avoid
                    contamination from saccades.
            c. Calculate mean & std of velocity below PT.
            d. Update PT = mean + 6 * std
        3. After convergence, calculate OnT as the mean velocity of samples below PT + 3 * std of velocity below PT.
        See more details in https://shorturl.at/wyCH7.

        :param v: angular velocities of the gaze data (deg/s)
        :param max_iters: maximum number of iterations (default is 100)
        :return:
            pt (float) - threshold velocity for detecting saccade peaks
            ont (float) - threshold velocity for detecting saccade onsets
        """
        # find the starting PT value, by making sure there are at least 1 peak with higher velocity
        start_pt_options = np.arange(300, 74, -25)
        is_v_above_pt = (v > start_pt_options[:, np.newaxis]).any(axis=1)
        # D-2: is_v_above_pt is [False,...,False,True,...,True] (monotonic as start_pt_options decreases) -
        # argmin always returns the first False (index 0, since False<True) whenever any False exists, i.e.
        # almost always, so `pt` always seeded at 300 regardless of the data. argmax returns the first True:
        # the highest PT the data can actually support - the intended adaptive behavior.
        pt = start_pt_options[np.argmax(is_v_above_pt)] if any(is_v_above_pt) else np.median(start_pt_options)
        # iteratively update PT value until convergence
        pt_prev = 0
        is_below_pt = v <= pt
        min_chunk_size = self.min_fixation_samples
        num_edge_sample_to_drop = self._calc_num_samples(self._min_saccade_duration // 3, self.sr)
        while abs(pt - pt_prev) > 1 and max_iters > 0:
            pt_prev = pt
            max_iters -= 1
            is_below_pt = v <= pt
            if self.ignore_short_peak_durations:
                # only consider samples that are part of a chunk of length >= min_fixation_samples:
                chunks_below_pt = [
                    ch for ch in get_chunk_indices(is_below_pt) if is_below_pt[ch[0]] and len(ch) >= min_chunk_size
                ]
                if num_edge_sample_to_drop > 0:
                    chunks_below_pt = [ch[num_edge_sample_to_drop: -num_edge_sample_to_drop] for ch in chunks_below_pt]
                if len(chunks_below_pt) > 0:
                    is_below_pt = np.concatenate(chunks_below_pt)
            mu = np.nanmean(v[is_below_pt])
            sigma = np.nanstd(v[is_below_pt])
            pt = mu + 6 * sigma
        if max_iters == 0:
            raise RuntimeError("Failed to converge on PT_1 value for saccade detection")
        if not np.isfinite(pt):
            raise RuntimeError("PT_1 did not converge to a finite value for saccade detection")
        ont = np.nanmean(v[is_below_pt]) + 3 * np.nanstd(v[is_below_pt])
        return pt, ont

    def _extract_saccade_info(
            self, v: np.ndarray, pt: float, ont: float, min_peak_samples: int = 2
    ) -> Dict[int, Tuple[int, int, int, float]]:
        """
        Detects saccades in the gaze data based on the angular velocity:
        1. Detect samples with velocity exceeding the saccade peak threshold (PT)
        2. Find the 1st sample preceding each peak with velocity below the onset threshold (OnT) and is a local minimum
        3. Find the 1st sample following each peak with velocity below the offset threshold (OfT) and is a local minimum
        4. Match each saccade peak-idx with its onset-idx, offset-idx and offset-threshold-velocity

        :param v: angular velocity of the gaze data
        :param pt: saccades' peak threshold velocity
        :param ont: saccades' onset threshold velocity
        :param min_peak_samples: minimum number of samples for a peak to be considered a saccade, otherwise ignored
        :return: dict mapping saccade id -> (onset-idx, peak-idx, offset-idx, offset-threshold-velocity)
        """
        is_above_pt = v > pt
        chunks_above_pt = [  # assume very short peaks are noise
            ch for ch in get_chunk_indices(is_above_pt) if is_above_pt[ch[0]] and len(ch) >= min_peak_samples
        ]
        # each chunk is a possible saccade, find the onset and offset of each saccade
        saccades_info = {}  # saccade_id -> (start_idx, peak_idx, end_idx, offset_threshold)
        for chunk in chunks_above_pt:
            peak_idx: int = int(chunk[0])
            # find the onset of the saccade: the 1st local minimum preceding the peak with v<=OnT
            onset_idx = self._find_local_minimum_index_or_none(v, peak_idx, ont, move_back=True)
            if onset_idx is None:
                # D-8: onset search never found a genuine local minimum before reaching the array start - skip
                # this saccade rather than fabricate an onset at index 0 (indistinguishable from a real one).
                continue
            # calculate the offset threshold: OfT = a * OnT + b * OtT
            # note the locally adaptive term: OtT = mean(v) + 3 * std(v) for the min_fixation_samples before the onset
            window_start_idx = max(0, onset_idx - self.min_fixation_samples)
            window_vel = v[window_start_idx: onset_idx]
            ott = np.nanmean(window_vel) + 3 * np.nanstd(window_vel)
            if np.isfinite(ott) and ott < pt:
                offset_threshold = self.alpha * ont + self.beta * ott
            else:
                offset_threshold = ont
            last_peak_idx: int = int(chunk[-1])
            offset_idx = self._find_local_minimum_index_or_none(v, last_peak_idx, offset_threshold, move_back=False)
            if offset_idx is None:
                # D-8: symmetric with onset - an offset search that never finds a real dip is exactly as
                # suspect as one whose onset-search doesn't.
                continue
            # D-8: key by the running count of saccades actually kept (not the chunk's own enumerate index),
            # so _detect_psos's `saccade_info[sac_id]` lookup (which assumes contiguous 0..N-1 keys) stays valid
            # even when some chunks above are skipped.
            saccades_info[len(saccades_info)] = (onset_idx, peak_idx, offset_idx, offset_threshold)
        return saccades_info

    def _detect_psos(
            self, v: np.ndarray, saccade_info: Dict[int, Tuple[int, int, int, float]]
    ) -> Dict[int, Tuple[int, int, bool]]:
        """
        Detects PSOs in the gaze data based on the angular velocity:
        1. Determine what velocity threshold to use for PSO detection (depending on value of self._detect_high_psos)
        2. Check if a window of length min fixation duration, succeeding each saccade, has samples above AND below the
              threshold. If so, there is a PSO.
        3. Identify the end of the PSO - the first local velocity-minimum after the last sample above the threshold
        4. Ignore PSOs with amplitude exceeding the preceding saccade

        :param v: angular velocity of the gaze data
        :param saccade_info: dictionary of saccade id -> (onset-idx, peak-idx, offset-idx, offset-threshold-velocity)
        :return: dict matching saccade id with PSO start-idx, end-idx and PSO type (high or low)
        """
        max_pso_samples = self._calc_num_samples(self._max_pso_duration, self.sr)
        pso_info = {}  # saccade_id -> (start_idx, end_idx, pso_type)

        # extract saccade indices to ready-to-use lists
        saccade_info_list = sorted(saccade_info.items(), key=lambda x: x[0])
        saccade_onset_idxs = np.array([info[1][0] for info in saccade_info_list])
        saccade_peak_idxs = np.array([info[1][1] for info in saccade_info_list])
        saccade_offset_idxs = np.array([info[1][2] for info in saccade_info_list])

        # find PSO start & end idxs after each saccade
        sac_id = 0
        while sac_id < len(saccade_info):
            sac_onset_idx, sac_peak_idx, sac_offset_idx, sac_offset_threshold = saccade_info[sac_id]
            # if a window succeeding a saccade has samples above AND below the offset threshold, there is a PSO
            start_idx, end_idx = 1 + sac_offset_idx, min([1 + sac_offset_idx + self.min_fixation_samples, len(v)])
            window = v[start_idx: end_idx]
            is_above, is_below = window > sac_offset_threshold, window < sac_offset_threshold
            if not (any(is_above) and any(is_below)):
                # no PSO for this saccade
                sac_id += 1
                continue

            # if the window contains samples with velocity above saccades' peak threshold, but below the preceding
            # saccade's max velocity, it is considered "high" PSO and contains saccade peaks
            end_idx = start_idx + np.where(is_above)[0][-1]
            is_high_pso = False
            is_peak_in_window = [start_idx <= p_idx < end_idx for p_idx in saccade_peak_idxs]
            if any(is_peak_in_window):
                last_peak = np.where(is_peak_in_window)[0][-1]
                last_offset_idx = saccade_offset_idxs[last_peak]
                # D-7: plain .max() propagates NaN (v is the denoised array, so noise-masked samples can fall
                # inside either window), silently making "<" always False. Use np.nanmax when there's real data
                # to compare; when a whole window is NaN, treat the outcome as "not high" directly rather than
                # guessing (e.g. via -inf, which would manufacture a positive call from missing data alone).
                left_window = v[start_idx: last_offset_idx]
                right_window = v[sac_onset_idx: sac_offset_idx]
                if np.any(~np.isnan(left_window)) and np.any(~np.isnan(right_window)):
                    if np.nanmax(left_window) < np.nanmax(right_window):
                        # only allow high PSO if its max velocity is below the previous saccade's max velocity
                        is_high_pso = True
                        end_idx = max([end_idx, last_offset_idx])

            # move forward from the last sample above the threshold to find the first local minimum
            #
            # NOT a D-8 site, despite calling the same underlying search: this call always passes idx=0, and
            # the search's own `0 < idx < len(arr)-1` bound means idx=0 is never even tested - so the ORIGINAL
            # __find_local_minimum_index(window, 0, ..., move_back=False) is a structural no-op that always
            # returns 0 immediately (confirmed directly), not a "searched and fabricated an edge" result the
            # way the onset/offset call sites in _extract_saccade_info are. Using _find_local_minimum_index_or_none
            # here would turn that harmless no-op into "always None", i.e. every single PSO gets dropped - a
            # drastic, unrelated behavior change, not a D-8 fix. Call the original unmodified helper by its exact
            # mangled name instead, preserving this site's behavior exactly.
            window = v[end_idx: len(v)]
            min_idx_in_window = self._NHDetector__find_local_minimum_index(window, 0, sac_offset_threshold, move_back=False)
            end_idx += min_idx_in_window
            if end_idx - start_idx > max_pso_samples:
                # PSO is too long, ignore it
                sac_id += 1
                continue

            # save PSO info
            pso_info[sac_id] = (start_idx, end_idx, is_high_pso)

            # move to the next saccade
            next_sac_idx = np.where(saccade_onset_idxs > end_idx)[0]
            if len(next_sac_idx):
                sac_id = next_sac_idx[0]
            else:
                break
        return pso_info

    @staticmethod
    def _classify_samples(
            labels: np.ndarray,
            is_noise: np.ndarray,
            saccade_info: Dict[int, Tuple[int, int, int, float]],
            pso_info: Dict[int, Tuple[int, int, bool]],
            allow_high_psos: bool,
    ) -> (np.ndarray, np.ndarray):
        """
        Classifies each sample as either noise, saccade, PSO, fixation or blink. Samples that are not classified as
        noise, blink, saccade or PSO are considered fixations.

        If we allow high PSOs we override the saccade classification when a high PSO was also detected (i.e. we consider
        a saccade immediately following a previous saccade as high-PSO).
        Note the matlab implementation does the opposite, and first merges subsequent saccades that are only separated
        by a few PSO samples, and classifies the union as a saccade. We don't do this here (see in https://shorturl.at/EMOQR)

        :param is_noise: boolean array indicating noise samples
        :param saccade_info: dict of saccade id -> (onset-idx, peak-idx, offset-idx, offset-threshold-velocity)
        :param pso_info: dict of saccade -> (PSO start-idx, PSO end-idx and PSO type (high or low))
        :return: array of classified samples
        """
        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        # D-5: snapshot BEFORE any saccade/PSO writes below, so a blink sample can never be overwritten -
        # the original re-derived is_blinks AFTER both write loops, by which point it was already too late.
        is_blinks = labels == EventLabelEnum.BLINK
        for val in saccade_info.values():
            onset_idx, _, offset_idx, _ = val
            span = np.arange(onset_idx, offset_idx)
            labels[span[~is_blinks[span]]] = EventLabelEnum.SACCADE
        for val in pso_info.values():
            start_idx, end_idx, is_high = val
            if is_high and not allow_high_psos:
                # high PSO are essentially saccades that immediately follow a previous saccade
                continue
            span = np.arange(start_idx, end_idx)
            labels[span[~is_blinks[span]]] = EventLabelEnum.PSO

        is_saccade = labels == EventLabelEnum.SACCADE
        is_pso = labels == EventLabelEnum.PSO
        labels[~(is_noise | is_saccade | is_pso | is_blinks)] = EventLabelEnum.FIXATION
        return labels


class CorrectedREMoDNaVDetector(REMoDNaVDetector):
    """ REMoDNaVDetector with D-5 and D-24 fixed. Diagnostic-only - see module docstring. """

    def _detect_impl_inner(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        classifier = remodnav.EyegazeClassifier(
            px2deg=pixels_to_visual_angle(1, viewer_distance_cm, pixel_size_cm, use_radians=False),
            sampling_rate=self.sr,
            min_saccade_duration=self._min_saccade_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            min_intersaccade_duration=self.min_inter_saccade_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            saccade_context_window_length=self.saccade_context_window_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            velthresh_startvelocity=self.saccade_initial_velocity_threshold,
            max_initial_saccade_freq=self.saccade_initial_max_freq,
            noise_factor=self.saccade_onset_threshold_noise_factor,
            min_pursuit_duration=self.min_smooth_pursuit_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            pursuit_velthresh=self.smooth_pursuit_drift_velocity_threshold,
            lowpass_cutoff_freq=self.smooth_pursuits_lowpass_cutoff_freq,
            min_fixation_duration=self.min_fixation_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            max_pso_duration=self.max_pso_duration_ms / cnst.MILLISECONDS_PER_SECOND,
        )
        xy = np.rec.fromarrays([x, y], names="{},{}".format(cnst.X, cnst.Y), formats="<f8,<f8")
        pp = classifier.preproc(
            xy,
            max_vel=self.max_velocity,
            savgol_polyord=self.savgol_filter_polyorder,
            savgol_length=self.savgol_filter_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            median_filter_length=self.median_filter_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            min_blink_duration=self.min_blink_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            dilate_nan=self.pad_blinks_ms / cnst.MILLISECONDS_PER_SECOND,
        )
        detected_events = classifier(pp, classify_isp=True, sort_events=True)
        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        # exact mangled name for REMoDNaVDetector's private __LABEL_MAPPING - a normal `self.__LABEL_MAPPING`
        # written here would mangle to this class's own name instead, and silently fail to find it.
        label_mapping = self._REMoDNaVDetector__LABEL_MAPPING
        return self._events_to_labels(labels, detected_events, self.sr, label_mapping)

    @staticmethod
    def _events_to_labels(labels: np.ndarray, detected_events, sr: float, label_mapping: Dict[str, EventLabelEnum]) -> np.ndarray:
        """
        Extracted out of _detect_impl_inner purely for direct testability of D-5/D-24 without needing the real
        external remodnav classifier - not a change in what the fix does, just where it's callable from.
        """
        # D-5: snapshot BEFORE the event-write loop below, so a blink sample can never be overwritten - the
        # original had no such guard at all.
        is_blinks = labels == EventLabelEnum.BLINK
        for event in detected_events:
            start_sample = round(event["start_time"] * sr)
            end_sample = round(event["end_time"] * sr)
            label = label_mapping[event["label"]]
            # D-24: end-exclusive (was end_sample+1) - matches NH's convention and this codebase's settled
            # duration = end - start half-open-interval convention (C-10), and structurally prevents a later
            # event's write from claiming a sample its chronological predecessor already claimed.
            span = np.arange(start_sample, end_sample)
            labels[span[~is_blinks[span]]] = label  # D-5: never overwrite a real blink sample
        return labels
