import librosa
import numpy as np
from scipy.signal import butter, filtfilt

# ==========================================================
# 1. GUITAR-TONE ANALYSIS BANDS
# ==========================================================
INTERNAL_TONE_BANDS = {
    "Bass": (80, 180),
    "Low Mid": (180, 500),
    "Mid": (500, 2000),
    "Presence": (2000, 4000),
    "High Air": (4000, 6000),
}

AMP_EQ_BANDS = ["Low (Bass)", "Mid", "High (Treble)"]


# ==========================================================
# 2. PREPROCESSING
# ==========================================================
def highpass_filter(signal, sr, cutoff=70.0, order=4):
    """
    Remove sub-bass rumble and handling noise before analysis.
    """
    if len(signal) < 16:
        return signal

    nyquist = 0.5 * sr
    normal_cutoff = cutoff / nyquist
    normal_cutoff = min(max(normal_cutoff, 1e-6), 0.999)

    b, a = butter(order, normal_cutoff, btype="high", analog=False)
    return filtfilt(b, a, signal)


def lowpass_filter(signal, sr, cutoff=5000.0, order=4):
    """
    Remove excessive high-frequency hiss / mic harshness before analysis.
    Especially useful for browser / phone / laptop recordings.
    """
    if len(signal) < 16:
        return signal

    nyquist = 0.5 * sr
    normal_cutoff = cutoff / nyquist
    normal_cutoff = min(max(normal_cutoff, 1e-6), 0.999)

    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, signal)


def estimate_recording_noise_level(
    signal,
    frame_length=2048,
    hop_length=512,
    quiet_percentile=20,
    active_percentile=95,
):
    """
    Estimate separation between quieter and louder parts of the signal.
    Used only as a recording-quality heuristic.
    """
    rms = librosa.feature.rms(
        y=signal,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    if len(rms) == 0:
        return {
            "quiet_rms": 0.0,
            "active_rms": 0.0,
            "snr_like_ratio": 0.0,
        }

    quiet_rms = float(np.percentile(rms, quiet_percentile))
    active_rms = float(np.percentile(rms, active_percentile))
    snr_like_ratio = active_rms / (quiet_rms + 1e-12)

    return {
        "quiet_rms": quiet_rms,
        "active_rms": active_rms,
        "snr_like_ratio": float(snr_like_ratio),
    }


def preprocess_audio_for_tone_analysis(
    signal,
    sr,
    mode="upload",                # "upload" or "record"
    target_sr=22050,
    trim_top_db=None,
    min_duration=0.75,
    max_duration=30.0,
    start_skip_ms=None,
    highpass_cutoff=70.0,
    lowpass_cutoff_record=5000.0,
):
    """
    Prepare audio for tone analysis.

    upload mode:
        more permissive, assumes cleaner audio
    record mode:
        stricter, assumes noisier microphone capture

    Returns
    -------
    raw_trimmed : np.ndarray
    tone_normalized : np.ndarray
    sr : int
    preprocessing_info : dict
    """
    if signal is None or sr is None:
        raise ValueError("Audio could not be loaded.")

    signal = np.asarray(signal, dtype=np.float32)

    # Convert to mono first
    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    # Mode defaults
    if trim_top_db is None:
        trim_top_db = 30 if mode == "upload" else 25

    if start_skip_ms is None:
        start_skip_ms = 0 if mode == "upload" else 120

    # Resample before filtering
    if target_sr is not None and sr != target_sr:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Skip tiny bit at start for recordings (button click / handling noise)
    skip_samples = int(sr * start_skip_ms / 1000.0)
    if 0 < skip_samples < len(signal):
        signal = signal[skip_samples:]

    if len(signal) == 0:
        raise ValueError("Audio is empty after preprocessing.")

    # Always remove low rumble
    signal = highpass_filter(signal, sr, cutoff=highpass_cutoff)

    # In record mode, also tame harsh upper junk
    if mode == "record":
        signal = lowpass_filter(signal, sr, cutoff=lowpass_cutoff_record)

    # Trim silence
    trimmed, _ = librosa.effects.trim(signal, top_db=trim_top_db)

    if len(trimmed) == 0:
        raise ValueError("Audio is silent after trimming.")

    duration = len(trimmed) / sr
    if duration < min_duration:
        raise ValueError(f"Audio too short after trimming (< {min_duration:.2f}s).")
    if duration > max_duration:
        raise ValueError(f"Audio too long after trimming (> {max_duration:.1f}s).")

    peak = np.max(np.abs(trimmed)) + 1e-12
    tone_normalized = trimmed / peak

    preprocessing_info = {
        "mode": mode,
        "trim_top_db": trim_top_db,
        "start_skip_ms": start_skip_ms,
        "highpass_cutoff": highpass_cutoff,
        "lowpass_cutoff_record": lowpass_cutoff_record if mode == "record" else None,
    }

    return trimmed, tone_normalized, sr, preprocessing_info


def detect_possible_clipping(signal, threshold=0.995):
    """
    Simple heuristic to detect potential clipping.
    """
    if signal is None or len(signal) == 0:
        return False
    return bool(np.max(np.abs(signal)) >= threshold)


# ==========================================================
# 3. ACTIVE FRAME SELECTION
# ==========================================================
def get_active_frame_mask(
    signal,
    frame_length=2048,
    hop_length=512,
    threshold_ratio=None,
    mode="upload",
):
    """
    Identify frames with meaningful signal activity using frame RMS.
    Stricter in record mode to reduce weak noisy frames.
    """
    rms = librosa.feature.rms(
        y=signal,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    if len(rms) == 0:
        return None, rms

    if threshold_ratio is None:
        threshold_ratio = 0.20 if mode == "upload" else 0.30

    threshold = threshold_ratio * np.max(rms)
    active_mask = rms >= threshold

    if not np.any(active_mask):
        fallback_pct = 70 if mode == "upload" else 80
        active_mask = rms >= np.percentile(rms, fallback_pct)

    return active_mask, rms


# ==========================================================
# 4. FEATURE EXTRACTION
# ==========================================================
def extract_tone_features(
    signal,
    sr,
    mode="upload",                # "upload" or "record"
    hop_length=512,
    frame_length=2048,
    n_mfcc=13,
):
    """
    Extract tone-oriented audio features.

    EQ recommendations are based on normalized band ratios
    derived from the active-frame power spectrum.

    In record mode, the pipeline is stricter:
    - low-pass filtering
    - stricter active-frame masking
    - spectrogram noise-floor subtraction
    - reduced High Air influence in final treble profile
    """
    raw_trimmed, tone_normalized, sr, preprocessing_info = preprocess_audio_for_tone_analysis(
        signal,
        sr,
        mode=mode
    )

    # HPSS: keep sustained harmonic content
    harmonic, percussive = librosa.effects.hpss(tone_normalized)
    analysis_signal = harmonic

    # Power spectrogram
    power_spectrogram = np.abs(
        librosa.stft(analysis_signal, n_fft=frame_length, hop_length=hop_length)
    ) ** 2

    freqs = librosa.fft_frequencies(sr=sr, n_fft=frame_length)

    # Active frames
    active_mask, rms_frames = get_active_frame_mask(
        analysis_signal,
        frame_length=frame_length,
        hop_length=hop_length,
        mode=mode
    )

    if active_mask is None or len(active_mask) == 0:
        raise ValueError("Unable to detect active frames in audio.")

    if power_spectrogram.shape[1] != len(active_mask):
        min_len = min(power_spectrogram.shape[1], len(active_mask))
        power_spectrogram = power_spectrogram[:, :min_len]
        active_mask = active_mask[:min_len]
        rms_frames = rms_frames[:min_len]

    active_power_spectrogram = power_spectrogram[:, active_mask]

    if active_power_spectrogram.size == 0:
        raise ValueError("No usable active frames detected in audio.")

    # ------------------------------------------------------
    # Record-mode spectrogram cleanup
    # ------------------------------------------------------
    # Subtract a simple per-frequency noise floor to reduce:
    # hiss, room noise, fan noise, mic noise, weak constant junk
    if mode == "record":
        noise_floor = np.percentile(active_power_spectrogram, 10, axis=1, keepdims=True)
        active_power_spectrogram = np.maximum(active_power_spectrogram - noise_floor, 0.0)

    # Loudness-like metric from raw trimmed signal
    rms_raw = librosa.feature.rms(
        y=raw_trimmed,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]
    rms_raw = rms_raw[:len(active_mask)]
    rms_raw_active = rms_raw[active_mask] if np.any(active_mask) else rms_raw

    # Brightness descriptor
    centroid = librosa.feature.spectral_centroid(
        y=analysis_signal,
        sr=sr,
        hop_length=hop_length,
        n_fft=frame_length
    )[0]
    centroid = centroid[:len(active_mask)]
    centroid_active = centroid[active_mask] if np.any(active_mask) else centroid

    # Spectral flux on cleaned active spectrogram
    normalized_active_spectrum = active_power_spectrogram / (
        np.sum(active_power_spectrogram, axis=0, keepdims=True) + 1e-12
    )

    if normalized_active_spectrum.shape[1] > 1:
        flux = np.sqrt(np.sum(np.diff(normalized_active_spectrum, axis=1) ** 2, axis=0))
        spectral_flux_mean = float(np.mean(flux))
    else:
        spectral_flux_mean = 0.0

    # ------------------------------------------------------
    # INTERNAL BAND POWERS
    # ------------------------------------------------------
    internal_band_power = {}

    for band_name, (low_f, high_f) in INTERNAL_TONE_BANDS.items():
        idx = np.where((freqs >= low_f) & (freqs <= high_f))[0]

        if len(idx) == 0:
            internal_band_power[band_name] = 0.0
        else:
            internal_band_power[band_name] = float(np.mean(active_power_spectrogram[idx, :]))

    # ------------------------------------------------------
    # NORMALIZED INTERNAL BAND RATIOS
    # ------------------------------------------------------
    total_internal_band_power = sum(internal_band_power.values()) + 1e-12
    internal_band_ratios = {
        band: power / total_internal_band_power
        for band, power in internal_band_power.items()
    }

    # ------------------------------------------------------
    # AMP-STYLE EQ PROFILE
    # ------------------------------------------------------
    # In record mode, down-weight High Air because it often carries
    # hiss / room brightness / phone-speaker junk more than useful treble.
    high_air_weight = 0.5 if mode == "record" else 1.0

    amp_eq_profile = {
        "Low (Bass)": internal_band_ratios["Bass"] + 0.35 * internal_band_ratios["Low Mid"],
        "Mid": 0.65 * internal_band_ratios["Low Mid"] + internal_band_ratios["Mid"],
        "High (Treble)": internal_band_ratios["Presence"] + high_air_weight * internal_band_ratios["High Air"],
    }

    # Renormalize final amp profile
    amp_total = sum(amp_eq_profile.values()) + 1e-12
    amp_eq_profile = {
        band: value / amp_total
        for band, value in amp_eq_profile.items()
    }

    # MFCCs
    mfccs = librosa.feature.mfcc(
        y=analysis_signal,
        sr=sr,
        n_mfcc=n_mfcc,
        hop_length=hop_length,
        n_fft=frame_length
    )
    mfcc_mean = np.mean(mfccs, axis=1)

    # Harmonic-vs-percussive balance
    harmonic_energy = float(np.mean(harmonic ** 2))
    percussive_energy = float(np.mean(percussive ** 2))
    harmonic_ratio = harmonic_energy / (harmonic_energy + percussive_energy + 1e-12)

    # Noise-quality estimate
    noise_info = estimate_recording_noise_level(
        raw_trimmed,
        frame_length=frame_length,
        hop_length=hop_length
    )

    # Quality flags
    quality_flags = []
    duration = len(raw_trimmed) / sr

    if duration < 1.5:
        quality_flags.append("Very short clip; analysis may be less stable.")

    if detect_possible_clipping(raw_trimmed):
        quality_flags.append("Input may be clipped; tone estimates may be skewed.")

    high_air_ratio = internal_band_ratios["High Air"]
    if high_air_ratio > 0.18:
        quality_flags.append(
            "High-frequency content is unusually strong; this may reflect hiss, cymbals, mic noise, or room brightness."
        )

    if mode == "record":
        if noise_info["snr_like_ratio"] < 3.0:
            quality_flags.append(
                "Recording seems noisy or low-contrast; try a quieter room, closer mic placement, or a stronger signal."
            )
        elif noise_info["snr_like_ratio"] < 5.0:
            quality_flags.append(
                "Recording quality is moderate; results may improve with less background noise and a closer recording position."
            )

    features = {
        "sr": sr,
        "duration": duration,
        "mode": mode,
        "preprocessing_info": preprocessing_info,

        "rms_mean": float(np.mean(rms_raw_active)),
        "rms_decay": float(np.percentile(rms_raw_active, 95) - np.percentile(rms_raw_active, 5)),

        "centroid_mean": float(np.mean(centroid_active)),
        "centroid_var": float(np.var(centroid_active)),

        "spectral_flux_mean": spectral_flux_mean,
        "mfcc_mean": mfcc_mean,

        "internal_band_power": internal_band_power,
        "internal_band_ratios": internal_band_ratios,
        "amp_eq_profile": amp_eq_profile,

        "harmonic_ratio": harmonic_ratio,
        "noise_info": noise_info,
        "quality_flags": quality_flags,
    }

    return features


# ==========================================================
# 5. HEURISTIC EQ MAPPING
# ==========================================================
def ratio_difference_to_knob_step(diff, scale=28, knob_max=10, deadzone=0.03):
    """
    Convert a normalized band-ratio mismatch into a knob-step size.

    Parameters
    ----------
    diff : float
        target_ratio - user_ratio

    Interpretation
    --------------
    Positive diff:
        target has proportionally MORE of this band than user
    Negative diff:
        user has proportionally MORE of this band than target

    This is a heuristic mapping, not a calibrated amp model.
    """
    if abs(diff) <= deadzone:
        return 0

    step = int(round(abs(diff) * scale))
    step = max(1, min(knob_max, step))
    return step


def make_eq_knob_recommendation(
    diff,
    current_value,
    knob_max=10,
    deadzone=0.03,
    scale=28,
):
    """
    Convert a band-ratio mismatch into a user-facing EQ recommendation.

    Parameters
    ----------
    diff : float
        target_ratio - user_ratio
    current_value : int
        Current knob setting
    knob_max : int
        Maximum knob value
    deadzone : float
        Ignore small mismatches inside this range
    scale : float
        Controls how strongly ratio mismatch maps to knob movement

    Returns
    -------
    dict with:
    - text
    - target
    - delta
    """
    change = ratio_difference_to_knob_step(
        diff,
        scale=scale,
        knob_max=knob_max,
        deadzone=deadzone
    )

    if change == 0:
        return {
            "text": "Close match",
            "target": current_value,
            "delta": 0
        }

    if diff > 0:
        possible = knob_max - current_value
        if possible <= 0:
            return {
                "text": "Already maxed out ⚠",
                "target": current_value,
                "delta": 0
            }

        applied = min(change, possible)
        return {
            "text": f"Increase {applied} level{'s' if applied != 1 else ''}",
            "target": current_value + applied,
            "delta": applied
        }

    possible = current_value
    if possible <= 0:
        return {
            "text": "Already minimum ⚠",
            "target": current_value,
            "delta": 0
        }

    applied = min(change, possible)
    return {
        "text": f"Reduce {applied} level{'s' if applied != 1 else ''}",
        "target": current_value - applied,
        "delta": -applied
    }


def make_level_recommendation(target_rms, user_rms, current_value, knob_max=10):
    """
    Recommend a gain/level adjustment from RMS difference.

    Important:
    this is currently a loudness / signal-level heuristic,
    not a true physical model of amp distortion gain.
    """
    loudness_ratio = target_rms / (user_rms + 1e-12)
    delta_metric = np.log2(loudness_ratio + 1e-12)

    deadzone = 0.18
    if abs(delta_metric) <= deadzone:
        return {
            "text": "Close match",
            "target": current_value,
            "delta": 0
        }

    change = int(round(abs(delta_metric) * 2.5))
    change = max(1, min(4, change))

    if delta_metric > 0:
        possible = knob_max - current_value
        if possible <= 0:
            return {
                "text": "Already maxed out ⚠",
                "target": current_value,
                "delta": 0
            }

        applied = min(change, possible)
        return {
            "text": f"Increase {applied} level{'s' if applied != 1 else ''}",
            "target": current_value + applied,
            "delta": applied
        }

    possible = current_value
    if possible <= 0:
        return {
            "text": "Already minimum ⚠",
            "target": current_value,
            "delta": 0
        }

    applied = min(change, possible)
    return {
        "text": f"Reduce {applied} level{'s' if applied != 1 else ''}",
        "target": current_value - applied,
        "delta": -applied
    }


# ==========================================================
# 6. TONE COMPARISON + RECOMMENDATIONS
# ==========================================================
def compare_tone_profiles(target_features, user_features, amp_settings=None, knob_max=10):
    """
    Compare target and user tone profiles.

    Returns
    -------
    similarity : float
        Overall tone similarity score (0-100)
    recommendations : dict
        EQ + gain recommendations
    profile_deltas : dict
        Raw amp EQ profile differences
    warnings : list
        Reliability / quality notes
    """
    if amp_settings is None:
        amp_settings = {
            "Low (Bass)": 5,
            "Mid": 5,
            "High (Treble)": 5,
            "Gain": 5,
        }

    recommendations = {}
    profile_deltas = {}

    target_mode = target_features.get("mode", "upload")
    user_mode = user_features.get("mode", "upload")

    both_recorded = (target_mode == "record" and user_mode == "record")
    any_recorded = (target_mode == "record" or user_mode == "record")

    # ------------------------------------------------------
    # Mode-aware conservatism
    # ------------------------------------------------------
    if both_recorded:
        eq_deadzone = 0.07
        eq_scale = 14
        eq_strength = 0.45
        eq_max_step = 2
    elif any_recorded:
        eq_deadzone = 0.05
        eq_scale = 20
        eq_strength = 0.75
        eq_max_step = 3
    else:
        eq_deadzone = 0.03
        eq_scale = 28
        eq_strength = 1.00
        eq_max_step = 4

    # ------------------------------------------------------
    # EQ profile mismatch -> EQ knob recommendations
    # ------------------------------------------------------
    for band in AMP_EQ_BANDS:
        raw_diff = target_features["amp_eq_profile"][band] - user_features["amp_eq_profile"][band]
        scaled_diff = raw_diff * eq_strength

        profile_deltas[band] = float(raw_diff)

        rec = make_eq_knob_recommendation(
            diff=scaled_diff,
            current_value=amp_settings[band],
            knob_max=knob_max,
            deadzone=eq_deadzone,
            scale=eq_scale,
        )

        # Clamp maximum step size in lower-confidence modes
        if abs(rec["delta"]) > eq_max_step:
            clamped_delta = eq_max_step if rec["delta"] > 0 else -eq_max_step
            rec["delta"] = clamped_delta
            rec["target"] = max(0, min(knob_max, amp_settings[band] + clamped_delta))

            if clamped_delta > 0:
                rec["text"] = f"Increase {abs(clamped_delta)} levels"
            elif clamped_delta < 0:
                rec["text"] = f"Reduce {abs(clamped_delta)} levels"
            else:
                rec["text"] = "Close match"

        recommendations[band] = rec

    # ------------------------------------------------------
    # Additional sanity cap for record+record
    # Prevent very extreme EQ targets in low-confidence mode
    # ------------------------------------------------------
    if both_recorded:
        for band in AMP_EQ_BANDS:
            target_val = recommendations[band]["target"]
            clamped_target = min(max(target_val, 2), 8)

            if clamped_target != target_val:
                delta = clamped_target - amp_settings[band]
                recommendations[band]["target"] = clamped_target
                recommendations[band]["delta"] = delta

                if delta > 0:
                    recommendations[band]["text"] = f"Increase {delta} level{'s' if delta != 1 else ''}"
                elif delta < 0:
                    recommendations[band]["text"] = f"Reduce {abs(delta)} level{'s' if abs(delta) != 1 else ''}"
                else:
                    recommendations[band]["text"] = "Close match"

    # ------------------------------------------------------
    # Gain / level recommendation
    # Also gentler when recordings are involved
    # ------------------------------------------------------
    gain_rec = make_level_recommendation(
        target_rms=target_features["rms_mean"],
        user_rms=user_features["rms_mean"],
        current_value=amp_settings["Gain"],
        knob_max=knob_max
    )

    gain_max_step = 1 if both_recorded else 2 if any_recorded else 4
    if abs(gain_rec["delta"]) > gain_max_step:
        clamped_delta = gain_max_step if gain_rec["delta"] > 0 else -gain_max_step
        gain_rec["delta"] = clamped_delta
        gain_rec["target"] = max(0, min(knob_max, amp_settings["Gain"] + clamped_delta))

        if clamped_delta > 0:
            gain_rec["text"] = f"Increase {clamped_delta} level{'s' if clamped_delta != 1 else ''}"
        elif clamped_delta < 0:
            gain_rec["text"] = f"Reduce {abs(clamped_delta)} level{'s' if abs(clamped_delta) != 1 else ''}"
        else:
            gain_rec["text"] = "Close match"

    if both_recorded:
        gain_rec["target"] = min(max(gain_rec["target"], 2), 8)
        gain_rec["delta"] = gain_rec["target"] - amp_settings["Gain"]

        if gain_rec["delta"] > 0:
            gain_rec["text"] = f"Increase {gain_rec['delta']} level{'s' if gain_rec['delta'] != 1 else ''}"
        elif gain_rec["delta"] < 0:
            gain_rec["text"] = f"Reduce {abs(gain_rec['delta'])} level{'s' if abs(gain_rec['delta']) != 1 else ''}"
        else:
            gain_rec["text"] = "Close match"

    recommendations["Gain"] = gain_rec

    # ------------------------------------------------------
    # SIMILARITY SCORE
    # ------------------------------------------------------
    target_vec = np.array([
        target_features["internal_band_ratios"][k] for k in INTERNAL_TONE_BANDS.keys()
    ])
    user_vec = np.array([
        user_features["internal_band_ratios"][k] for k in INTERNAL_TONE_BANDS.keys()
    ])

    spectral_shape_score = float(
        np.dot(target_vec, user_vec) /
        ((np.linalg.norm(target_vec) * np.linalg.norm(user_vec)) + 1e-12)
    )

    centroid_score = max(
        0.0,
        1.0 - abs(user_features["centroid_mean"] - target_features["centroid_mean"]) /
        (target_features["centroid_mean"] + 1e-12)
    )

    flux_score = max(
        0.0,
        1.0 - abs(user_features["spectral_flux_mean"] - target_features["spectral_flux_mean"]) /
        (target_features["spectral_flux_mean"] + 1e-12 + 1e-6)
    )

    decay_score = max(
        0.0,
        1.0 - abs(user_features["rms_decay"] - target_features["rms_decay"]) /
        (target_features["rms_decay"] + 1e-12 + 1e-6)
    )

    dynamic_score = 0.5 * flux_score + 0.5 * decay_score

    loudness_score = max(
        0.0,
        1.0 - abs(user_features["rms_mean"] - target_features["rms_mean"]) /
        (target_features["rms_mean"] + 1e-12)
    )

    total_score = (
        0.50 * spectral_shape_score +
        0.20 * centroid_score +
        0.25 * dynamic_score +
        0.05 * loudness_score
    )

    similarity = float(np.clip(total_score, 0.0, 1.0) * 100.0)

    # ------------------------------------------------------
    # Warnings
    # ------------------------------------------------------
    warnings = []
    warnings.extend(target_features.get("quality_flags", []))
    warnings.extend(user_features.get("quality_flags", []))

    if abs(target_features["harmonic_ratio"] - user_features["harmonic_ratio"]) > 0.25:
        warnings.append(
            "Reference and user clips seem structurally different; one may contain more backing or percussive content."
        )

    if both_recorded:
        warnings.append(
            "Both clips were recorded through microphones; recommendations are intentionally more conservative."
        )
    elif any_recorded:
        warnings.append(
            "One recorded clip is involved; recommendations may be affected by room acoustics and mic coloration."
        )

    return round(similarity, 1), recommendations, profile_deltas, warnings


# ==========================================================
# 7. PICKUP SUGGESTION
# ==========================================================
def recommend_pickup_position(features):
    """
    Suggest a pickup position from the analyzed tonal profile.
    """
    bass = features["amp_eq_profile"]["Low (Bass)"]
    mid = features["amp_eq_profile"]["Mid"]
    treble = features["amp_eq_profile"]["High (Treble)"]
    centroid = features["centroid_mean"]

    if treble > 0.34 and centroid > 1800:
        return "Bridge pickup recommended for a brighter, cutting tone."
    elif bass > 0.22 and treble < 0.20 and centroid < 1400:
        return "Neck pickup recommended for a warmer, fuller tone."
    elif mid > 0.50:
        return "Middle / blend position may suit this more balanced, mid-forward tone."
    return "Try the middle / blend position first, then switch by ear."


