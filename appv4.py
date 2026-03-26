import streamlit as st
import librosa
import numpy as np
import tempfile
import requests

from enginev4 import (
    extract_tone_features,
    compare_tone_profiles,
    recommend_pickup_position,
    AMP_EQ_BANDS,
)

# ==========================================================
# 1. PAGE SETUP
# ==========================================================
st.set_page_config(page_title="Tone-Nail", layout="wide")
st.title("Tone-Nail")
st.subheader("Match your guitar tone to any reference!")

st.info("""
**How to use Tone-Nail**

1. Add a **reference tone**  
   Upload a clip or record one.

2. Add **your guitar tone**  
   Upload a clip or record your amp/guitar.

3. Set your **current amp settings**  
   Use the sliders in the sidebar.

4. Click **Analyze Tone**  
   Apply the suggested settings!
""")

with st.expander("📌 Recording tips"):
    st.markdown("""
- For best results, recommended workflow: **Upload** reference → record your guitar → analyse → adjust → repeat!
- Record your guitar close to the amp
- Use a quiet room when recording  
- Keep a consistent distance from the mic  
- Avoid clipping
""")

st.markdown("---")
# ==========================================================
# 2. HELPERS
# ==========================================================
def bytes_to_audio(audio_bytes, suffix=".wav", target_sr=22050):
    """
    Convert uploaded/recorded bytes to mono librosa audio.
    """
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(audio_bytes)
            path = f.name

        audio, sr = librosa.load(path, sr=None, mono=True)
        return audio, sr

    except Exception as e:
        st.error(f"Failed to process audio: {e}")
        return None, None


def basic_input_check(audio, sr, min_dur=0.75, max_dur=30.0, min_rms=1e-4):
    """
    Basic pre-engine checks.
    """
    if audio is None or sr is None:
        return False, "No audio loaded."

    duration = len(audio) / sr
    rms = np.sqrt(np.mean(audio ** 2)) if len(audio) > 0 else 0.0

    if duration < min_dur:
        return False, f"Audio too short (< {min_dur:.2f}s). Please record a slightly longer clip."
    if duration > max_dur:
        return False, f"Audio too long (> {max_dur:.1f}s). Please shorten it."
    if rms < min_rms:
        return False, "Audio appears too quiet or silent."

    return True, None


def pre_analysis_checks(ref_audio, user_audio, sr_ref, sr_user):
    ok = True

    if ref_audio is None or sr_ref is None:
        st.error("Please provide a reference clip.")
        ok = False

    if user_audio is None or sr_user is None:
        st.error("Please provide your guitar clip.")
        ok = False

    if not ok:
        return False

    ok_ref, msg_ref = basic_input_check(ref_audio, sr_ref)
    ok_user, msg_user = basic_input_check(user_audio, sr_user)

    if not ok_ref:
        st.error(f"Reference audio issue: {msg_ref}")
    if not ok_user:
        st.error(f"Your audio issue: {msg_user}")

    return ok_ref and ok_user

def render_knob_card(label, current_val, rec):
    target = rec["target"]
    status = rec["text"]

    st.markdown(f"**{label}**")
    st.markdown(f"### {current_val} → {target}")
    st.caption(f"Current: {current_val}/10")
    st.progress(int(target * 10))
    st.caption(f"Recommended: {target}/10")

    if status == "Close match":
        st.success(status)
    elif "Already" in status:
        st.warning(status)
    else:
        st.info(status)

def get_confidence_level(ref_features, user_features, warnings):
    """
    Convert analysis conditions into a simple confidence label.
    """
    score = 100

    # Recorded audio is generally less reliable than uploaded audio
    if ref_features.get("mode") == "record":
        score -= 25
    if user_features.get("mode") == "record":
        score -= 10

    # Warnings reduce confidence
    score -= 12 * len(set(warnings))

    # Noisy recordings reduce confidence further
    ref_noise = ref_features.get("noise_info", {}).get("snr_like_ratio", None)
    user_noise = user_features.get("noise_info", {}).get("snr_like_ratio", None)

    if ref_features.get("mode") == "record" and ref_noise is not None:
        if ref_noise < 3.0:
            score -= 20
        elif ref_noise < 5.0:
            score -= 10

    if user_features.get("mode") == "record" and user_noise is not None:
        if user_noise < 3.0:
            score -= 12
        elif user_noise < 5.0:
            score -= 6

    # Strong structural mismatch
    harmonic_gap = abs(
        ref_features.get("harmonic_ratio", 0.0) - user_features.get("harmonic_ratio", 0.0)
    )
    if harmonic_gap > 0.25:
        score -= 12

    # Clamp
    score = max(0, min(100, score))

    if score >= 75:
        return "High", "🟢"
    elif score >= 45:
        return "Medium", "🟡"
    else:
        return "Low", "🔴"

# ==========================================================
# 3. INPUT UI
# ==========================================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("🎧 Reference Tone")
    ref_input_method = st.radio(
        "Choose reference input method - Best accuracy usually comes from uploading the reference clip.",
        ["Record", "Upload"],
        key="ref_input_method",
        horizontal=True
    )

    if ref_input_method == "Record":
        ref_audio_file = st.audio_input("Record the reference tone")
    else:
        ref_audio_file = st.file_uploader(
            "Upload reference audio",
            type=["wav", "mp3", "m4a", "ogg"],
            key="ref_upload"
        )

    if ref_audio_file:
        ref_audio_bytes = ref_audio_file.read()
        st.audio(ref_audio_bytes)

        suffix = ".wav"
        if hasattr(ref_audio_file, "name") and "." in ref_audio_file.name:
            suffix = "." + ref_audio_file.name.split(".")[-1].lower()

        ref_audio, sr_ref = bytes_to_audio(ref_audio_bytes, suffix=suffix)
    else:
        ref_audio, sr_ref = None, None

with col2:
    st.subheader("🎸 Your Guitar Tone")
    user_input_method = st.radio(
        "Choose your tone input method",
        ["Record", "Upload"],
        key="user_input_method",
        horizontal=True
    )

    if user_input_method == "Record":
        user_audio_file = st.audio_input("Record your tone")
    else:
        user_audio_file = st.file_uploader(
            "Upload your guitar audio",
            type=["wav", "mp3", "m4a", "ogg"],
            key="user_upload"
        )

    if user_audio_file:
        user_audio_bytes = user_audio_file.read()
        st.audio(user_audio_bytes)

        suffix = ".wav"
        if hasattr(user_audio_file, "name") and "." in user_audio_file.name:
            suffix = "." + user_audio_file.name.split(".")[-1].lower()

        user_audio, sr_user = bytes_to_audio(user_audio_bytes, suffix=suffix)
    else:
        user_audio, sr_user = None, None
st.markdown("---")

# ==========================================================
# 4. SIDEBAR AMP SETTINGS
# ==========================================================
st.sidebar.header("🎛 Your Current Amp Settings")
st.sidebar.caption("Set your amp as it is right now before analysis.")
st.sidebar.markdown("---")

bass = st.sidebar.slider("Low (Bass)", 0, 10, 5)
mid = st.sidebar.slider("Mid", 0, 10, 5)
treble = st.sidebar.slider("High (Treble)", 0, 10, 5)
gain = st.sidebar.slider("Gain", 0, 10, 5)

amp_settings = {
    "Low (Bass)": bass,
    "Mid": mid,
    "High (Treble)": treble,
    "Gain": gain,
}

st.sidebar.markdown("---")
st.sidebar.caption(
    "Tip: use small adjustments first. Extreme recommendations are usually a sign of mismatched recordings, not necessarily a bad tone."
)


# ==========================================================
# 5. SESSION STATE
# ==========================================================
if "last_results" not in st.session_state:
    st.session_state.last_results = None


# ==========================================================
# 6. ANALYSIS
# ==========================================================
def run_analysis():
    try:
        ref_mode = "record" if ref_input_method == "Record" else "upload"
        user_mode = "record" if user_input_method == "Record" else "upload"

        ref_features = extract_tone_features(ref_audio, sr_ref, mode=ref_mode)
        user_features = extract_tone_features(user_audio, sr_user, mode=user_mode)

        similarity, recommendations, deltas, warnings = compare_tone_profiles(
            target_features=ref_features,
            user_features=user_features,
            amp_settings=amp_settings,
            knob_max=10)
        
        confidence_label, confidence_icon = get_confidence_level(
            ref_features,
            user_features,
            warnings
        )

        pickup_rec = recommend_pickup_position(user_features)

        # -----------------------
        # Summary
        # -----------------------
        st.subheader("🎯 Tone Match")
        st.metric(label="Your score", value=f"{similarity:.0f}%")
        st.markdown(f"**Confidence:** {confidence_icon} {confidence_label}")
        st.caption(
            "Treat this as a guidance score, not a lab-grade measurement. "
            "Confidence reflects recording quality and input reliability, not just the match score. "
            "Your ears should make the final call."
        )

        if similarity < 45:
            st.error("The tones are still quite different... Hmmm...")
        elif similarity < 75:
            st.warning("You're getting closer...")
        else:
            st.success("Nice tone!")

        # -----------------------
        # Recommendations
        # -----------------------
        st.subheader("🎛 Amp Recommendations")

        cols = st.columns(4)
        rec_order = ["Low (Bass)", "Mid", "High (Treble)", "Gain"]

        for col, key in zip(cols, rec_order):
            with col:
                render_knob_card(key, amp_settings[key], recommendations[key])
        
        # -----------------------
        # Why these settings?
        # -----------------------
        with st.expander("Why these settings?"):
            st.write(
        "Tone-Nail compares the tonal balance of your recording against the reference, "
        "then suggests amp changes to move your sound closer."
            )

            for band in ["Low (Bass)", "Mid", "High (Treble)"]:
                diff = deltas[band]
                if diff > 0.03:
                    st.write(f"- The reference has relatively more **{band}** than your tone.")
                elif diff < -0.03:
                    st.write(f"- Your tone has relatively more **{band}** than the reference.")
                else:
                    st.write(f"- Your **{band}** is already fairly close to the reference.")

        # -----------------------
        # Pickup recommendation
        # -----------------------
        st.subheader("🎚 Pickup Recommendation")
        st.write(pickup_rec)

        # -----------------------
        # Warnings / reliability
        # -----------------------
        if warnings:
            with st.expander("Reliability Notes"):
                unique_warnings = list(dict.fromkeys(warnings))
                for w in unique_warnings:
                    st.warning(w)

                if ref_mode == "record" or user_mode == "record":
                    st.info(
                        "Browser/phone recordings can shift EQ and loudness because of mic coloration, auto gain, compression, and room acoustics."
                        )



        st.session_state.last_results = {
            "ref_features": ref_features,
            "user_features": user_features,
            "similarity": similarity,
            "recommendations": recommendations,
            "pickup_rec": pickup_rec,
            "warnings": warnings,
        }

    except Exception as e:
        st.error(f"Analysis failed: {e}")


# ==========================================================
# 7. RUN BUTTON
# ==========================================================
if st.button("Analyze My Tone", use_container_width=True):
    if pre_analysis_checks(ref_audio, user_audio, sr_ref, sr_user):
        with st.spinner("Analyzing tone..."):
            run_analysis()
            st.success("Try adjusting your amp and **run again** to refine your tone!")

st.markdown("### 💬 Feedback")
st.radio(
    "Did this help you get closer to your tone?",
    ["Yes", "Somewhat", "No"],
    key="feedback_rating"
)
feedback = st.text_area("What felt off?")

GOOGLE_SCRIPT_URL = "https://script.google.com/macros/s/AKfycby9hzLl1xlnLjuq9Ry_gJKWPq9lmD-TJgvDNUu8gI3Tws3xGbaY0fvDJQan8ttjCBU/exec"

if st.button("Submit Feedback"):
    payload = {
        "rating": st.session_state.get("feedback_rating"),
        "feedback": feedback
    }

    try:
        response = requests.post(GOOGLE_SCRIPT_URL, json=payload)
        if response.status_code == 200:
            st.success("Thanks! This helps improve the tool 🙏")
        else:
            st.error("Failed to send feedback.")
    except Exception as e:
        st.error(f"Error sending feedback: {e}")

st.caption('Coming soon: pedal detection & effects analysis...')
