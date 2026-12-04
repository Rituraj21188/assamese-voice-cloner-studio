import argparse
import importlib.util
import os
import random
import re
import sys
import tempfile
import time
import uuid

import gradio as gr
import gradio_client.utils as _gc_utils
import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import login, snapshot_download
from pydub import AudioSegment, effects, silence
from safetensors.torch import load_file as load_safetensors
from transformers import AutoConfig, PreTrainedModel, Wav2Vec2ForCTC, Wav2Vec2Processor

# Patch gradio_client schema helper for newer Python/Pydantic/Gradio combinations
_orig_json_schema_to_python_type = _gc_utils._json_schema_to_python_type


def _patched_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any" if schema else "None"
    return _orig_json_schema_to_python_type(schema, defs)


_gc_utils._json_schema_to_python_type = _patched_json_schema_to_python_type

try:
    import noisereduce as nr
    HAS_NOISEREDUCE = True
except ImportError:
    HAS_NOISEREDUCE = False

IS_HF_SPACE = bool(os.environ.get("SPACE_ID"))
if IS_HF_SPACE:
    try:
        import spaces
    except ImportError:
        spaces = None
else:
    spaces = None


def gpu_decorator(duration=90):
    if spaces is not None and IS_HF_SPACE:
        return spaces.GPU(duration=duration)
    return lambda fn: fn


# Patch torchaudio.load to use soundfile and avoid torchcodec errors
def _safe_load(filepath, *args, **kwargs):
    data, sr = sf.read(str(filepath), dtype="float32")
    t = torch.from_numpy(data)
    return (t.unsqueeze(0) if t.ndim == 1 else t.T), sr


torchaudio.load = _safe_load

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("INDICF5_MODEL_DIR", os.path.join(BASE_DIR, "checkpoints", "indicf5"))
OUT_DIR = os.environ.get("VO_OUT_DIR", "/tmp/assamese_tts_outputs")
VOICE_BANK_PERSIST_DIR = os.environ.get("VO_BANK_DIR", "")
ASR_MODEL_ID = os.environ.get("ASSAMESE_ASR_MODEL", "manandey/wav2vec2-large-xlsr-assamese")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN:
    try:
        login(token=HF_TOKEN)
    except Exception as exc:
        print(f"Warning: HF login skipped ({exc})")

AUDIO_DIR = "/data" if os.path.isdir("/data") else os.path.join(BASE_DIR, "preset_audio")
if not os.path.isdir("/data") and HF_TOKEN and os.environ.get("USE_HF_BUCKETS") == "1":
    try:
        from huggingface_hub import sync_bucket

        os.makedirs(AUDIO_DIR, exist_ok=True)
        sync_bucket("hf://buckets/rituraj2188/assamese-voice-studio-storage", AUDIO_DIR, token=HF_TOKEN)
    except Exception as exc:
        print(f"Optional preset bucket sync skipped: {exc}")

STYLES = ["Conversational", "Information / News", "Storytelling", "Persuasive"]

# Phonetically rich Assamese reading sentences covering all Assamese vowels (অ, আ, ই, ঈ, উ, ঊ, ঋ, এ, ঐ, ও, ঔ),
# distinctive consonants (ৰ, ৱ, ড়, ঢ়, ঁ, ং), and high-value conjuncts (ক্ষ, জ্ঞ, প্ৰ, ব্ৰ, শ্ৰ, স্ত, স্ব, দ্ধ, ত্থ).
STYLE_SCRIPTS = {
    "Conversational": (
        "হেল্ল’, ক’ত আছা এতিয়া? আজি ৰাতিপুৱাৰে পৰা বৰষুণ দি থকা বাবে মই ঘৰতে বহি আছোঁ; "
        "তুমি আহোঁতে অলপ গৰম চাহ আৰু মিঠা কঁঠাল লৈ আহিবা নেকি? সন্ধিয়া ছয় বজাত আমি নৈৰ পাৰলৈ ফুৰিবলৈ ওলাম।"
    ),
    "Information / News": (
        "নমস্কাৰ, আজিৰ বিশেষ বাতৰিলৈ স্বাগতম। চৰকাৰী তথ্য অনুসৰি, অহা মাহৰ পৰা অসমৰ ঐতিহাসিক ব্ৰহ্মপুত্ৰ উপত্যকাত "
        "নতুন সৌৰশক্তি প্ৰকল্প আৰম্ভ হ’ব। কৃষি, শিক্ষা আৰু স্বাস্থ্য খণ্ডৰ উন্নয়নৰ বাবে ই এক গুৰুত্বপূৰ্ণ পদক্ষেপ বুলি বিশেষজ্ঞসকলে উল্লেখ কৰিছে।"
    ),
    "Storytelling": (
        "দূৰণিৰ সেউজীয়া পাহাৰৰ আঁৰত যেতিয়া পুৱাৰ কোমল বেলিটি ওলাই আহিল, তেতিয়া কুঁৱলীৰে ঢকা গাওঁখনত এক অপূৰ্ব নীৰৱতা বিৰাজ কৰিছিল। "
        "বুঢ়া গছজোপাৰ তলত বহি থকা বৃদ্ধ শিল্পীজনে ধীৰে ধীৰে নিজৰ বাঁহীত এটি পুৰণি সুৰ তুলি ধৰিলে।"
    ),
    "Persuasive": (
        "সময় কাৰো বাবে ৰৈ নাথাকে—সঠিক সুযোগটো আজি আপোনাৰ হাতৰ মুঠিত! ভয় আৰু দ্বিধা এৰি, স্পষ্ট উচ্চাৰণ আৰু "
        "আত্মবিশ্বাসেৰে নিজৰ সপোন পূৰণ কৰিবলৈ এতিয়াই আগবাঢ়ক। মনত ৰাখিব, আপোনাৰ একোটাহঁত দৃঢ় খোজই ভৱিষ্যতৰ নতুন পথ মুকলি কৰিব!"
    ),
}

BUILTIN_PRESETS = {
    "Preset: Storytelling / Documentary": {
        "filename": "storytelling.mp3",
        "transcript": STYLE_SCRIPTS["Storytelling"],
    },
    "Preset: News Anchor / Formal": {
        "filename": "news_anchor.mp3",
        "transcript": STYLE_SCRIPTS["Information / News"],
    },
    "Preset: Conversational / Ad Style": {
        "filename": "conversational.mp3",
        "transcript": STYLE_SCRIPTS["Conversational"],
    },
    "Preset: Casual Dialogue / Phone Call": {
        "filename": "phone_call.mp3",
        "transcript": "হেল্ল’, মই কৈছোঁ। শুনা, মেকানিকজনে এতিয়াই ফোন কৰিছিল। আজি দুপৰীয়া বাৰ বজাৰ পিছত ফ্ৰীজটো চাবলৈ আহিব বুলি কৈছে।",
    },
    "Preset: Cloned Reference Sample": {
        "filename": "reference_voice.wav",
        "transcript": STYLE_SCRIPTS["Persuasive"],
    },
}

SCRIPT_EXAMPLES = [
    ["অসমৰ ইতিহাসত, আহোম ৰাজবংশৰ অৱদান অতুলনীয়। চাওলুং চুকাফাই স্থাপন কৰা বৰ অসমৰ ভেটি, আজিও আমাৰ বাবে গৌৰৱৰ প্ৰতীক।"],
    ["নমস্কাৰ! আজিৰ বিশেষ অনুষ্ঠানত আমি অসমৰ চহকী সংস্কৃতি, ব্ৰহ্মপুত্ৰৰ পাৰৰ জীৱন আৰু আমাৰ গৌৰৱময় ঐতিহ্যৰ বিষয়ে আলোচনা কৰিম।"],
    ["ৰাতিপুৱাৰ কোমল ৰ’দত চাহ বাগিচাবোৰ জিলিকি উঠিছিল। চৰাইৰ সুমধুৰ কলৰৱে সমগ্ৰ পৰিৱেশটো মনমোহা কৰি তুলিছিল।"],
]

QUALITY_PRESETS = {
    "Studio Balanced (Recommended)": {
        "speed": 0.88,
        "nfe_step": 36,
        "cfg_strength": 2.0,
        "sway_sampling_coef": -1.0,
        "cross_fade_duration": 0.15,
        "interval_silence": 220,
    },
    "Ultra Clear Diction": {
        "speed": 0.84,
        "nfe_step": 48,
        "cfg_strength": 2.2,
        "sway_sampling_coef": -1.0,
        "cross_fade_duration": 0.15,
        "interval_silence": 250,
    },
    "Natural Fast Pace": {
        "speed": 0.96,
        "nfe_step": 32,
        "cfg_strength": 1.8,
        "sway_sampling_coef": -1.0,
        "cross_fade_duration": 0.12,
        "interval_silence": 180,
    },
}

indicf5_model = None
asr_processor = None
asr_model = None


def _discover_available_presets():
    found = {}
    if not os.path.isdir(AUDIO_DIR):
        return found
    for label, info in BUILTIN_PRESETS.items():
        for root, _, files in os.walk(AUDIO_DIR):
            if info["filename"] in files:
                found[label] = {
                    "path": os.path.join(root, info["filename"]),
                    "transcript": info["transcript"],
                }
                break
    return found


def _resolve_model_dir():
    global MODEL_DIR
    if os.path.exists(os.path.join(MODEL_DIR, "config.json")) and (
        os.path.exists(os.path.join(MODEL_DIR, "model.safetensors"))
        or os.path.exists(os.path.join(MODEL_DIR, "pytorch_model.bin"))
    ):
        return MODEL_DIR

    for root, _, files in os.walk(MODEL_DIR):
        if "config.json" in files and ("model.safetensors" in files or "pytorch_model.bin" in files):
            MODEL_DIR = root
            return MODEL_DIR

    if HF_TOKEN and os.environ.get("INDICF5_BUCKET"):
        from huggingface_hub import sync_bucket

        print(f"Syncing IndicF5 from bucket {os.environ['INDICF5_BUCKET']}...")
        sync_bucket(os.environ["INDICF5_BUCKET"], MODEL_DIR, token=HF_TOKEN)
    else:
        repo_id = os.environ.get("INDICF5_REPO")
        if not repo_id:
            repo_id = "ai4bharat/IndicF5" if HF_TOKEN else "rsolanki1822/IndicF5-mirror"
        print(f"Downloading IndicF5 weights from {repo_id} -> {MODEL_DIR}...")
        try:
            snapshot_download(repo_id=repo_id, local_dir=MODEL_DIR, token=HF_TOKEN or False)
        except Exception:
            if repo_id != "rsolanki1822/IndicF5-mirror":
                print("Falling back to public mirror rsolanki1822/IndicF5-mirror...")
                snapshot_download(repo_id="rsolanki1822/IndicF5-mirror", local_dir=MODEL_DIR, token=False)
            else:
                raise

    for root, _, files in os.walk(MODEL_DIR):
        if "config.json" in files:
            MODEL_DIR = root
            break
    return MODEL_DIR


def _patch_indicf5_model_py(model_dir):
    model_py_path = os.path.join(model_dir, "model.py")
    if not os.path.exists(model_py_path):
        raise FileNotFoundError(f"Missing model.py inside {model_dir}")
    with open(model_py_path, "r", encoding="utf-8") as f:
        code = f.read()

    updated = code
    if "hf_hub_download(config.name_or_path, filename=" in updated:
        updated = "import os\n" + updated.replace(
            "hf_hub_download(config.name_or_path, filename=",
            "os.path.join(config.name_or_path, ",
        )
    updated = updated.replace("torch.compile(", "(")
    if updated != code:
        with open(model_py_path, "w", encoding="utf-8") as f:
            f.write(updated)
    return model_py_path


def _load_remapped_state_dict(model, state_dict):
    """
    IndicF5 checkpoints were saved from torch.compile-wrapped submodules, so keys carry
    '._orig_mod.' (e.g., ema_model._orig_mod.transformer...). Strip that prefix when
    matching against the uncompiled model so all 447 tensors actually load.
    """
    model_keys = set(model.state_dict().keys())
    remapped = {}
    for k, v in state_dict.items():
        if k in model_keys:
            remapped[k] = v
        else:
            k_clean = k.replace("._orig_mod.", ".")
            if k_clean in model_keys:
                remapped[k_clean] = v
            else:
                remapped[k] = v

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    matched = len(remapped) - len(unexpected)
    print(f"IndicF5 weights loaded: matched={matched}/{len(model_keys)}, missing={len(missing)}, unexpected={len(unexpected)}")
    if matched < 200:
        raise RuntimeError(
            f"IndicF5 checkpoint weight mismatch! Only matched {matched} tensors. "
            f"Sample missing={missing[:4]}, unexpected={unexpected[:4]}"
        )


def get_model():
    global indicf5_model
    if indicf5_model is not None:
        return indicf5_model

    model_dir = _resolve_model_dir()
    model_py_path = _patch_indicf5_model_py(model_dir)

    print(f"Loading IndicF5 from {model_dir}...")
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    config._name_or_path = model_dir

    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    spec = importlib.util.spec_from_file_location("indicf5_custom_model", model_py_path)
    indicf5_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(indicf5_mod)

    model_cls = next(
        obj for obj in vars(indicf5_mod).values()
        if isinstance(obj, type) and issubclass(obj, PreTrainedModel) and obj is not PreTrainedModel
    )

    with torch.device("cpu"):
        model = model_cls(config)

    safetensors_path = os.path.join(model_dir, "model.safetensors")
    bin_path = os.path.join(model_dir, "pytorch_model.bin")
    if os.path.exists(safetensors_path):
        state_dict = load_safetensors(safetensors_path, device="cpu")
        _load_remapped_state_dict(model, state_dict)
    elif os.path.exists(bin_path):
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        _load_remapped_state_dict(model, state_dict)
    else:
        raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found in {model_dir}")

    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    if hasattr(model, "vocoder"):
        model.vocoder = model.vocoder.to(device)
    if hasattr(model, "ema_model"):
        model.ema_model = model.ema_model.to(device)

    indicf5_model = model
    print(f"IndicF5 ready on {device}!")
    return indicf5_model


def _audiosegment_to_float(seg: AudioSegment) -> np.ndarray:
    samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
    peak = float(1 << (8 * seg.sample_width - 1))
    return samples / peak


def _float_to_audiosegment(arr: np.ndarray, sample_rate: int = 24000) -> AudioSegment:
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    return AudioSegment(
        pcm.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=1,
    )


def _normalize_rms_with_peak_ceiling(
    audio: AudioSegment, target_dbfs: float = -18.0, peak_ceiling_db: float = -1.0
) -> AudioSegment:
    if audio.dBFS == float("-inf"):
        return audio
    gain = target_dbfs - audio.dBFS
    max_safe_gain = peak_ceiling_db - audio.max_dBFS
    return audio.apply_gain(min(gain, max_safe_gain))


def _trim_edge_silence(audio: AudioSegment, thresh_db: float = -42.0, pad_ms: int = 100) -> AudioSegment:
    lead = silence.detect_leading_silence(audio, silence_threshold=thresh_db, chunk_size=10)
    trail = silence.detect_leading_silence(audio.reverse(), silence_threshold=thresh_db, chunk_size=10)
    start = max(0, lead - pad_ms)
    end = max(start + 1000, len(audio) - max(0, trail - pad_ms))
    return audio[start:end]


def _select_clean_window(audio: AudioSegment, target_ms: int = 12000) -> AudioSegment:
    """Selects a boundary-aligned ~12s clean window (ideal length for IndicF5 duration modeling)."""
    if len(audio) <= target_ms:
        return audio

    nonsilent = silence.detect_nonsilent(audio, min_silence_len=220, silence_thresh=-38)
    if not nonsilent:
        return audio[:target_ms]

    candidates = []
    seen_starts = set()
    for seg_start, _ in nonsilent:
        win_start = max(0, seg_start - 70)
        if win_start in seen_starts:
            continue
        seen_starts.add(win_start)
        max_end = min(len(audio), win_start + target_ms)
        if max_end - win_start < 4500:
            continue

        best_end = max_end
        for _, s_end in nonsilent:
            if win_start + 4500 <= s_end + 80 <= max_end:
                best_end = s_end + 80

        window = audio[win_start:best_end]
        active_ms = sum(
            max(0, min(s_end, best_end) - max(s_start, win_start))
            for s_start, s_end in nonsilent
        )
        speech_ratio = active_ms / max(1, len(window))
        clip_penalty = 20.0 if window.max_dBFS > -0.3 else 0.0
        rms_score = window.dBFS if window.dBFS != float("-inf") else -80.0
        score = speech_ratio * 25.0 + (rms_score * 0.25) - clip_penalty
        candidates.append((score, window))

    if not candidates:
        return audio[:target_ms]

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def prepare_reference_audio(
    src_path: str,
    dst_path: str,
    trim_mode: str = "Smart 12s Clean Window",
    apply_denoise: bool = False,
    min_sec: int = 3,
    target_ms: int = 12000,
):
    """Preprocesses Assamese reference audio while preserving natural rhythm and cadence."""
    audio = AudioSegment.from_file(src_path).set_channels(1).set_frame_rate(24000)
    orig_sec = len(audio) / 1000.0
    if orig_sec < min_sec:
        raise gr.Error(
            f"Recording is {orig_sec:.1f}s — please provide at least {min_sec}s (6-14s of clear Assamese speech recommended)."
        )

    audio = effects.high_pass_filter(audio, 75)

    if apply_denoise and HAS_NOISEREDUCE:
        samples = _audiosegment_to_float(audio)
        cleaned = nr.reduce_noise(y=samples, sr=24000, prop_decrease=0.72, stationary=False)
        audio = _float_to_audiosegment(cleaned, sample_rate=24000)

    audio = _trim_edge_silence(audio, thresh_db=-42.0, pad_ms=100)

    if len(audio) > target_ms:
        if trim_mode == "First 12s (Natural Start)":
            audio = audio[:target_ms]
        else:
            audio = _select_clean_window(audio, target_ms=target_ms)

    audio = _normalize_rms_with_peak_ceiling(audio, target_dbfs=-18.0, peak_ceiling_db=-1.0)
    audio = audio.fade_in(15).fade_out(15)
    audio.export(dst_path, format="wav")
    return dst_path, round(orig_sec, 1), round(len(audio) / 1000.0, 1), round(audio.dBFS, 1)


def live_clean_preview(audio_path, trim_mode, apply_denoise):
    """Runs immediately on upload/recording so the user can inspect the cleaned audio clip right away."""
    if not audio_path:
        return None, "*Upload or record an audio clip to preview its cleaned reference.*"
    preview_wav = os.path.join(OUT_DIR, f"preview_{uuid.uuid4().hex[:8]}.wav")
    _, orig_dur, clean_dur, dbfs = prepare_reference_audio(
        audio_path, preview_wav, trim_mode=trim_mode, apply_denoise=apply_denoise
    )
    denoise_note = " + denoised" if (apply_denoise and HAS_NOISEREDUCE) else ""
    info = f"**Cleaned preview ready:** {orig_dur}s -> {clean_dur}s @ {dbfs} dBFS{denoise_note}"
    return preview_wav, info


def _get_assamese_asr():
    global asr_processor, asr_model
    if asr_processor is None or asr_model is None:
        print(f"Loading Assamese ASR model ({ASR_MODEL_ID})...")
        asr_processor = Wav2Vec2Processor.from_pretrained(ASR_MODEL_ID)
        asr_model = Wav2Vec2ForCTC.from_pretrained(ASR_MODEL_ID)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        asr_model = asr_model.to(device).eval()
    return asr_processor, asr_model


@gpu_decorator(duration=60)
def transcribe_assamese_audio(audio_path: str, trim_mode: str = "Smart 12s Clean Window", apply_denoise: bool = False) -> str:
    """Transcribes Assamese speech directly into native Assamese Unicode script (অসমীয়া লিপি)."""
    if not audio_path:
        raise gr.Error("Upload or record an Assamese audio clip first before auto-transcribing.")

    # Transcribe the exact cleaned window that IndicF5 will receive so text & audio align 1:1
    clean_wav = os.path.join(OUT_DIR, f"asr_in_{uuid.uuid4().hex[:8]}.wav")
    prepare_reference_audio(audio_path, clean_wav, trim_mode=trim_mode, apply_denoise=apply_denoise)

    speech, sr = sf.read(clean_wav, dtype="float32")
    if speech.ndim > 1:
        speech = np.mean(speech, axis=-1)
    if sr != 16000:
        speech = librosa.resample(speech, orig_sr=sr, target_sr=16000)

    processor, model = _get_assamese_asr()
    device = next(model.parameters()).device

    inputs = processor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(inputs.input_values.to(device)).logits
    pred_ids = torch.argmax(logits, dim=-1)
    text = processor.batch_decode(pred_ids)[0].strip()

    if not text or not re.search(r"[\u0980-\u09FF]", text):
        raise gr.Error(
            "Could not detect clear Assamese speech in this clip. Listen to 'Cleaned Reference' and type the Assamese text manually."
        )
    return text


def master_output_audio(audio_arr: np.ndarray, wav_path: str, mp3_path: str, polish: bool = True):
    arr = np.array(audio_arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1)
    # Guard against NaN/Inf or out-of-range float outputs
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        arr = arr / peak
    if polish:
        seg = _float_to_audiosegment(arr, sample_rate=24000)
        seg = effects.high_pass_filter(seg, 70)
        seg = _normalize_rms_with_peak_ceiling(seg, target_dbfs=-16.0, peak_ceiling_db=-1.0)
        seg.export(wav_path, format="wav")
        seg.export(mp3_path, format="mp3", bitrate="256k")
    else:
        sf.write(wav_path, np.clip(arr, -1.0, 1.0), samplerate=24000)
        AudioSegment.from_wav(wav_path).export(mp3_path, format="mp3", bitrate="256k")


def _split_assamese_sentences(text: str, max_chars: int = 180):
    parts = [p.strip() for p in re.split(r"(?<=[।?!।\.\n])\s*", text.strip()) if p.strip()]
    if not parts:
        return [text.strip()]
    chunks = []
    cur = ""
    for part in parts:
        if cur and len(cur) + len(part) + 1 > max_chars:
            chunks.append(cur)
            cur = part
        else:
            cur = f"{cur} {part}".strip() if cur else part
    if cur:
        chunks.append(cur)
    return chunks


def _infer_indicf5_native(
    model,
    gen_text: str,
    ref_audio_path: str,
    ref_text: str,
    speed: float,
    nfe_step: int,
    cfg_strength: float,
    sway_sampling_coef: float,
    cross_fade_duration: float,
    interval_silence_ms: int,
):
    from f5_tts.infer.utils_infer import infer_process

    device = next(model.ema_model.parameters()).device
    ref_text_clean = ref_text.strip()
    if ref_text_clean and not ref_text_clean.endswith((" ", "\n")):
        if not ref_text_clean.endswith((".", "।", "?", "!")):
            ref_text_clean += "।"
        ref_text_clean += " "

    sentences = _split_assamese_sentences(gen_text, max_chars=180)
    waves = []
    silence_pad = np.zeros(int(24000 * max(0, interval_silence_ms) / 1000.0), dtype=np.float32)

    for idx, chunk in enumerate(sentences):
        wav, sr, _ = infer_process(
            ref_audio_path,
            ref_text_clean,
            chunk,
            model.ema_model,
            model.vocoder,
            mel_spec_type="vocos",
            cross_fade_duration=float(cross_fade_duration),
            nfe_step=int(nfe_step),
            cfg_strength=float(cfg_strength),
            sway_sampling_coef=float(sway_sampling_coef),
            speed=float(speed),
            device=device,
        )
        wav_arr = np.array(wav, dtype=np.float32)
        if wav_arr.dtype == np.int16:
            wav_arr = wav_arr.astype(np.float32) / 32768.0
        waves.append(wav_arr)
        if idx < len(sentences) - 1 and len(silence_pad) > 0:
            waves.append(silence_pad)

    return np.concatenate(waves, axis=0)


def save_user_voice_bank(
    instant_audio,
    instant_transcript,
    conv_audio,
    conv_transcript,
    info_audio,
    info_transcript,
    story_audio,
    story_transcript,
    pers_audio,
    pers_transcript,
    trim_mode,
    apply_denoise,
    voice_bank,
):
    voice_bank = dict(voice_bank or {})
    if VOICE_BANK_PERSIST_DIR:
        session_dir = VOICE_BANK_PERSIST_DIR
        os.makedirs(session_dir, exist_ok=True)
    else:
        session_dir = voice_bank.get("_dir") or tempfile.mkdtemp(prefix="as_voice_")
    voice_bank["_dir"] = session_dir

    entries = [
        ("Instant Custom Voice", instant_audio, instant_transcript),
        ("Conversational", conv_audio, conv_transcript),
        ("Information / News", info_audio, info_transcript),
        ("Storytelling", story_audio, story_transcript),
        ("Persuasive", pers_audio, pers_transcript),
    ]

    loaded = []
    previews = {}
    for label, path, transcript in entries:
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        out_wav = os.path.join(session_dir, f"{slug}.wav")
        out_txt = os.path.join(session_dir, f"{slug}.txt")
        if path:
            clean_transcript = (transcript or "").strip()
            if not clean_transcript:
                clean_transcript = transcribe_assamese_audio(path, trim_mode=trim_mode, apply_denoise=apply_denoise)
            _, orig_dur, clean_dur, _ = prepare_reference_audio(
                path,
                out_wav,
                trim_mode=trim_mode,
                apply_denoise=apply_denoise,
            )
            with open(out_txt, "w", encoding="utf-8") as f:
                f.write(clean_transcript)
            voice_bank[label] = {"wav": out_wav, "transcript": clean_transcript}
            previews[label] = out_wav
            loaded.append(f"{label} ({orig_dur}s -> {clean_dur}s)")
        elif label in voice_bank and os.path.exists(voice_bank[label]["wav"]):
            if transcript and transcript.strip():
                voice_bank[label]["transcript"] = transcript.strip()
                with open(out_txt, "w", encoding="utf-8") as f:
                    f.write(voice_bank[label]["transcript"])
            previews[label] = voice_bank[label]["wav"]
            loaded.append(f"{label} (kept)")
        elif os.path.exists(out_wav) and os.path.exists(out_txt):
            with open(out_txt, "r", encoding="utf-8") as f:
                saved_txt = f.read().strip()
            voice_bank[label] = {"wav": out_wav, "transcript": saved_txt}
            previews[label] = out_wav
            loaded.append(f"{label} (restored)")
        else:
            previews[label] = None

    preset_voices = _discover_available_presets()
    available = [k for k in ["Instant Custom Voice"] + STYLES if k in voice_bank] + list(preset_voices.keys())
    if not available:
        raise gr.Error("Upload or record at least one Assamese voice sample first.")

    denoise_note = " + noise reduction" if (apply_denoise and HAS_NOISEREDUCE) else ""
    status = f"**Locked ({trim_mode}{denoise_note}):** " + (", ".join(loaded) if loaded else "Using built-in presets")
    return (
        voice_bank,
        status,
        gr.update(choices=available, value=available[0]),
        previews["Instant Custom Voice"],
        previews["Conversational"],
        previews["Information / News"],
        previews["Storytelling"],
        previews["Persuasive"],
    )


def restore_persisted_bank():
    preset_voices = _discover_available_presets()
    default_choices = list(preset_voices.keys())
    if not VOICE_BANK_PERSIST_DIR or not os.path.isdir(VOICE_BANK_PERSIST_DIR):
        status = "*Ready — upload/record your Assamese voice below (or use a preset).*" if default_choices else "*No voice samples locked yet.*"
        val = default_choices[0] if default_choices else None
        return {}, status, gr.update(choices=default_choices, value=val), None, None, None, None, None

    bank = {"_dir": VOICE_BANK_PERSIST_DIR}
    previews = {}
    restored = []
    for label in ["Instant Custom Voice"] + STYLES:
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        w = os.path.join(VOICE_BANK_PERSIST_DIR, f"{slug}.wav")
        t = os.path.join(VOICE_BANK_PERSIST_DIR, f"{slug}.txt")
        if os.path.exists(w) and os.path.exists(t):
            with open(t, "r", encoding="utf-8") as f:
                txt = f.read().strip()
            bank[label] = {"wav": w, "transcript": txt}
            previews[label] = w
            restored.append(label)
        else:
            previews[label] = None

    choices = restored + default_choices
    if not restored:
        val = default_choices[0] if default_choices else None
        return bank, "*No saved Assamese voice bank in Drive yet.*", gr.update(choices=choices, value=val), None, None, None, None, None
    return (
        bank,
        "**Restored from Drive:** " + ", ".join(restored),
        gr.update(choices=choices, value=choices[0]),
        previews["Instant Custom Voice"],
        previews["Conversational"],
        previews["Information / News"],
        previews["Storytelling"],
        previews["Persuasive"],
    )


def apply_quality_preset(preset_name):
    p = QUALITY_PRESETS[preset_name]
    return (
        p["speed"],
        p["nfe_step"],
        p["cfg_strength"],
        p["sway_sampling_coef"],
        p["cross_fade_duration"],
        p["interval_silence"],
    )


@gpu_decorator(duration=90)
def generate_voiceover(
    script_text,
    selected_voice,
    speed_factor,
    nfe_step,
    cfg_strength,
    sway_sampling_coef,
    cross_fade_duration,
    interval_silence,
    num_takes,
    polish_output,
    custom_name,
    voice_bank,
):
    if not script_text or not script_text.strip():
        raise gr.Error("Please enter an Assamese script to synthesize.")

    presets = _discover_available_presets()
    if voice_bank and selected_voice in voice_bank:
        ref_wav = voice_bank[selected_voice]["wav"]
        ref_txt = voice_bank[selected_voice]["transcript"]
    elif selected_voice in presets:
        raw_path = presets[selected_voice]["path"]
        ref_wav = os.path.join("/tmp", f"clean_preset_{uuid.uuid4().hex[:6]}.wav")
        prepare_reference_audio(raw_path, ref_wav, trim_mode="Smart 12s Clean Window", apply_denoise=False)
        ref_txt = presets[selected_voice]["transcript"]
    else:
        raise gr.Error("First upload or record your Assamese voice sample in Step 1 and click 'Lock & Clean Voice Styles'.")

    model = get_model()
    takes = int(num_takes)
    out_wavs = []
    out_files = []

    for i in range(takes):
        seed = random.randint(1000, 999999)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        audio_arr = _infer_indicf5_native(
            model=model,
            gen_text=script_text.strip(),
            ref_audio_path=ref_wav,
            ref_text=ref_txt,
            speed=float(speed_factor),
            nfe_step=int(nfe_step),
            cfg_strength=float(cfg_strength),
            sway_sampling_coef=float(sway_sampling_coef),
            cross_fade_duration=float(cross_fade_duration),
            interval_silence_ms=int(interval_silence),
        )

        uid = f"{int(time.time())}_{i + 1}_{uuid.uuid4().hex[:5]}"
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", custom_name.strip().replace(".wav", "")) if custom_name else ""
        base_name = f"{stem}_{i + 1}" if (stem and takes > 1) else (stem or f"assamese_vo_{uid}")
        wav_out = os.path.join(OUT_DIR, f"{base_name}.wav")
        mp3_out = os.path.join(OUT_DIR, f"{base_name}.mp3")
        master_output_audio(audio_arr, wav_out, mp3_out, polish=bool(polish_output))
        out_wavs.append(wav_out)
        out_files.extend([wav_out, mp3_out])

    take1 = out_wavs[0]
    take2 = out_wavs[1] if len(out_wavs) > 1 else None
    take3 = out_wavs[2] if len(out_wavs) > 2 else None
    return (
        take1,
        gr.update(value=take2, visible=len(out_wavs) > 1),
        gr.update(value=take3, visible=len(out_wavs) > 2),
        out_files,
    )


def build_app():
    available_presets = list(_discover_available_presets().keys())

    with gr.Blocks(title="Assamese Voice Cloner Studio", theme=gr.themes.Soft()) as app:
        voice_bank_state = gr.State({})

        gr.Markdown("## Assamese AI Instant Voice Cloning Studio")
        gr.Markdown(
            "Upload or record your own **Assamese voice sample (6–14s)** to clone your voice instantly using **IndicF5**. "
            "Your sample is automatically cleaned and previewed so you can verify clarity before generating."
        )

        with gr.Accordion("Step 1: Instant Voice Cloner (Upload or Record Your Assamese Voice)", open=True):
            with gr.Row():
                trim_mode = gr.Radio(
                    choices=["Smart 12s Clean Window", "First 12s (Natural Start)"],
                    value="Smart 12s Clean Window",
                    label="Reference Clip Extraction Mode",
                )
                apply_denoise = gr.Checkbox(
                    value=False,
                    label=f"Apply Light Room Noise Reduction ({'available' if HAS_NOISEREDUCE else 'install noisereduce'})",
                )

            with gr.Tabs():
                with gr.Tab("Instant Voice Cloner (Quick 1-Clip Upload / Mic)"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            instant_in = gr.Audio(
                                sources=["upload", "microphone"],
                                type="filepath",
                                label="Upload or Record Any Assamese Voice Clip (6–14s)",
                            )
                            instant_clean = gr.Audio(
                                type="filepath",
                                label="Cleaned Reference (Live Model Input Preview)",
                                interactive=False,
                            )
                            instant_clean_info = gr.Markdown("*Upload or record an audio clip to preview its cleaned reference.*")
                        with gr.Column(scale=1):
                            instant_transcript = gr.Textbox(
                                label="Exact Assamese Transcript Spoken in Your Clip (অসমীয়া)",
                                info="Auto-transcribes into native Assamese script using wav2vec2-large-xlsr-assamese, or edit/type manually.",
                                lines=4,
                                placeholder="আপোনাৰ অডিঅ’ ক্লিপত কোৱা অসমীয়া বাক্যটো ইয়াত লিখক...",
                            )
                            transcribe_btn = gr.Button("Auto-Transcribe Clip (Assamese ASR)", variant="secondary")

                with gr.Tab("Multi-Style Voice Bank (4 Vowel-Rich Assamese Styles)"):
                    gr.Markdown(
                        "Read each **phonetically rich Assamese sentence** below—crafted to cover all Assamese vowels, `ৰ`/`ৱ`, "
                        "`ঁ`, and key conjuncts (`ক্ষ`, `জ্ঞ`, `প্ৰ`, `ব্ৰ`, `ঋ`) for maximum cloning clarity."
                    )
                    with gr.Row():
                        with gr.Group():
                            gr.Markdown(f"**1. Conversational**\n> {STYLE_SCRIPTS['Conversational']}")
                            conv_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload / Record Conversational")
                            conv_transcript = gr.Textbox(label="Transcript", value=STYLE_SCRIPTS["Conversational"], lines=2)
                            conv_clean = gr.Audio(type="filepath", label="Cleaned Reference (Live Preview)", interactive=False)
                            conv_info = gr.Markdown("")
                        with gr.Group():
                            gr.Markdown(f"**2. Information / News**\n> {STYLE_SCRIPTS['Information / News']}")
                            info_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload / Record Information / News")
                            info_transcript = gr.Textbox(label="Transcript", value=STYLE_SCRIPTS["Information / News"], lines=2)
                            info_clean = gr.Audio(type="filepath", label="Cleaned Reference (Live Preview)", interactive=False)
                            info_info = gr.Markdown("")
                    with gr.Row():
                        with gr.Group():
                            gr.Markdown(f"**3. Storytelling**\n> {STYLE_SCRIPTS['Storytelling']}")
                            story_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload / Record Storytelling")
                            story_transcript = gr.Textbox(label="Transcript", value=STYLE_SCRIPTS["Storytelling"], lines=2)
                            story_clean = gr.Audio(type="filepath", label="Cleaned Reference (Live Preview)", interactive=False)
                            story_info = gr.Markdown("")
                        with gr.Group():
                            gr.Markdown(f"**4. Persuasive**\n> {STYLE_SCRIPTS['Persuasive']}")
                            pers_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload / Record Persuasive")
                            pers_transcript = gr.Textbox(label="Transcript", value=STYLE_SCRIPTS["Persuasive"], lines=2)
                            pers_clean = gr.Audio(type="filepath", label="Cleaned Reference (Live Preview)", interactive=False)
                            pers_info = gr.Markdown("")

            with gr.Row():
                save_btn = gr.Button("Lock & Clean Voice Styles", variant="secondary")
                restore_btn = gr.Button("Restore Saved Voice Bank (Drive)", visible=bool(VOICE_BANK_PERSIST_DIR))
            bank_status = gr.Markdown("*No voice samples locked yet.*")

        gr.Markdown("### Step 2: Generate Assamese Voiceover")
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Row():
                    voice_pick = gr.Dropdown(
                        choices=available_presets,
                        value=available_presets[0] if available_presets else None,
                        label="Selected Voice (From Step 1)",
                        scale=2,
                    )
                    name_box = gr.Textbox(
                        label="Output Filename (Optional)",
                        placeholder="e.g., assamese_intro",
                        scale=1,
                    )

                script_in = gr.Textbox(
                    label="Assamese Voiceover Script",
                    info="Use '।' for full stops and ',' for natural pauses.",
                    lines=6,
                    value=SCRIPT_EXAMPLES[0][0],
                )
                gr.Examples(examples=SCRIPT_EXAMPLES, inputs=[script_in], label="Sample Assamese Scripts")

                with gr.Accordion("Model Tuning, Speed & Multi-Take Options", open=False):
                    with gr.Row():
                        preset_pick = gr.Dropdown(
                            choices=list(QUALITY_PRESETS.keys()),
                            value="Studio Balanced (Recommended)",
                            label="Voiceover Tuning Preset",
                        )
                        speed_slider = gr.Slider(
                            0.75, 1.15, value=0.88, step=0.01,
                            label="Speaking Speed (0.85–0.90 Recommended)",
                        )
                        num_takes = gr.Slider(1, 3, value=1, step=1, label="Takes to Generate (A/B Compare)")
                    with gr.Row():
                        nfe_step = gr.Slider(16, 64, value=36, step=4, label="Diffusion Steps (higher = cleaner audio)")
                        cfg_strength = gr.Slider(1.0, 3.0, value=2.0, step=0.1, label="CFG Strength")
                        sway_coef = gr.Slider(-1.0, 1.0, value=-1.0, step=0.1, label="Sway Sampling Coef")
                    with gr.Row():
                        cross_fade = gr.Slider(0.05, 0.30, value=0.15, step=0.01, label="Cross-Fade Duration (s)")
                        interval_silence = gr.Slider(50, 600, value=220, step=10, label="Pause Between Sentences (ms)")
                        polish_output = gr.Checkbox(value=True, label="Master Output Audio (-16 dBFS + 70Hz filter)")

                gen_btn = gr.Button("Generate Assamese Voiceover", variant="primary")

            with gr.Column(scale=1):
                audio_out_1 = gr.Audio(label="Take 1 (Preview)", type="filepath")
                audio_out_2 = gr.Audio(label="Take 2 (Variation)", type="filepath", visible=False)
                audio_out_3 = gr.Audio(label="Take 3 (Variation)", type="filepath", visible=False)
                files_out = gr.File(label="Download WAV & 256kbps MP3", file_count="multiple")

        # Live clean preview immediately on upload/recording or preprocessing option change
        for src_audio, clean_audio, clean_lbl in [
            (instant_in, instant_clean, instant_clean_info),
            (conv_in, conv_clean, conv_info),
            (info_in, info_clean, info_info),
            (story_in, story_clean, story_info),
            (pers_in, pers_clean, pers_info),
        ]:
            src_audio.change(
                fn=live_clean_preview,
                inputs=[src_audio, trim_mode, apply_denoise],
                outputs=[clean_audio, clean_lbl],
            )
            trim_mode.change(
                fn=live_clean_preview,
                inputs=[src_audio, trim_mode, apply_denoise],
                outputs=[clean_audio, clean_lbl],
            )
            apply_denoise.change(
                fn=live_clean_preview,
                inputs=[src_audio, trim_mode, apply_denoise],
                outputs=[clean_audio, clean_lbl],
            )

        transcribe_btn.click(
            fn=transcribe_assamese_audio,
            inputs=[instant_in, trim_mode, apply_denoise],
            outputs=[instant_transcript],
        )
        save_btn.click(
            fn=save_user_voice_bank,
            inputs=[
                instant_in,
                instant_transcript,
                conv_in,
                conv_transcript,
                info_in,
                info_transcript,
                story_in,
                story_transcript,
                pers_in,
                pers_transcript,
                trim_mode,
                apply_denoise,
                voice_bank_state,
            ],
            outputs=[
                voice_bank_state,
                bank_status,
                voice_pick,
                instant_clean,
                conv_clean,
                info_clean,
                story_clean,
                pers_clean,
            ],
        )
        restore_btn.click(
            fn=restore_persisted_bank,
            inputs=[],
            outputs=[
                voice_bank_state,
                bank_status,
                voice_pick,
                instant_clean,
                conv_clean,
                info_clean,
                story_clean,
                pers_clean,
            ],
        )
        preset_pick.change(
            fn=apply_quality_preset,
            inputs=[preset_pick],
            outputs=[speed_slider, nfe_step, cfg_strength, sway_coef, cross_fade, interval_silence],
        )
        gen_btn.click(
            fn=generate_voiceover,
            inputs=[
                script_in,
                voice_pick,
                speed_slider,
                nfe_step,
                cfg_strength,
                sway_coef,
                cross_fade,
                interval_silence,
                num_takes,
                polish_output,
                name_box,
                voice_bank_state,
            ],
            outputs=[audio_out_1, audio_out_2, audio_out_3, files_out],
        )

        if VOICE_BANK_PERSIST_DIR:
            app.load(
                fn=restore_persisted_bank,
                inputs=[],
                outputs=[
                    voice_bank_state,
                    bank_status,
                    voice_pick,
                    instant_clean,
                    conv_clean,
                    info_clean,
                    story_clean,
                    pers_clean,
                ],
            )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", default=not IS_HF_SPACE)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    demo = build_app()
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        debug=not IS_HF_SPACE,
        show_error=True,
    )
