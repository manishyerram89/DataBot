# stt.py
import os, subprocess, tempfile
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

def _to_wav_16k_mono(src_path: str) -> str:
    """Convert input audio to 16kHz mono WAV via ffmpeg; returns temp path."""
    tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    cmd = [
        "ffmpeg", "-y", "-i", src_path,
        "-ac", "1", "-ar", "16000",    # mono, 16k
        "-vn",                         # no video
        tmp_wav
    ]
    # Run quietly but fail if ffmpeg missing
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {out.stderr.decode('utf-8', 'ignore')[:500]}")
    return tmp_wav

def transcribe(audio_path: Optional[str] = None, text_fallback: Optional[str] = None) -> str:
    """
    Robust STT: prefer given text; else convert audio to 16k mono WAV and transcribe with faster-whisper.
    """
    if text_fallback:
        return text_fallback

    if not audio_path:
        raise ValueError("Provide --audio file or --text command.")

    try:
        # 1) Convert to a clean WAV first
        wav_path = _to_wav_16k_mono(audio_path)
        if os.path.getsize(wav_path) < 2000:  # ~2KB => probably silent/invalid
            raise RuntimeError("Converted audio is too small; is the recording silent or corrupted?")

        # 2) Transcribe
        from faster_whisper import WhisperModel
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, info = model.transcribe(
            wav_path,
            beam_size=5,
            vad_filter=True,          # helps trim leading/trailing silence
            vad_parameters=dict(min_silence_duration_ms=500),
            language="en"             # set explicitly if you know it
        )
        text = " ".join(seg.text for seg in segments).strip()
        if not text:
            raise RuntimeError("Transcriber produced empty text. Try speaking closer to mic or reduce background noise.")
        return text

    except Exception as e:
        # Show the reason so you know what to fix
        print(f"[STT ERROR] {e}")
        return ""   # keep contract with caller
