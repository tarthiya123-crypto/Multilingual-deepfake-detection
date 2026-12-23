import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import soundfile as sf
import torch
import torchaudio

try:
    from faster_whisper import WhisperModel
except ImportError:  # pragma: no cover - optional runtime fallback
    WhisperModel = None

try:
    import whisper as openai_whisper
except ImportError:  # pragma: no cover - optional runtime fallback
    openai_whisper = None

from full_localizer import (
    CLIP_SAMPLES,
    FRAMES_PER_4S,
    FullIndicLocalizer,
    LOWER_FAKE_RATIO,
    UPPER_FAKE_RATIO,
    probs_to_class_and_segments,
)

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"
FINAL_LOCALIZER_PATH = "checkpoints/xlsr_multilingual_3class_final.pt"
DEFAULT_THRESHOLD = 0.5
DEFAULT_WHISPER_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "small")
SR = 16000
MAX_LEN = CLIP_SAMPLES

WHISPER_LANG_NAMES = {
    "af": "Afrikaans", "ar": "Arabic", "az": "Azerbaijani", "be": "Belarusian",
    "bg": "Bulgarian", "bn": "Bengali", "bs": "Bosnian", "ca": "Catalan",
    "cs": "Czech", "cy": "Welsh", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "et": "Estonian",
    "fa": "Persian", "fi": "Finnish", "fr": "French", "gl": "Galician",
    "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi", "hr": "Croatian",
    "hu": "Hungarian", "hy": "Armenian", "id": "Indonesian", "is": "Icelandic",
    "it": "Italian", "ja": "Japanese", "jv": "Javanese", "ka": "Georgian",
    "kk": "Kazakh", "kn": "Kannada", "ko": "Korean", "lt": "Lithuanian",
    "lv": "Latvian", "mk": "Macedonian", "ml": "Malayalam", "mr": "Marathi",
    "ms": "Malay", "ne": "Nepali", "nl": "Dutch", "no": "Norwegian",
    "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian",
    "ru": "Russian", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian",
    "sq": "Albanian", "sr": "Serbian", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "te": "Telugu", "th": "Thai", "tl": "Tagalog",
    "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese",
    "zh": "Chinese",
}


def resolve_head_path(head_path: str | None = None) -> str:
    """Resolve the active FullIndicLocalizer checkpoint path."""
    if head_path and head_path != "auto":
        return head_path
    env_path = os.environ.get("DEEPFAKE_HEAD_PATH") or os.environ.get("HEAD_PATH")
    if env_path:
        return env_path
    return FINAL_LOCALIZER_PATH


def extract_transcript_context(
    words: list[dict[str, Any]],
    start_sec: float,
    end_sec: float,
    pad_sec: float = 0.08,
) -> dict[str, Any]:
    """Partition ASR word list into before, overlapping flagged segment, and after spans."""
    if not words:
        return {"before_text": "", "segment_text": "", "after_text": "", "segment_words": []}
    before, inside, after = [], [], []
    lo, hi = start_sec - pad_sec, end_sec + pad_sec
    for w in words:
        ws, we = float(w["start_sec"]), float(w["end_sec"])
        if we >= lo and ws <= hi:
            inside.append(w)
        elif we < lo:
            before.append(w)
        else:
            after.append(w)
    return {
        "before_text": " ".join(w["word"] for w in before),
        "segment_text": " ".join(w["word"] for w in inside),
        "after_text": " ".join(w["word"] for w in after),
        "segment_words": inside,
    }


class MultilingualWhisperTranscriber:
    """Any-language CPU/GPU ASR using Whisper (openai-whisper / faster-whisper) with word timestamps."""

    def __init__(
        self,
        model_size: str = DEFAULT_WHISPER_SIZE,
        device: str = "cpu",
        compute_type: str | None = None,
        cpu_threads: int = 4,
    ):
        self.model_size = model_size
        self.device = "cuda" if str(device).startswith("cuda") else "cpu"
        self.compute_type = compute_type or ("float16" if self.device == "cuda" else "int8")
        self.model = None
        self.backend = "none"
        self.engine = f"whisper-{model_size}"
        self.available = False

        if openai_whisper is not None:
            try:
                self.model = openai_whisper.load_model(model_size, device=self.device)
                self.backend = "openai_whisper"
                self.engine = f"openai-whisper-{model_size}"
                self.available = True
            except Exception:
                self.model = None

        if not self.available and WhisperModel is not None:
            try:
                self.model = WhisperModel(
                    model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=cpu_threads,
                    local_files_only=True,
                )
                self.backend = "faster_whisper"
                self.engine = f"faster-whisper-{model_size}"
                self.available = True
            except Exception:
                self.model = None

    def transcribe(
        self,
        wav_1d: np.ndarray,
        sr: int = SR,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe audio in any language (auto-detected if language is None/'auto') with word timestamps."""
        if not self.available or self.model is None or wav_1d.size < int(0.1 * sr):
            return {
                "available": False,
                "engine": self.engine,
                "language": None,
                "language_name": None,
                "language_probability": 0.0,
                "segments": [],
                "words": [],
                "full_text": "",
            }

        lang_arg = (
            None
            if (not language or str(language).strip().lower() in ("", "auto", "none"))
            else str(language).strip().lower()
        )
        audio = wav_1d.astype(np.float32)
        if sr != SR:
            t_wav = torchaudio.functional.resample(torch.from_numpy(audio).unsqueeze(0), sr, SR)
            audio = t_wav.squeeze(0).numpy().astype(np.float32)

        segments: list[dict[str, Any]] = []
        words: list[dict[str, Any]] = []
        text_parts: list[str] = []

        if self.backend == "openai_whisper":
            assert openai_whisper is not None
            lang_prob = 1.0 if lang_arg is not None else 0.0
            res = self.model.transcribe(
                audio,
                language=lang_arg,
                fp16=(self.device == "cuda"),
                word_timestamps=True,
                condition_on_previous_text=False,
                verbose=False,
            )
            lang_code = res.get("language") or lang_arg
            if lang_arg is None and audio.size >= 1600:
                try:
                    mel = openai_whisper.log_mel_spectrogram(
                        openai_whisper.pad_or_trim(audio),
                        n_mels=self.model.dims.n_mels,
                    ).to(self.model.device)
                    _, probs = self.model.detect_language(mel)
                    if lang_code and lang_code in probs:
                        lang_prob = round(float(probs[lang_code]), 4)
                    elif probs:
                        best_k = max(probs, key=probs.get)
                        lang_code = lang_code or best_k
                        lang_prob = round(float(probs[best_k]), 4)
                except Exception:
                    pass

            for seg in res.get("segments") or []:
                seg_text = (seg.get("text") or "").strip()
                if seg_text:
                    text_parts.append(seg_text)
                    segments.append({
                        "start_sec": round(float(seg.get("start", 0.0)), 3),
                        "end_sec": round(float(seg.get("end", 0.0)), 3),
                        "text": seg_text,
                    })
                seg_words = seg.get("words") or []
                if seg_words:
                    for w in seg_words:
                        w_txt = (w.get("word") or "").strip()
                        if not w_txt:
                            continue
                        words.append({
                            "word": w_txt,
                            "start_sec": round(float(w.get("start", 0.0)), 3),
                            "end_sec": round(float(w.get("end", 0.0)), 3),
                        })
                elif seg_text:
                    toks = seg_text.split()
                    s0 = float(seg.get("start", 0.0))
                    s1 = max(float(seg.get("end", s0)), s0 + 0.05)
                    dt = (s1 - s0) / max(len(toks), 1)
                    for idx_t, tok in enumerate(toks):
                        words.append({
                            "word": tok,
                            "start_sec": round(s0 + idx_t * dt, 3),
                            "end_sec": round(s0 + (idx_t + 1) * dt, 3),
                        })
            full_text = (res.get("text") or " ".join(text_parts)).strip()
        else:
            raw_segments, info = self.model.transcribe(
                audio,
                language=lang_arg,
                beam_size=2,
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            for seg in raw_segments:
                seg_text = (seg.text or "").strip()
                if seg_text:
                    text_parts.append(seg_text)
                    segments.append({
                        "start_sec": round(float(seg.start), 3),
                        "end_sec": round(float(seg.end), 3),
                        "text": seg_text,
                    })
                seg_words = getattr(seg, "words", None) or []
                if seg_words:
                    for w in seg_words:
                        w_txt = (w.word or "").strip()
                        if not w_txt:
                            continue
                        words.append({
                            "word": w_txt,
                            "start_sec": round(float(w.start), 3),
                            "end_sec": round(float(w.end), 3),
                        })
                elif seg_text:
                    toks = seg_text.split()
                    s0, s1 = float(seg.start), max(float(seg.end), float(seg.start) + 0.05)
                    dt = (s1 - s0) / max(len(toks), 1)
                    for idx_t, tok in enumerate(toks):
                        words.append({
                            "word": tok,
                            "start_sec": round(s0 + idx_t * dt, 3),
                            "end_sec": round(s0 + (idx_t + 1) * dt, 3),
                        })
            lang_code = getattr(info, "language", None) or lang_arg
            lang_prob = round(float(getattr(info, "language_probability", 0.0) or 0.0), 4)
            full_text = " ".join(text_parts).strip()

        lang_name = WHISPER_LANG_NAMES.get(str(lang_code), str(lang_code).upper()) if lang_code else None
        return {
            "available": True,
            "engine": self.engine,
            "language": lang_code,
            "language_name": lang_name,
            "language_probability": lang_prob,
            "segments": segments,
            "words": words,
            "full_text": full_text,
        }


def load_wave(path: str) -> torch.Tensor:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


def fix_length(wav: torch.Tensor) -> torch.Tensor:
    t_len = wav.shape[1]
    if t_len == 0:
        raise ValueError("Audio clip has 0 samples.")
    if t_len > MAX_LEN:
        wav = wav[:, :MAX_LEN]
    elif t_len < MAX_LEN:
        reps = MAX_LEN // t_len + 1
        wav = wav.repeat(1, reps)[:, :MAX_LEN]
    return wav


def _compute_waveform_peaks(wav_1d: np.ndarray, sr: int = SR, num_bins: int = 240) -> list[dict[str, float]]:
    """Downsample mono waveform into min/max/rms buckets for interactive canvas rendering."""
    n = wav_1d.shape[0]
    if n == 0:
        return []
    bins = min(num_bins, n)
    edges = np.linspace(0, n, bins + 1, dtype=int)
    peaks: list[dict[str, float]] = []
    for i in range(bins):
        seg = wav_1d[edges[i] : edges[i + 1]]
        if seg.size == 0:
            continue
        t_mid = 0.5 * (edges[i] + edges[i + 1]) / float(sr)
        peaks.append({
            "t": round(float(t_mid), 3),
            "min": round(float(seg.min()), 4),
            "max": round(float(seg.max()), 4),
            "rms": round(float(np.sqrt(np.mean(seg * seg))), 4),
        })
    return peaks


class DeepfakeDetector:
    """Unified 3-class XLS-R deepfake detector & frame-level localizer + multilingual Whisper ASR."""

    def __init__(
        self,
        head_path: str = "auto",
        device: str = "cpu",
        enable_asr: bool = True,
        local_files_only: bool | None = None,
        whisper_model: str = DEFAULT_WHISPER_SIZE,
    ):
        self.device = torch.device(device)
        resolved_ckpt = resolve_head_path(head_path)
        ckpt_path = Path(resolved_ckpt)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt_probe = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt_probe, dict) or ckpt_probe.get("arch") != "FullIndicLocalizer":
            raise ValueError(
                f"Unsupported checkpoint '{ckpt_path}'. Only FullIndicLocalizer checkpoints "
                "(trained without Tamil) are permitted."
            )

        trained_langs = [str(x).lower() for x in ckpt_probe.get("trained_languages", [])]
        if "tamil" in trained_langs:
            raise ValueError(f"Checkpoint '{ckpt_path}' includes forbidden language (Tamil): {trained_langs}")

        local_only = True if local_files_only is None else bool(local_files_only)
        try:
            self.localizer = FullIndicLocalizer(
                model_name=ckpt_probe.get("model_name", MODEL_NAME),
                local_files_only=local_only,
                unfreeze_top_k=int(ckpt_probe.get("unfreeze_top_k", 4)),
                gru_hidden=int(ckpt_probe.get("gru_hidden", 256)),
                gru_layers=int(ckpt_probe.get("gru_layers", 2)),
            )
        except Exception:
            if local_files_only is not None:
                raise
            self.localizer = FullIndicLocalizer(
                model_name=ckpt_probe.get("model_name", MODEL_NAME),
                local_files_only=False,
                unfreeze_top_k=int(ckpt_probe.get("unfreeze_top_k", 4)),
                gru_hidden=int(ckpt_probe.get("gru_hidden", 256)),
                gru_layers=int(ckpt_probe.get("gru_layers", 2)),
            )

        self.localizer.load_trainable_state_dict(ckpt_probe["trainable_state"])
        self.localizer.to(self.device).eval()
        self.head_path = str(ckpt_path)
        self.stage = str(ckpt_probe.get("stage", "stage3_multilingual_3class_final"))
        self.threshold = float(ckpt_probe.get("threshold", DEFAULT_THRESHOLD))
        self.trained_languages = list(ckpt_probe.get("trained_languages", []))
        self.transcriber = MultilingualWhisperTranscriber(model_size=whisper_model, device=device) if enable_asr else None

    @staticmethod
    def _build_transcript_context(
        asr_result: dict[str, Any],
        suspected_segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Package multilingual ASR metadata and partition word alignment around flagged segments."""
        transcript_context: dict[str, Any] = {
            "available": bool(asr_result.get("available")),
            "engine": asr_result.get("engine"),
            "language": asr_result.get("language"),
            "language_name": asr_result.get("language_name"),
            "language_probability": float(asr_result.get("language_probability", 0.0) or 0.0),
            "full_text": asr_result.get("full_text", ""),
            "segments": asr_result.get("segments", []),
            "words": asr_result.get("words", []),
            "before_text": asr_result.get("full_text", ""),
            "segment_text": "",
            "after_text": "",
        }
        if suspected_segments and asr_result.get("words"):
            for idx, seg in enumerate(suspected_segments):
                ctx = extract_transcript_context(asr_result["words"], seg["start_sec"], seg["end_sec"])
                seg["transcript_segment"] = ctx["segment_text"]
                seg["transcript_before"] = ctx["before_text"]
                seg["transcript_after"] = ctx["after_text"]
                if idx == 0:
                    transcript_context["before_text"] = ctx["before_text"]
                    transcript_context["segment_text"] = ctx["segment_text"]
                    transcript_context["after_text"] = ctx["after_text"]
        return transcript_context

    @torch.inference_mode()
    def _run_localizer_probs(self, wav_2d: torch.Tensor) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Run FullIndicLocalizer across arbitrary duration using 4.0s windows (2.0s hop + Hann blend)."""
        n = int(wav_2d.shape[-1])
        if n <= 0:
            raise ValueError("Audio clip has 0 samples.")

        if n <= CLIP_SAMPLES:
            wav_4s = fix_length(wav_2d).to(self.device)
            logits = self.localizer(wav_4s)
            probs_4s = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy().astype(np.float32)
            valid_f = max(1, min(len(probs_4s), int(round((n / float(CLIP_SAMPLES)) * len(probs_4s)))))
            frame_probs = probs_4s[:valid_f]
            dur = round(float(n) / float(SR), 3)
            mean_fp = float(frame_probs.mean())
            eval_wins = [{
                "start_sec": 0.0,
                "end_sec": dur,
                "score": round(1.0 - mean_fp, 4),
                "fake_prob": round(mean_fp, 4),
            }]
            return frame_probs, eval_wins

        t_total = max(FRAMES_PER_4S, int(round((n / float(CLIP_SAMPLES)) * FRAMES_PER_4S)))
        prob_acc = np.zeros(t_total, dtype=np.float64)
        w_acc = np.zeros(t_total, dtype=np.float64)
        win_samp = CLIP_SAMPLES
        stride_samp = SR * 2
        starts = list(range(0, n - win_samp + 1, stride_samp))
        if starts[-1] != n - win_samp:
            starts.append(n - win_samp)

        eval_wins: list[dict[str, Any]] = []
        for s_samp in starts:
            e_samp = s_samp + win_samp
            seg = wav_2d[:, s_samp:e_samp].to(self.device)
            logits = self.localizer(seg)
            p_win = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy().astype(np.float32)
            m_len = len(p_win)
            s_f = min(max(0, int(round((s_samp / float(n)) * t_total))), t_total - 1)
            e_f = min(t_total, s_f + m_len)
            span = e_f - s_f
            if span > 0:
                p_slice = p_win[:span]
                tri = (np.hanning(span + 2)[1:-1] ** 2) + 0.02
                prob_acc[s_f:e_f] += tri * p_slice
                w_acc[s_f:e_f] += tri
            mean_fp = float(p_win.mean())
            eval_wins.append({
                "start_sec": round(s_samp / float(SR), 3),
                "end_sec": round(e_samp / float(SR), 3),
                "score": round(1.0 - mean_fp, 4),
                "fake_prob": round(mean_fp, 4),
            })

        frame_probs = np.where(w_acc > 0, prob_acc / np.maximum(w_acc, 1e-8), 0.0).astype(np.float32)
        return frame_probs, eval_wins

    @torch.inference_mode()
    def predict_file(
        self,
        path: str,
        threshold_override: float | None = None,
        localize: bool = True,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Run unified 3-class detection, frame localization, and any-language transcription."""
        frame_thr = self.threshold if threshold_override is None else float(threshold_override)
        wav_2d = load_wave(path)
        wav_1d = wav_2d.squeeze(0).numpy()
        duration_sec = round(float(wav_1d.shape[0]) / float(SR), 3)

        frame_probs, eval_4s_windows = self._run_localizer_probs(wav_2d)
        loc_res = probs_to_class_and_segments(
            frame_probs,
            threshold=frame_thr,
            total_duration_sec=duration_sec,
        )
        cls_idx = int(loc_res["class_idx"])
        fake_ratio = float(loc_res["fake_ratio"])
        mean_fp = float(loc_res["mean_prob"])
        max_fp = float(loc_res["max_prob"])

        if cls_idx == 0:
            classification_type = "genuine"
            verdict = "REAL (genuine)"
            is_real = True
        elif cls_idx == 1:
            classification_type = "partially_fake"
            verdict = "FAKE (partial manipulation)"
            is_real = False
        else:
            classification_type = "fully_fake"
            verdict = "FAKE (spoof)"
            is_real = False

        auth_thr = round(1.0 - frame_thr, 4)
        n_frames = len(frame_probs)
        frame_dt = duration_sec / max(n_frames, 1)

        bin_frames = max(1, min(n_frames, int(round(0.16 / max(frame_dt, 1e-6)))))
        edges_wav = np.linspace(0, wav_1d.shape[0], n_frames + 1, dtype=int)
        frame_rms = np.array(
            [
                float(np.sqrt(np.mean(wav_1d[edges_wav[i] : max(edges_wav[i] + 1, edges_wav[i + 1])] ** 2)))
                for i in range(n_frames)
            ],
            dtype=np.float32,
        )
        non_silent = frame_rms[frame_rms > 0.002]
        p90_rms = float(np.percentile(non_silent, 90)) if non_silent.size else float(frame_rms.max(initial=0.0))
        speech_floor = max(0.002, 0.045 * p90_rms)

        timeline: list[dict[str, Any]] = []
        for s_f in range(0, n_frames, bin_frames):
            e_f = min(n_frames, s_f + bin_frames)
            b_fp = float(frame_probs[s_f:e_f].mean())
            b_auth = round(1.0 - b_fp, 4)
            b_rms = float(frame_rms[s_f:e_f].mean())
            s_sec = round(s_f * frame_dt, 3)
            e_sec = round(e_f * frame_dt, 3)
            timeline.append({
                "start_sec": s_sec,
                "end_sec": e_sec,
                "mid_sec": round(0.5 * (s_sec + e_sec), 3),
                "score": b_auth,
                "fake_prob": round(b_fp, 4),
                "margin": round(b_auth - auth_thr, 4),
                "is_speech": bool(b_rms >= speech_floor),
                "is_flagged": bool(b_fp > frame_thr),
                "rms": round(b_rms, 5),
            })

        surr_frames = frame_probs[frame_probs <= frame_thr]
        surr_auth = round(1.0 - float(surr_frames.mean()), 4) if surr_frames.size else auth_thr

        suspected_segments: list[dict[str, Any]] = []
        for seg in loc_res["segments"]:
            s_sec = float(seg["start_sec"])
            e_sec = float(seg["end_sec"])
            seg_fp = float(seg["confidence"])
            seg_peak_fp = float(seg["peak_confidence"])
            seg_auth = round(1.0 - seg_fp, 4)
            seg_min_auth = round(1.0 - seg_peak_fp, 4)
            conf = round(min(0.995, max(0.50, seg_fp if not is_real else 1.0 - seg_fp)), 4)
            suspected_segments.append({
                "start_sec": round(s_sec, 3),
                "end_sec": round(e_sec, 3),
                "duration_sec": round(max(0.0, e_sec - s_sec), 3),
                "score": seg_auth,
                "min_window_score": seg_min_auth,
                "surrounding_score": surr_auth if classification_type == "partially_fake" else None,
                "fake_prob": round(seg_fp, 4),
                "peak_fake_prob": round(seg_peak_fp, 4),
                "confidence": conf,
            })
        suspected_segments.sort(key=lambda s: -s["fake_prob"])
        primary_seg = suspected_segments[0] if suspected_segments else None

        if classification_type == "genuine":
            global_auth = max(auth_thr, round(1.0 - mean_fp, 4))
            confidence = round(min(0.995, max(0.50, 1.0 - mean_fp)), 4)
        elif classification_type == "partially_fake" and primary_seg is not None:
            global_auth = min(round(auth_thr - 1e-4, 4), float(primary_seg["score"]))
            confidence = float(primary_seg["confidence"])
        else:
            global_auth = min(round(auth_thr - 1e-4, 4), round(1.0 - mean_fp, 4))
            confidence = round(min(0.995, max(0.50, mean_fp)), 4)

        head_scores: dict[str, Any] = {
            "localizer": round(mean_fp, 4),
            "fake_ratio": round(fake_ratio, 4),
            "mean_fake_prob": round(mean_fp, 4),
            "max_fake_prob": round(max_fp, 4),
            "frame_threshold": round(frame_thr, 4),
        }

        if not localize:
            return {
                "verdict": verdict,
                "is_real": is_real,
                "classification_type": classification_type,
                "score": round(global_auth, 4),
                "threshold": auth_thr,
                "confidence": confidence,
                "fake_ratio": round(fake_ratio, 4),
                "duration_sec": duration_sec,
                "checkpoint_path": self.head_path,
                "checkpoint_stage": self.stage,
                "head_scores": head_scores,
                "suspected_segments": suspected_segments,
            }

        asr_result = (
            self.transcriber.transcribe(wav_1d, SR, language=language)
            if self.transcriber
            else {"available": False, "words": [], "full_text": ""}
        )
        transcript_context = self._build_transcript_context(asr_result, suspected_segments)

        n_flagged_frames = int((frame_probs > frame_thr).sum())
        lo_pct = LOWER_FAKE_RATIO * 100.0
        hi_pct = UPPER_FAKE_RATIO * 100.0
        if classification_type == "genuine":
            summary = (
                f"Completely Real speech across {n_frames} frames ({duration_sec:.2f}s): "
                f"fake_ratio={fake_ratio * 100:.1f}% (< {lo_pct:.1f}%), mean fake prob={mean_fp:.3f}."
            )
            bullets = [
                f"Only {n_flagged_frames}/{n_frames} frames ({fake_ratio * 100:.1f}%) exceeded frame threshold {frame_thr:.2f}.",
                f"Mean frame fake probability is {mean_fp:.4f} (peak {max_fp:.4f}).",
            ]
        elif classification_type == "fully_fake":
            summary = (
                f"Completely Fake / synthetic speech detected across {duration_sec:.2f}s: "
                f"fake_ratio={fake_ratio * 100:.1f}% (>= {hi_pct:.1f}%), mean fake prob={mean_fp:.3f}."
            )
            bullets = [
                f"{n_flagged_frames}/{n_frames} frames ({fake_ratio * 100:.1f}%) flagged above threshold {frame_thr:.2f}.",
                f"Mean frame fake probability across utterance is {mean_fp:.4f} (peak {max_fp:.4f}).",
            ]
        else:
            span_desc = ", ".join(f"{s['start_sec']:.2f}s-{s['end_sec']:.2f}s" for s in suspected_segments[:3])
            summary = (
                f"Partially Fake speech detected: {fake_ratio * 100:.1f}% of frames flagged; "
                f"localized edit span(s): {span_desc}."
            )
            bullets = [
                f"{n_flagged_frames}/{n_frames} frames ({fake_ratio * 100:.1f}%) exceeded threshold {frame_thr:.2f} ({LOWER_FAKE_RATIO:.2f} <= fake_ratio < {UPPER_FAKE_RATIO:.2f}).",
            ]
            if primary_seg is not None:
                bullets.append(
                    f"Primary suspected span {primary_seg['start_sec']:.2f}s-{primary_seg['end_sec']:.2f}s "
                    f"({primary_seg['duration_sec']:.2f}s) has mean fake prob {primary_seg['fake_prob']:.3f} "
                    f"(peak {primary_seg['peak_fake_prob']:.3f})."
                )
            if asr_result.get("available"):
                lang_lbl = asr_result.get("language_name") or "Multilingual"
                seg_txt = primary_seg.get("transcript_segment", "").strip() if primary_seg else ""
                if seg_txt:
                    bullets.append(f"{lang_lbl} ASR matches the flagged span to «{seg_txt}».")

        if asr_result.get("available") and asr_result.get("full_text"):
            lang_lbl = asr_result.get("language_name") or "Detected"
            lang_p = float(asr_result.get("language_probability", 0.0) or 0.0)
            p_txt = f" ({lang_p * 100:.0f}%)" if lang_p > 0 else ""
            bullets.append(
                f"Decoded {lang_lbl}{p_txt} transcript ({len(asr_result['words'])} words): «{asr_result['full_text']}»."
            )
        if self.trained_languages:
            bullets.append(
                f"Model stage '{self.stage}' trained strictly without Tamil on: {', '.join(self.trained_languages)}."
            )

        return {
            "verdict": verdict,
            "is_real": is_real,
            "classification_type": classification_type,
            "score": round(global_auth, 4),
            "threshold": auth_thr,
            "confidence": confidence,
            "fake_ratio": round(fake_ratio, 4),
            "frame_probs": [round(float(p), 4) for p in frame_probs.tolist()],
            "duration_sec": duration_sec,
            "checkpoint_path": self.head_path,
            "checkpoint_stage": self.stage,
            "head_scores": head_scores,
            "suspected_segment": primary_seg,
            "suspected_segments": suspected_segments,
            "timeline": timeline,
            "eval_4s_windows": eval_4s_windows,
            "waveform_peaks": _compute_waveform_peaks(wav_1d, SR, num_bins=240),
            "transcript": transcript_context,
            "explanation_summary": summary,
            "explanation": bullets,
        }
