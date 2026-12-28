"""The transcription pipeline: decode -> transcribe -> align -> diarize -> assemble.

Everything runs on this machine. The only network access is the one-time download of
model weights; once they are cached the pipeline switches Hugging Face to offline mode.
"""
from __future__ import annotations

import dataclasses
import difflib
import gc
import hashlib
import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from .config import VERBATIM_PROMPT, JobConfig
from .gpu import GpuMonitor, gpu_snapshot

log = logging.getLogger("transcriber.engine")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# faster-whisper model name -> Hugging Face repo (used only to check the local cache).
WHISPER_REPOS = {
    "tiny": "Systran/faster-whisper-tiny", "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base", "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small", "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium", "medium.en": "Systran/faster-whisper-medium.en",
    "large-v1": "Systran/faster-whisper-large-v1", "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3", "large": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "distil-large-v2": "Systran/faster-distil-whisper-large-v2",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "distil-large-v3.5": "distil-whisper/distil-large-v3.5-ct2",
    "distil-medium.en": "Systran/faster-distil-whisper-medium.en",
    "distil-small.en": "Systran/faster-distil-whisper-small.en",
}
# Languages whose alignment model ships through torchaudio (not the Hugging Face hub).
_TORCHAUDIO_ALIGN_LANGS = {"en", "fr", "de", "es", "it"}

# Windows never raises "out of memory" when the card fills up: the driver spills into shared
# system RAM and inference becomes 3-7x slower (measured). Saturation shows as ~96% of the
# card in use, so sustained use above this fraction is treated like an out-of-memory error.
VRAM_PRESSURE_FRACTION = 0.94
VRAM_PRESSURE_SAMPLES = 4          # consecutive 0.5 s samples

# Transcription VRAM needs in MiB at int8_float16: (fixed part, per batch item).
# Measured on the RTX 4060: large-v3 = 2.8 / 4.1 / 5.8 GB at batch 1 / 4 / 8; large-v3-turbo =
# 2.2 / 2.8 GB at batch 4 / 8; float16 large-v3 = 5.1 / 6.4 GB at batch 2 / 4 (x1.55).
# The smaller models are scaled estimates. The watchdog covers whatever these get wrong.
_VRAM_MODEL_MB = {"large": (2400, 430), "turbo": (1650, 150), "distil-large": (1650, 150),
                  "medium": (1500, 300), "small": (900, 150), "base": (600, 100), "tiny": (500, 80)}
_VRAM_COMPUTE_SCALE = {"int8_float16": 1.0, "int8": 1.0, "float16": 1.55, "float32": 2.6}

_PREPARED = False


def estimate_vram_mb(model: str, compute_type: str, batch: int) -> float:
    key = next((k for k in ("distil-large", "turbo", "large", "medium", "small", "base", "tiny") if k in model),
               "large")
    base, per_item = _VRAM_MODEL_MB[key]
    return (base + per_item * batch) * _VRAM_COMPUTE_SCALE.get(compute_type, 1.0)


# ---- completeness check (two-pass transcription)
#
# A prompt (filler-word hints, names) can make Whisper skip part of a 30-second chunk. Measured
# here: large-v3 with a long filler prompt lost 228 of 1,428 words on a 10-minute file, always
# the speech before the first "um" in a chunk; shorter prompts lost less but were not immune.
# Decoding without a prompt lost nothing - but it tidies filler words away. So whenever a prompt
# is in use, every chunk is decoded twice with the same loaded model, and any run of words that
# only the unprompted pass heard is put back.
MIN_RESTORE_WORDS = 4        # a run at least this long missing from the prompted pass is restored
MIN_CONFIRMED = 0.6          # ...but only if the unprompted pass confirms this share of the prompted words
MIN_CHUNK_COVERAGE = 0.9     # a chunk still this far short of the unprompted pass is replaced whole
LOW_AGREEMENT = 0.6          # the two passes agreeing less than this is reported for a manual check
LOW_AGREEMENT_MIN_WORDS = 8  # ...but only for chunks with enough words for the ratio to mean something
_NO_SPACE_LANGUAGES = {"zh", "ja", "th", "lo", "my", "km", "yue"}   # compared per character


def _compare_tokens(text: str, by_char: bool = False) -> list[tuple[str, str]]:
    """(comparison key, original token) pairs. Tokens that are only punctuation ride along with
    the word before them, so they never act as anchors when the two passes are lined up."""
    raw = [c for c in text if not c.isspace()] if by_char else text.split()
    out: list[tuple[str, str]] = []
    for tok in raw:
        key = re.sub(r"[^\w']+", "", tok.lower()).strip("'")
        if not key and out:
            prev_key, prev_tok = out[-1]
            out[-1] = (prev_key, prev_tok + ("" if by_char else " ") + tok)
        else:
            out.append((key, tok))
    return out


def reconcile_chunk(primary: str, reference: str, by_char: bool = False) -> tuple[str, int, float]:
    """Combine two decodings of the same chunk of audio.

    `primary` (prompted, keeps filler words) wins everywhere except where `reference`
    (unprompted) contains a run of words the primary skipped; those runs are restored.
    Returns (text, number of words restored, agreement of the result with the reference 0-1).
    """
    a, b = _compare_tokens(primary, by_char), _compare_tokens(reference, by_char)
    if not b:
        return primary.strip(), 0, (1.0 if not a else 0.0)
    if not a:
        return reference.strip(), len(b), 1.0
    keys_b = [k for k, _ in b]
    matcher = difflib.SequenceMatcher(None, [k for k, _ in a], keys_b, autojunk=False)
    opcodes = matcher.get_opcodes()
    # Splicing is only safe when the reference confirms what the primary did write. If the two
    # passes heard different words (unclear audio), mixing them would manufacture text.
    confirmed = sum(i2 - i1 for tag, i1, i2, _, _ in opcodes if tag == "equal") / len(a)
    splice = confirmed >= MIN_CONFIRMED
    min_run = MIN_RESTORE_WORDS * (2 if by_char else 1)
    out: list[tuple[str, str]] = []
    restored = 0
    for tag, i1, i2, j1, j2 in opcodes:
        missing = (j2 - j1) - (i2 - i1)
        if splice and tag in ("insert", "replace") and missing >= min_run:
            out.extend(b[j1:j2])
            restored += missing
        else:
            out.extend(a[i1:i2])
    if len(out) < MIN_CHUNK_COVERAGE * len(b) and len(b) - len(out) >= 3:
        # Still clearly shorter than the unprompted decoding: take that one whole.
        return reference.strip(), max(restored, len(b) - len(a)), (1.0 if splice or len(a) < 0.5 * len(b) else matcher.ratio())
    if not restored:
        return primary.strip(), 0, matcher.ratio()
    agreement = difflib.SequenceMatcher(None, [k for k, _ in out], keys_b, autojunk=False).ratio()
    return ("" if by_char else " ").join(tok for _, tok in out), restored, agreement


def _span(seg: dict) -> tuple[float, float]:
    return round(float(seg["start"]), 2), round(float(seg["end"]), 2)


def reconcile_passes(primary: list[dict], reference: list[dict],
                     language: Optional[str] = None) -> tuple[list[dict], dict]:
    """Merge the prompted and unprompted transcription passes chunk by chunk.

    Returns (segments, report). The report holds counts and time ranges only - never text.
    """
    by_char = (language or "") in _NO_SPACE_LANGUAGES
    ref_by_span = {_span(s): s for s in reference}
    used: set[int] = set()
    merged: list[dict] = []
    repairs: list[dict] = []
    low: list[dict] = []
    unmatched = 0
    for seg in primary:
        ref = ref_by_span.get(_span(seg))
        if ref is None:
            # Chunk boundaries normally match exactly (same audio, same voice-activity model);
            # tolerate a boundary that moved slightly.
            s0, e0 = float(seg["start"]), float(seg["end"])
            best, best_iou = None, 0.8
            for cand in reference:
                s1, e1 = float(cand["start"]), float(cand["end"])
                union = max(e0, e1) - min(s0, s1)
                iou = (min(e0, e1) - max(s0, s1)) / union if union > 0 else 0.0
                if iou >= best_iou and id(cand) not in used:
                    best, best_iou = cand, iou
            ref = best
        if ref is None:
            unmatched += 1
            merged.append(dict(seg))
            continue
        used.add(id(ref))
        p_text, r_text = seg.get("text") or "", ref.get("text") or ""
        text, restored, agreement = reconcile_chunk(p_text, r_text, by_char)
        new = dict(seg)
        if restored:
            new["text"] = text
            logprobs = [v for v in (seg.get("avg_logprob"), ref.get("avg_logprob")) if v is not None]
            if logprobs:
                new["avg_logprob"] = min(logprobs)
            repairs.append({"start": seg["start"], "end": seg["end"], "words_restored": restored})
        if agreement < LOW_AGREEMENT and max(len(_compare_tokens(p_text, by_char)),
                                             len(_compare_tokens(r_text, by_char))) >= LOW_AGREEMENT_MIN_WORDS:
            low.append({"start": seg["start"], "end": seg["end"], "agreement": round(agreement, 2)})
        merged.append(new)
    # Speech only the unprompted pass produced a chunk for (not expected; kept rather than lost).
    for ref in reference:
        if id(ref) in used or not _compare_tokens(ref.get("text") or "", by_char):
            continue
        s1, e1 = float(ref["start"]), float(ref["end"])
        if all(min(e1, float(m["end"])) - max(s1, float(m["start"])) < 0.5 for m in merged):
            merged.append(dict(ref))
            repairs.append({"start": ref["start"], "end": ref["end"],
                            "words_restored": len(_compare_tokens(ref.get("text") or "", by_char))})
    merged.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    repairs.sort(key=lambda r: float(r["start"]))
    report = {
        "passes": 2, "chunks": len(primary), "chunks_repaired": len(repairs),
        "words_restored": sum(r["words_restored"] for r in repairs),
        "repairs": repairs, "low_agreement": low, "unmatched_chunks": unmatched,
    }
    return merged, report


class PipelineError(Exception):
    """An error with a message that is safe and useful to show to the user."""


class VramPressure(RuntimeError):
    """Raised by the watchdog when the GPU is saturated but CUDA has not (yet) failed."""


# --------------------------------------------------------------------------- environment

def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME")
    return (Path(home) if home else Path.home() / ".cache" / "huggingface") / "hub"


def repo_cached(repo_id: str) -> bool:
    snaps = hf_cache_dir() / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    try:
        return any(any(s.iterdir()) for s in snaps.iterdir() if s.is_dir())
    except OSError:
        return False


def hf_token_present() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    home = os.environ.get("HF_HOME")
    base = Path(home) if home else Path.home() / ".cache" / "huggingface"
    try:
        return (base / "token").stat().st_size > 0
    except OSError:
        return False


def decide_offline(cfg: JobConfig) -> bool:
    if cfg.offline == "always":
        return True
    if cfg.offline == "never":
        return False
    repo = WHISPER_REPOS.get(cfg.model)
    if not repo or not repo_cached(repo):
        return False
    if cfg.diarize and not repo_cached(cfg.diarize_model):
        return False
    if cfg.align and cfg.language not in _TORCHAUDIO_ALIGN_LANGS:
        return False
    return True


def prepare_environment(offline: bool) -> None:
    """Must run before torch / ctranslate2 / huggingface_hub are imported."""
    global _PREPARED
    if _PREPARED:            # a batch worker handles many files in one process
        return
    _PREPARED = True
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")   # pyannote usage telemetry off
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # CTranslate2 needs cuBLAS + cuDNN 9 for CUDA 12. PyTorch's cu128 wheel bundles them in
    # torch/lib; expose that folder so no system-wide CUDA Toolkit install is required.
    try:
        import importlib.util

        spec = importlib.util.find_spec("torch")
        if spec and spec.origin:
            lib = Path(spec.origin).parent / "lib"
            if lib.is_dir():
                os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(lib))
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Could not register torch DLL directory: %s", exc)


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, VramPressure):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    needles = ("out of memory", "outofmemory", "alloc_failed", "cuda error: out of memory",
               "cudnn_status_alloc_failed", "cublas_status_alloc_failed", "bad allocation")
    return any(n in text for n in needles)


def probe_media(path: Path) -> dict:
    """Container / stream facts via ffprobe (best effort)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, creationflags=_NO_WINDOW,
        ).stdout
        data = json.loads(out or "{}")
        audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
        fmt = data.get("format", {})
        return {
            "container": fmt.get("format_long_name") or fmt.get("format_name"),
            "duration_sec": float(fmt["duration"]) if fmt.get("duration") else None,
            "audio_codec": audio.get("codec_name"),
            "sample_rate": int(audio["sample_rate"]) if audio.get("sample_rate") else None,
            "channels": audio.get("channels"),
            "bit_rate": int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
            "has_video": any(s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") != 1
                             for s in data.get("streams", [])),
        }
    except Exception as exc:
        log.warning("ffprobe failed: %s", exc)
        return {}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- pipeline

class Pipeline:
    """Runs one recording through every stage and returns the raw results."""

    def __init__(self, cfg: JobConfig, emit: Optional[Callable[[dict], None]] = None):
        self.cfg = cfg
        self._emit = emit or (lambda event: None)
        self.monitor = GpuMonitor(interval_ms=500, pressure_fraction=VRAM_PRESSURE_FRACTION)
        self.timings: dict[str, float] = {}
        self.recoveries: list[dict] = []
        self.warnings: list[str] = []
        self.effective: dict = {}
        self.torch_peak_mb: dict[str, int] = {}
        self.verification: Optional[dict] = None
        self._torch = None
        self._pressure_hits = 0
        self._stage = "idle"

    # ---- helpers

    def emit(self, event: str, **data) -> None:
        payload = {"event": event, **data}
        try:
            self._emit(payload)
        except Exception:
            log.exception("event sink failed")

    def warn(self, message: str) -> None:
        log.warning(message)
        self.warnings.append(message)
        self.emit("warning", message=message)

    def free_gpu(self) -> None:
        gc.collect()
        torch = self._torch
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass

    def _run_stage(self, name: str, fn, *args):
        self._stage = name
        self.monitor.mark(name)
        self.emit("stage", stage=name, status="start")
        log.info("=== stage %s: start", name)
        torch = self._torch
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        t0 = time.time()
        try:
            return fn(*args)
        finally:
            dt = time.time() - t0
            self.timings[name] = round(self.timings.get(name, 0.0) + dt, 2)
            torch = self._torch
            if torch is not None and torch.cuda.is_available():
                try:
                    self.torch_peak_mb[name] = round(torch.cuda.max_memory_allocated() / 1048576)
                except Exception:
                    pass
            if self.cfg.unload_between_stages:
                self.free_gpu()
            self.monitor.mark("idle")
            self.emit("stage", stage=name, status="done", seconds=round(dt, 2))
            log.info("=== stage %s: done in %.1fs", name, dt)

    def _progress(self, stage: str, watch_vram: bool = False, lo: float = 0.0, hi: float = 100.0):
        """Progress callback for a stage; `lo`..`hi` maps one pass onto part of the stage's bar."""
        last = [-1.0, 0.0]

        def cb(pct: float) -> None:
            pct = lo + (hi - lo) * float(pct) / 100.0
            now = time.time()
            if pct - last[0] >= 0.5 or now - last[1] >= 1.0 or pct >= hi:
                last[0], last[1] = pct, now
                self.emit("progress", stage=stage, pct=round(float(pct), 1))
            if watch_vram:
                self._check_vram_pressure()

        return cb

    def _check_vram_pressure(self) -> None:
        sample = self.monitor.latest
        if sample and self.monitor.pressure_streak >= VRAM_PRESSURE_SAMPLES:
            self.monitor.pressure_streak = 0
            raise VramPressure(
                f"GPU memory saturated ({sample['mem_used']:.0f} of {sample['mem_total']:.0f} MiB in use)")

    def _fit_batch_to_vram(self, device: str, compute: str, batch: int) -> int:
        """Lower the batch size up front when the free VRAM clearly cannot hold it."""
        if device != "cuda" or os.environ.get("TRANSCRIBER_TEST_SKIP_PREFLIGHT"):
            return batch
        snap = gpu_snapshot()
        if not snap:
            return batch
        free = snap["mem_total"] * VRAM_PRESSURE_FRACTION - snap["mem_used"]
        fitted = batch
        while fitted > 1 and estimate_vram_mb(self.cfg.model, compute, fitted) > free:
            fitted = max(1, fitted // 2)
        if fitted != batch:
            action = f"batch {batch}->{fitted}"
            self.recoveries.append({
                "stage": "transcribe", "reason": "insufficient free VRAM (pre-flight)", "action": action,
                "detail": f"{free:.0f} MiB usable, batch {batch} needs about "
                          f"{estimate_vram_mb(self.cfg.model, compute, batch):.0f} MiB"})
            self.warn(f"Only {free:.0f} MiB of GPU memory is free - lowering batch size from {batch} to {fitted}.")
            self.emit("recovery", stage="transcribe", reason="insufficient free VRAM", action=action)
        return fitted

    # ---- stages

    def _startup(self) -> None:
        import torch

        self._torch = torch
        cfg = self.cfg
        if cfg.device == "cuda" and not torch.cuda.is_available():
            self.warn("CUDA is not available to PyTorch - falling back to CPU (this will be slow).")
            self.recoveries.append({"stage": "startup", "reason": "cuda unavailable", "action": "device -> cpu"})
            cfg.device = "cpu"
            if cfg.compute_type in ("float16", "int8_float16"):
                cfg.compute_type = "int8"
        if cfg.device == "cuda":
            log.info("GPU: %s | torch %s | CUDA %s | cuDNN %s", torch.cuda.get_device_name(0),
                     torch.__version__, torch.version.cuda, torch.backends.cudnn.version())
        # Importing here keeps the (slow) imports inside the timed start-up stage.
        import whisperx.alignment  # noqa: F401
        import whisperx.asr  # noqa: F401
        import whisperx.audio  # noqa: F401
        if cfg.diarize:
            import whisperx.diarize  # noqa: F401

    def _load_audio(self, src: Path):
        from whisperx.audio import SAMPLE_RATE, load_audio

        try:
            audio = load_audio(str(src))
        except Exception as exc:
            raise PipelineError(
                f"FFmpeg could not decode '{src.name}'. The file may be damaged or not a media file.\n{exc}") from exc
        duration = len(audio) / SAMPLE_RATE
        if duration < 0.5:
            raise PipelineError(f"'{src.name}' contains no usable audio (decoded length {duration:.2f}s).")
        return audio, duration

    def _asr_options(self) -> dict:
        cfg = self.cfg
        prompt_parts = []
        if cfg.vocabulary.strip():
            prompt_parts.append(cfg.vocabulary.strip().rstrip(".") + ".")
        if cfg.verbatim:
            prompt_parts.append(VERBATIM_PROMPT)
        opts = {"beam_size": int(cfg.beam_size)}
        if prompt_parts:
            opts["initial_prompt"] = " ".join(prompt_parts)
        return opts

    def _transcribe(self, audio):
        from whisperx.asr import load_model

        cfg = self.cfg
        device, compute, batch = cfg.device, cfg.compute_type, max(1, int(cfg.batch_size))
        batch = self._fit_batch_to_vram(device, compute, batch)
        options = self._asr_options()
        # Any prompt can make Whisper skip speech, so a prompted run is checked against an
        # unprompted one (see reconcile_passes). Without a prompt one pass is already complete.
        two_pass = bool(cfg.verify and options.get("initial_prompt"))
        attempt = 0
        while True:
            attempt += 1
            model = None
            self.monitor.pressure_streak = 0
            self.emit("log", message=f"Whisper {cfg.model} on {device} ({compute}, batch {batch})"
                                     + (" - two passes (completeness check)" if two_pass else ""))
            log.info("transcribe attempt %d: model=%s device=%s compute=%s batch=%d two_pass=%s",
                     attempt, cfg.model, device, compute, batch, two_pass)
            try:
                _maybe_inject_test_fault(attempt)
                model = load_model(
                    cfg.model, device, compute_type=compute, language=cfg.language,
                    asr_options=options, vad_method="pyannote",
                    threads=max(4, (os.cpu_count() or 8) // 2),
                )
                watch = device == "cuda" and batch > 1
                # WhisperX only exposes finished chunks through its "verbose" printout; capture
                # that to feed the live preview (sent to the window, never written to a log).
                import contextlib

                with contextlib.redirect_stdout(_PreviewTap(self.emit)):
                    result = model.transcribe(
                        audio, batch_size=batch, language=cfg.language, verbose=True,
                        progress_callback=self._progress("transcribe", watch_vram=watch,
                                                         hi=50.0 if two_pass else 100.0),
                    )
                if two_pass:
                    result = self._verify_pass(model, audio, batch, result, watch)
                self.effective.update({"device": device, "compute_type": compute, "batch_size": batch,
                                       "transcribe_attempts": attempt, "transcribe_passes": 2 if two_pass else 1})
                return result
            except Exception as exc:
                if not is_oom(exc):
                    raise
                reason = "vram pressure" if isinstance(exc, VramPressure) else "out of memory"
                if batch > 1:
                    new = (device, compute, max(1, batch // 2))
                elif isinstance(exc, VramPressure):
                    # Already at batch 1 and nothing actually failed; nothing left to shrink.
                    new = None
                elif device == "cuda" and compute != "int8":
                    new = (device, "int8", 1)
                elif device == "cuda":
                    new = ("cpu", "int8", 4)
                else:
                    raise PipelineError(
                        "Ran out of memory even on the smallest settings. Close other applications "
                        "or choose a smaller model.") from exc
                if new is None:
                    self.warn("GPU memory is saturated even at batch size 1; continuing, but another "
                              "application is probably using the GPU and processing will be slow.")
                    new = (device, compute, 1)   # the watchdog is off at batch 1
                action = f"device {device}->{new[0]}, compute {compute}->{new[1]}, batch {batch}->{new[2]}"
                self.recoveries.append({"stage": "transcribe", "reason": reason, "detail": str(exc)[:300],
                                        "action": action})
                self.warn(f"GPU {reason} during transcription - retrying with {action}.")
                self.emit("recovery", stage="transcribe", reason=reason, action=action)
                device, compute, batch = new
            finally:
                del model
                self.free_gpu()

    def _verify_pass(self, model, audio, batch: int, result: dict, watch: bool) -> dict:
        """Second, unprompted pass over the same audio with the already-loaded model; restores
        any speech the prompted pass skipped. Costs one more transcription pass, no extra VRAM."""
        language = result.get("language") or self.cfg.language
        prompted = model.options
        model.options = dataclasses.replace(prompted, initial_prompt=None)
        try:
            reference = model.transcribe(
                audio, batch_size=batch, language=language,
                progress_callback=self._progress("transcribe", watch_vram=watch, lo=50.0),
            )
        finally:
            model.options = prompted
        segments, report = reconcile_passes(result.get("segments", []), reference.get("segments", []), language)
        self.verification = report
        log.info("completeness check: %s", json.dumps(report))
        if report["chunks_repaired"]:
            self.emit("log", message=f"Completeness check: restored {report['words_restored']} word(s) in "
                                     f"{report['chunks_repaired']} place(s) that the first pass had skipped.")
        else:
            self.emit("log", message="Completeness check: both passes agree, nothing was skipped.")
        if report["low_agreement"]:
            spans = ", ".join(f"{_clock(r['start'])}-{_clock(r['end'])}" for r in report["low_agreement"][:20])
            self.warn("The two transcription passes disagreed noticeably at " + spans +
                      " - the audio there is probably unclear, so check those passages by ear.")
        if report["unmatched_chunks"]:
            self.warn(f"{report['unmatched_chunks']} chunk(s) could not be cross-checked between the two passes.")
        return {**result, "segments": segments}

    def _align(self, audio, result):
        from whisperx.alignment import align, load_align_model

        language = result.get("language") or self.cfg.language or "en"
        device = self.effective.get("device", self.cfg.device)
        for attempt_device in ([device, "cpu"] if device == "cuda" else [device]):
            model = None
            try:
                try:
                    model, metadata = load_align_model(language_code=language, device=attempt_device)
                except ValueError as exc:
                    self.warn(f"No word-alignment model for language '{language}': word-level timestamps "
                              f"are unavailable and speaker changes are resolved per segment only. ({exc})")
                    return result
                aligned = align(result["segments"], model, metadata, audio, attempt_device,
                                return_char_alignments=False, progress_callback=self._progress("align"))
                aligned["language"] = language
                self.effective["align_device"] = attempt_device
                return aligned
            except Exception as exc:
                if not is_oom(exc) or attempt_device == "cpu":
                    raise
                self.recoveries.append({"stage": "align", "reason": "out of memory", "detail": str(exc)[:300],
                                        "action": "device cuda->cpu"})
                self.warn("GPU out of memory during alignment - retrying on CPU.")
                self.emit("recovery", stage="align", reason="out of memory", action="device cuda->cpu")
            finally:
                del model
                self.free_gpu()
        return result

    def _diarize(self, audio) -> dict:
        """Who spoke when. Returns {"rows", "exclusive", "embeddings", "voice"} (see _detect_speakers)."""
        from whisperx.audio import SAMPLE_RATE
        from whisperx.diarize import DiarizationPipeline

        cfg = self.cfg
        device = self.effective.get("device", cfg.device)
        kwargs = {}
        if cfg.num_speakers:
            kwargs["num_speakers"] = int(cfg.num_speakers)
        else:
            if cfg.min_speakers:
                kwargs["min_speakers"] = int(cfg.min_speakers)
            if cfg.max_speakers:
                kwargs["max_speakers"] = int(cfg.max_speakers)
        for attempt_device in ([device, "cpu"] if device == "cuda" else [device]):
            pipeline = None
            try:
                try:
                    # token=None -> huggingface_hub uses the token stored by `hf auth login`.
                    pipeline = DiarizationPipeline(model_name=cfg.diarize_model, token=None, device=attempt_device)
                except Exception as exc:
                    if is_oom(exc):
                        raise
                    raise PipelineError(_diarization_help(cfg.diarize_model, exc)) from exc
                found = self._detect_speakers(pipeline.model, audio, SAMPLE_RATE, kwargs)
                self.effective["diarize_device"] = attempt_device
                return found
            except PipelineError:
                raise
            except Exception as exc:
                if not is_oom(exc) or attempt_device == "cpu":
                    raise
                self.recoveries.append({"stage": "diarize", "reason": "out of memory", "detail": str(exc)[:300],
                                        "action": "device cuda->cpu"})
                self.warn("GPU out of memory during speaker diarization - retrying on CPU.")
                self.emit("recovery", stage="diarize", reason="out of memory", action="device cuda->cpu")
            finally:
                del pipeline
                self.free_gpu()
        raise PipelineError("Speaker diarization failed.")

    def _detect_speakers(self, model, audio, sample_rate: int, kwargs: dict) -> dict:
        """Run the pyannote pipeline, then compare the whole recording with each speaker's voice.

        rows       the diarizer's timeline; two people may be talking at once
        exclusive  the same timeline with one speaker at a time - the one to match words against
        embeddings the diarizer's voiceprint per speaker
        voice      the voice track (speakers.VoiceTrack): labels speech the diarizer did not
                   hear and catches phrases it gave to the wrong person
        """
        from .speakers import compute_voice_track

        torch = self._torch
        report = self._progress("diarize")
        steps = {"segmentation": (0.0, 45.0), "embeddings": (45.0, 90.0)}
        last = [0.0]

        def hook(step_name, step_artifact, file=None, total=None, completed=None):
            if total and completed is not None:
                lo, hi = steps.get(step_name, (0.0, 90.0))
                pct = lo + min(completed / total, 1.0) * (hi - lo)
                if pct > last[0]:
                    last[0] = pct
                    report(pct)

        output = model({"waveform": torch.from_numpy(audio[None, :]), "sample_rate": sample_rate},
                       hook=hook, **kwargs)

        def rows_of(annotation) -> list[dict]:
            if annotation is None:
                return []
            return [{"start": round(float(turn.start), 3), "end": round(float(turn.end), 3), "speaker": str(label)}
                    for turn, _, label in annotation.itertracks(yield_label=True)]

        rows = rows_of(output.speaker_diarization)
        exclusive = rows_of(getattr(output, "exclusive_speaker_diarization", None))
        labels = [str(label) for label in output.speaker_diarization.labels()]
        centroids = getattr(output, "speaker_embeddings", None)
        embeddings = ({label: centroids[k].tolist() for k, label in enumerate(labels)}
                      if centroids is not None and len(centroids) >= len(labels) else None)
        report(90.0)

        voice = None
        if len(labels) >= 2:
            try:
                embedder = model._embedding

                def embed(batch):
                    with torch.inference_mode():
                        return embedder(torch.from_numpy(batch[:, None, :]))

                voice = compute_voice_track(embed, audio, sample_rate, rows, exclusive, labels, centroids,
                                            progress=lambda pct: report(90.0 + pct * 0.1))
            except Exception as exc:
                # The transcript is still labelled from the diarizer's timeline alone.
                log.exception("voice comparison failed")
                self.warn(f"The speakers' voices could not be compared ({type(exc).__name__}); speaker labels "
                          "rely on the speaker detector alone for this recording.")
        report(100.0)
        log.info("speakers: %d found, %d intervals, voice track %s", len(labels), len(rows),
                 f"{len(voice['scores'])} windows for {voice['speakers']}" if voice else "not available")
        return {"rows": rows, "exclusive": exclusive, "embeddings": embeddings, "voice": voice}

    # ---- entry point

    def run(self) -> dict:
        cfg = self.cfg
        src = Path(cfg.input_path)
        if not src.is_file():
            raise PipelineError(f"File not found: {src}")
        wall0 = time.time()
        self.monitor.start()
        try:
            source = {
                "path": str(src), "filename": src.name, "size_bytes": src.stat().st_size,
                "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(src.stat().st_mtime)),
                "sha256": sha256_of(src), **probe_media(src),
            }
            self._run_stage("startup", self._startup)
            audio, duration = self._run_stage("load_audio", self._load_audio, src)
            source["duration_sec"] = round(duration, 3)
            self.emit("audio", duration_sec=round(duration, 2))

            result = self._run_stage("transcribe", self._transcribe, audio)
            raw_segments = [dict(s) for s in result.get("segments", [])]
            if not raw_segments:
                self.warn("No speech was detected in this recording.")
            language = result.get("language") or cfg.language

            aligned = result
            if cfg.align and raw_segments:
                aligned = self._run_stage("align", self._align, audio, result)

            found, diarize_error = None, None
            if cfg.diarize and raw_segments:
                try:
                    found = self._run_stage("diarize", self._diarize, audio)
                except PipelineError as exc:
                    # Keep the transcript even when speaker labelling is impossible.
                    diarize_error = str(exc)
                    self.warn("Speaker diarization was skipped: " + diarize_error)
            found = found or {"rows": [], "exclusive": [], "embeddings": None, "voice": None}

            wall = time.time() - wall0
            processing = sum(v for k, v in self.timings.items() if k not in ("startup",))
            gpu = self.monitor.stats()
            if self.effective.get("device") == "cuda":
                tstats = gpu.get("stages", {}).get("transcribe", {})
                if tstats and tstats.get("samples", 0) >= 4 and tstats.get("peak_util_pct", 0) < 15:
                    self.warn("The GPU showed almost no activity during transcription - inference may "
                              "have silently run on the CPU. Check the diagnostic log.")
            stats = {
                "audio_duration_sec": round(duration, 2),
                "wall_time_sec": round(wall, 2),
                "processing_time_sec": round(processing, 2),
                "stage_seconds": dict(self.timings),
                "realtime_factor": round(wall / duration, 4) if duration else None,
                "speed_x_realtime": round(duration / wall, 2) if wall else None,
                "gpu": gpu,
                "torch_peak_allocated_mb": dict(self.torch_peak_mb),
                "recoveries": list(self.recoveries),
                "effective_settings": dict(self.effective),
                "verification": self.verification,
            }
            return {
                "source": source,
                "language": language,
                "raw_segments": raw_segments,
                "segments": aligned.get("segments", []),
                "diarization": found["rows"],
                "diarization_exclusive": found["exclusive"],
                "voice": found["voice"],
                "speaker_embeddings": found["embeddings"],
                "diarize_error": diarize_error,
                "stats": stats,
                "warnings": list(self.warnings),
                "audio": audio,
            }
        finally:
            self.monitor.stop()

    def run_diarize_only(self) -> dict:
        """Speaker detection alone, for re-detecting speakers in an existing transcript.
        Returns {"diarization", "diarization_exclusive", "voice"}; the words are not touched."""
        src = Path(self.cfg.input_path)
        if not src.is_file():
            raise PipelineError(f"File not found: {src}")
        self.monitor.start()
        try:
            self._run_stage("startup", self._startup)
            audio, _duration = self._run_stage("load_audio", self._load_audio, src)
            found = self._run_stage("diarize", self._diarize, audio)
            return {"diarization": found["rows"], "diarization_exclusive": found["exclusive"],
                    "voice": found["voice"]}
        finally:
            self.monitor.stop()


class _PreviewTap:
    """File-like object that turns WhisperX's 'Transcript: [a --> b] text' lines into events."""

    _LINE = re.compile(r"^Transcript: \[([\d.]+) --> ([\d.]+)\] ?(.*)$")

    def __init__(self, emit):
        self._emit, self._buf = emit, ""

    def write(self, text: str) -> int:
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            m = self._LINE.match(line.strip())
            if m:
                self._emit("preview", start=float(m.group(1)), end=float(m.group(2)), text=m.group(3).strip())
        return len(text)

    def flush(self) -> None:
        pass


def _clock(seconds: float) -> str:
    s = int(float(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _maybe_inject_test_fault(attempt: int) -> None:
    """Test hook: TRANSCRIBER_TEST_FAKE_OOM=N makes the first N attempts fail like a real CUDA
    out-of-memory error, so the recovery ladder can be exercised without exhausting the GPU."""
    try:
        count = int(os.environ.get("TRANSCRIBER_TEST_FAKE_OOM", "0"))
    except ValueError:
        count = 0
    if attempt <= count:
        raise RuntimeError("CUDA failed with error out of memory (injected by TRANSCRIBER_TEST_FAKE_OOM)")


def _diarization_help(model: str, exc: BaseException) -> str:
    detail = f"{type(exc).__name__}: {exc}"
    return (
        f"Could not load the speaker-diarization model '{model}'.\n"
        "This model is free but gated on Hugging Face. To enable speaker labels:\n"
        f"  1. Sign in at https://huggingface.co and accept the conditions on https://huggingface.co/{model}\n"
        "  2. Create a Read token at https://huggingface.co/settings/tokens\n"
        "  3. Run 'Hugging Face sign-in' from the app's Tools menu (or: .venv\\Scripts\\hf.exe auth login)\n"
        f"Technical detail: {detail[:400]}"
    )


def describe_gpu() -> str:
    snap = gpu_snapshot()
    if not snap:
        return "No NVIDIA GPU detected"
    return f"{snap['mem_used']:.0f} / {snap['mem_total']:.0f} MiB VRAM in use, {snap['util']:.0f}% utilisation"
