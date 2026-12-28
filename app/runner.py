"""Glue: run one job end to end and write every output file."""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from .config import LOG_DIR, OUTPUT_DIR, JobConfig

log = logging.getLogger("transcriber")


def setup_logging(stem: str) -> Path:
    """One diagnostic log per job. Transcript text and credentials are never written to it."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:60]
    path = LOG_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{safe}.log"
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_transcriber", False):
            root.removeHandler(handler)
            handler.close()
    handler = logging.FileHandler(path, encoding="utf-8")
    handler._transcriber = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return path


def run_job(cfg: JobConfig, emit: Optional[Callable[[dict], None]] = None) -> dict:
    """Process cfg.input_path. Returns {"ok": bool, ...}; never raises for expected failures."""
    emit = emit or (lambda event: None)
    src = Path(cfg.input_path)
    from .exporters import export_all, safe_stem

    stem = safe_stem(src.stem)
    log_path = setup_logging(stem)
    out_dir = Path(cfg.output_dir or OUTPUT_DIR) / stem
    try:
        from . import engine

        offline = engine.decide_offline(cfg)
        engine.prepare_environment(offline)
        log.info("job start: file=%s offline=%s settings=%s", src.name, offline,
                 {k: v for k, v in cfg.to_dict().items() if k not in ("speaker_names",)})
        emit({"event": "job", "status": "start", "file": str(src), "log": str(log_path), "offline": offline,
              "out_dir": str(out_dir)})

        pipeline = engine.Pipeline(cfg, emit)
        raw = pipeline.run()

        from .postprocess import build_document
        from .samples import make_speaker_samples, write_speaker_check_page

        emit({"event": "stage", "stage": "export", "status": "start"})
        t0 = time.time()
        raw.pop("audio", None)
        if os.environ.get("TRANSCRIBER_KEEP_RAW"):      # debugging / test aid
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{stem}.raw.json").write_text(json.dumps(raw, default=str), encoding="utf-8")
        doc = build_document(cfg, raw)
        for note in doc.get("notes", []):
            if note.startswith("Speaker check:"):
                log.info(note)
                emit({"event": "log", "message": note})
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.make_samples and doc.get("speaker_order"):
            make_speaker_samples(doc, src, out_dir)
            write_speaker_check_page(doc, out_dir)
        doc["stats"]["stage_seconds"]["export"] = round(time.time() - t0, 2)
        doc["log_file"] = str(log_path)
        outputs = export_all(doc, out_dir, stem, cfg.formats)
        emit({"event": "stage", "stage": "export", "status": "done", "seconds": round(time.time() - t0, 2)})

        stats = doc["stats"]
        log.info("job done: %s", json.dumps({k: stats.get(k) for k in (
            "audio_duration_sec", "wall_time_sec", "realtime_factor", "speed_x_realtime", "stage_seconds",
            "word_count", "uncertain_word_count", "recoveries", "effective_settings")}))
        log.info("gpu stats: %s", json.dumps(stats.get("gpu")))
        result = {
            "ok": True, "out_dir": str(out_dir), "outputs": outputs, "json": outputs.get("json"),
            "log": str(log_path), "stats": stats, "diarize_error": doc.get("diarize_error"),
            "speakers": {k: {"display": v["display"], "name": v["name"], "talk_time_sec": v["talk_time_sec"],
                             "word_count": v["word_count"], "samples": v["samples"]}
                         for k, v in doc["speakers"].items()},
            "speaker_order": doc["speaker_order"],
        }
        emit({"event": "done", **result})
        return result
    except Exception as exc:
        from .engine import PipelineError

        friendly = str(exc) if isinstance(exc, PipelineError) else f"{type(exc).__name__}: {exc}"
        log.error("job failed: %s\n%s", friendly, traceback.format_exc())
        result = {"ok": False, "error": friendly, "log": str(log_path),
                  "traceback": traceback.format_exc(limit=6)}
        emit({"event": "error", **result})
        return result


class FilesBusyError(OSError):
    """A transcript file cannot be rewritten right now; the message says why, in plain words."""


def _existing_formats(out_dir: Path, stem: str) -> list:
    return [f for f in ("txt", "md", "srt", "docx") if (out_dir / f"{stem}.{f}").exists()]


def _require_writable(paths: list) -> None:
    """Refuse before anything is rewritten when a file is open in another program (Word locks
    its document), so the transcript files never end up half old and half new."""
    for path in paths:
        if not Path(path).exists():
            continue
        try:
            with open(path, "ab"):
                pass
        except OSError as exc:
            raise FilesBusyError(f"{Path(path).name} is open in another program. Close it and try again.") from exc


def redetect_transcript(json_path: Path, detected: dict, options: Optional[dict] = None,
                        source: Optional[Path] = None) -> dict:
    """Re-label an existing transcript from a fresh speaker detection (`detected` is what
    Pipeline.run_diarize_only returns) and rewrite every export next to it, with new speaker
    clips. The words stay exactly as they are; names follow the voices.
    Returns {"speakers", "before", "outputs", "speaker_check"}."""
    from .exporters import export_all
    from .postprocess import speaker_check_text
    from .project import PROJECT_SUFFIX, Project
    from .samples import make_speaker_samples, write_speaker_check_page

    json_path = Path(json_path)
    out_dir, stem = json_path.parent, json_path.stem
    project_path = json_path.with_suffix(PROJECT_SUFFIX)   # the editor's copy, if any: see redetect_project
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    formats = _existing_formats(out_dir, stem)
    _require_writable([json_path] + [out_dir / f"{stem}.{f}" for f in formats])
    before = len(doc.get("speaker_order", []))
    options = {k: (options or {}).get(k) for k in ("num_speakers", "min_speakers", "max_speakers")}
    project = Project(project_path, doc, source, None)       # in memory only: no project file is written
    found = project.apply_diarization(detected.get("diarization", []), exclusive=detected.get("diarization_exclusive"),
                                      voice=detected.get("voice"), **options)
    doc = project.doc
    check = doc.get("stats", {}).get("speaker_check")
    notes = [n for n in doc.get("notes", []) if not str(n).startswith("Speaker check:")]
    text = speaker_check_text(check)
    if text:
        notes.append("Speaker check: " + text + ".")
    doc["notes"] = notes
    src = Path(source or doc.get("source", {}).get("path") or "")
    if src.is_file():                # clips of the old speakers would name the wrong people
        for old in (out_dir / "speaker_samples").glob("*_sample*.wav"):
            try:
                old.unlink()
            except OSError:
                pass
        make_speaker_samples(doc, src, out_dir)
        write_speaker_check_page(doc, out_dir)
    outputs = export_all(doc, out_dir, stem, formats)
    return {"speakers": found, "before": before, "outputs": outputs, "speaker_check": check}


def redetect_project(project_path: Path, detected: dict, options: Optional[dict] = None) -> dict:
    """Give the editor's copy of a transcript (its .ltproj, which holds the corrections) the same
    fresh speaker detection, while the editor is closed. The corrected words stay; the speakers
    are detected afresh. The project as it was is kept next to it, because nothing can undo
    this once the editor is closed. Returns {"speakers", "before", "backup"}."""
    from .project import Project

    project_path = Path(project_path)
    project = Project.open(project_path)
    backup = project_path.with_name(project_path.stem + ".before-redetect" + project_path.suffix)
    _require_writable([project_path, backup])
    shutil.copy2(project_path, backup)
    before = len(project.doc.get("speaker_order", []))
    options = {k: (options or {}).get(k) for k in ("num_speakers", "min_speakers", "max_speakers")}
    found = project.apply_diarization(detected.get("diarization", []), exclusive=detected.get("diarization_exclusive"),
                                      voice=detected.get("voice"), **options)
    project.save()
    return {"speakers": found, "before": before, "backup": str(backup)}


def run_diarize_job(cfg: JobConfig, result_path: Path, emit: Optional[Callable[[dict], None]] = None,
                    apply_to: Optional[Path] = None) -> dict:
    """Detect speakers only and write the detection to `result_path` (the editor's Re-detect
    speakers applies it itself). With `apply_to`, a transcript .json, the transcript and its
    exports are rewritten here as well (the dashboard's Re-detect speakers).
    Returns {"ok": bool, ...}; never raises for expected failures."""
    emit = emit or (lambda event: None)
    src = Path(cfg.input_path)
    log_path = setup_logging(src.stem + "_speakers")
    try:
        from . import engine

        cfg.align = False
        cfg.diarize = True
        engine.prepare_environment(engine.decide_offline(cfg))
        log.info("speaker re-detection start: file=%s num=%s min=%s max=%s", src.name,
                 cfg.num_speakers, cfg.min_speakers, cfg.max_speakers)
        emit({"event": "job", "status": "start", "file": str(src), "log": str(log_path)})
        found = engine.Pipeline(cfg, emit).run_diarize_only()
        rows = found["diarization"]
        Path(result_path).write_text(json.dumps(found), encoding="utf-8")
        detected = found
        found = len({r["speaker"] for r in rows})
        log.info("speaker re-detection done: %d speakers, %d intervals", found, len(rows))
        result = {"ok": True, "json": str(result_path), "speakers_found": found, "log": str(log_path)}
        if apply_to:
            emit({"event": "stage", "stage": "relabel", "status": "start"})
            t0 = time.time()
            applied = redetect_transcript(Path(apply_to), detected, {
                "num_speakers": cfg.num_speakers, "min_speakers": cfg.min_speakers,
                "max_speakers": cfg.max_speakers}, src)
            emit({"event": "stage", "stage": "relabel", "status": "done", "seconds": round(time.time() - t0, 2)})
            log.info("transcript re-labelled: %s, %d speakers (was %d), check=%s", Path(apply_to).name,
                     applied["speakers"], applied["before"], applied["speaker_check"])
            result.update(transcript=str(apply_to), speakers_found=applied["speakers"],
                          speakers_before=applied["before"], outputs=applied["outputs"],
                          speaker_check=applied["speaker_check"])
        emit({"event": "done", **result})
        return result
    except Exception as exc:
        from .engine import PipelineError
        from .project import ProjectError

        plain = isinstance(exc, (PipelineError, ProjectError, FilesBusyError))
        friendly = str(exc) if plain else f"{type(exc).__name__}: {exc}"
        log.error("speaker re-detection failed: %s\n%s", friendly, traceback.format_exc())
        result = {"ok": False, "error": friendly, "log": str(log_path)}
        emit({"event": "error", **result})
        return result


def rename_speakers(json_path: Path, names: dict, formats: Optional[list] = None) -> dict:
    """Apply speaker names to an existing transcript and rewrite every export next to it."""
    from .exporters import export_all
    from .postprocess import apply_names
    from .samples import write_speaker_check_page

    json_path = Path(json_path)
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    for turn in doc.get("turns", []):            # derived fields are regenerated on export
        turn.pop("speaker_name", None)
        turn.pop("text_flagged", None)
    apply_names(doc, names)
    out_dir, stem = json_path.parent, json_path.stem
    if formats is None:
        formats = _existing_formats(out_dir, stem) or ["txt", "md", "srt"]
    _require_writable([json_path] + [out_dir / f"{stem}.{f}" for f in formats])
    outputs = export_all(doc, out_dir, stem, formats)
    if (out_dir / "speaker_check.html").exists():
        write_speaker_check_page(doc, out_dir)
    return outputs


def worker_main(argv: Optional[list] = None) -> int:
    """Entry point used by the GUI: `python -m app.runner job.json` -> JSON events on stdout."""
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: python -m app.runner <job.json>", file=sys.stderr)
        return 2
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[attr-defined]
    except Exception:
        pass
    real_stdout = sys.stdout
    sys.stdout = sys.stderr          # libraries that print() must not corrupt the event stream

    def emit(event: dict) -> None:
        real_stdout.write("@@EVENT " + json.dumps(event, ensure_ascii=False, default=str) + "\n")
        real_stdout.flush()

    import warnings

    warnings.filterwarnings("ignore")   # third-party chatter (torchcodec, TF32 ...) goes to the log only

    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    if isinstance(spec, dict) and spec.get("mode") == "diarize":
        result = run_diarize_job(JobConfig.from_dict(spec["job"]), Path(spec["result"]), emit, spec.get("apply_to"))
        return 0 if result.get("ok") else 1
    jobs =spec["jobs"] if isinstance(spec, dict) and "jobs" in spec else [spec]
    failures = 0
    for index, job in enumerate(jobs):
        def tagged(event: dict, _i: int = index) -> None:
            emit({**event, "index": _i})

        result = run_job(JobConfig.from_dict(job), tagged)
        failures += 0 if result.get("ok") else 1
    emit({"event": "batch_done", "jobs": len(jobs), "failures": failures})
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(worker_main())
