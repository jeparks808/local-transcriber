<img src="app/assets/icon.png" width="72" height="72" alt="">

# Local Transcriber

A Windows desktop app that turns recordings of conversations into corrected, speaker-labeled transcripts. Speech recognition and speaker detection run on your own computer, on an NVIDIA graphics card or more slowly on the CPU.

![The editor playing a recording. The word being spoken is highlighted, and a colored strip above the waveform shows who is talking.](docs/screenshots/editor-playback.png)

[Install](#install-on-windows) · [Screenshots](docs/SCREENSHOTS.md) · [User guide](docs/USER_GUIDE.md) · [Performance](docs/BENCHMARKS.md) · [Tests](docs/TESTING.md) · [Limitations](#limitations)

## Why it exists

Interviews and meetings are often too private to upload to a transcription service. Running a speech model at home solves that, but leaves the harder part: the output has mistakes, it does not reliably say who spoke, and fixing it means jumping between a text file and an audio player.

Local Transcriber covers the whole path from recording to finished document in one program, and keeps the recording next to the text so that every word can be checked by ear.

## What it does

- **Transcribes audio and video** in batches, with live text, time estimates and GPU readings.
- **Labels who is speaking.** Play a short clip of each voice, type a name, and all files are updated.
- **Corrects against the audio.** Click a word to hear it. Edit text, reassign a turn, or transcribe one passage again. Edits can be undone, and the original machine transcript is kept.
- **Fixes a wrong speaker count** without transcribing again.
- **Exports** to Word, plain text, Markdown, SRT subtitles and JSON with word timings.

Part of the transcript the app makes of the [bundled test recording](tests/data/README.md), before any correction. The recording is a public-domain reading of *The Importance of Being Earnest*:

```text
[00:00:32] Speaker 1: Well, I own a house in Belgrave Square, but it is let by the year to Lady
    Bloxham. Of course, I can get it back whenever I like, at six months' notice.

[00:00:41] Speaker 2: Lady Bloxham? I don't know her.

[00:00:45] Speaker 1: Oh, she goes about very little. She's a lady considerably advanced in years.
```

## Screenshots

All pictures show the real application working on the bundled recording. The speakers were given the names Alex and Sam. There are more on the [screenshots page](docs/SCREENSHOTS.md).

**Transcribing a batch.** Text appears as it is recognized.

![Main window at 44 percent of transcription, with live text and bars for GPU load and memory](docs/screenshots/transcription-progress.png)

**Naming the speakers.**

![Speakers tab with two voices named Alex and Sam and buttons to play clips of each](docs/screenshots/speaker-management.png)

**Checking a recording with added noise.** Dotted underlines mark words with uncertain timing. The app also gave "Lady Bloxham?" to the wrong speaker here, which takes two clicks to fix.

![Editor with underlined words and one correction made by hand](docs/screenshots/editor-confidence.png)

**Dark theme.**

| Main window | Editor |
|---|---|
| ![Main window in the dark theme](docs/screenshots/dashboard-dark.png) | ![Editor in the dark theme with a passage selected](docs/screenshots/editor-dark.png) |

## How it works

```mermaid
flowchart TD
    A["Audio or video"] --> B["FFmpeg decoding"]
    B --> C["WhisperX speech recognition"]
    C --> D["Word alignment when enabled"]
    B --> E["Optional speaker detection and voice comparison"]
    D --> F["Timestamped transcript"]
    E --> F
    F --> G["Playback and corrections"]
    F --> H["Exports"]
    G --> H
```

The window never loads the AI libraries. Each batch runs in a separate [worker process](app/runner.py) that reports progress as JSON lines. The window stays responsive, Cancel works at once, and Windows gets all graphics memory back when the worker ends.

### Engineering decisions

| Problem | Decision | Cost |
|---|---|---|
| **An 8 GB card fills up.** On Windows a full card may not report an error: it spills into system memory and ran 3 to 7 times slower. | The [engine](app/engine.py) lowers the batch size before loading if memory is short, watches memory while running, and steps down to smaller batches, lighter precision and finally the CPU. Each stage unloads its model before the next one starts. | Models are loaded again for every file. |
| **Speed against memory.** Batch size 8 was about 15% faster than 4 but needed 1.7 GB more. | The default is 4, with 8-bit weights. On a ten-minute test it gave the same words as 16-bit. | Not the fastest setting on an idle GPU. |
| **The recognizer skips speech** when it is given hints such as names. In one test 228 of 1,428 words were lost. | Hints are off by default. When they are used, a second pass without hints runs and missing phrases are put back. | The transcription step takes about twice as long. Words that both passes miss stay missing. |
| **Speaker detection has blind spots** and sometimes gives a phrase to the wrong person. | [Speaker logic](app/speakers.py) also compares each stretch of audio with every speaker's voice. In one 32-minute recording checked by hand, wrong words fell from 129 to 8. | One recording is not a general accuracy claim. Very short replies are still a weak spot. |
| **Corrections must not get lost.** | The editor saves to its own [project file](app/project.py) and keeps an untouched copy of the machine transcript. Renaming or re-detecting speakers first checks that every file can be written, so a transcript is never left half old and half new. | More files per recording. |

## Performance

Measured on 27 December 2026 with `large-v3`, `int8_float16` and batch size 4 on a laptop with an RTX 4060 (8 GB), a Core i7-13700HX and 32 GB of memory. Medians of three runs, with two speakers and word timing:

| | Total time | Speed | Peak GPU memory |
|---|---|---|---|
| 58-second recording, new worker | 20.0 s | 2.9x real time | 3.5 GB |
| Same recording again, worker already running | 11.8 s | 4.9x real time | 3.5 GB |
| 5 min 47 s (the recording repeated six times) | 34.0 s | 10.2x real time | 4.2 GB |

Short files are dominated by loading libraries and models, so these numbers do not predict longer or harder recordings. The [benchmark page](docs/BENCHMARKS.md) has each stage, earlier measurements and the command to repeat them.

## Install on Windows

You need Windows 11, about 13 GB of disk space, and ideally an NVIDIA card with 8 GB of memory. Windows 10 and other hardware have had less testing.

1. Install Git, Python 3.12 with the Windows Python launcher, and FFmpeg. Make sure `git --version`, `py -3.12 --version`, `ffmpeg -version` and `ffprobe -version` work in a new PowerShell window. For GPU acceleration, install a current NVIDIA driver. The CUDA Toolkit is not needed.
2. Choose a writable folder that is not synced to a cloud service. These commands create a new checkout at `C:\LocalTranscription`. If you already have one, use the [update instructions](docs/USER_GUIDE.md#updates-from-github).

```powershell
git clone https://github.com/jeparks808/local-transcriber.git C:\LocalTranscription
Set-Location C:\LocalTranscription
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m app
```

3. For speaker labels, follow the [Hugging Face sign-in instructions](docs/USER_GUIDE.md#hugging-face-sign-in-speaker-labels-only). To try speech recognition alone, turn off **Label who is speaking**.
4. Add `tests\data\public domain interview.m4a`, choose the **CPU only** preset if you have no NVIDIA card, and select **Start transcription**. The first run downloads the speech model (3.1 GB) and the English word-timing model (0.4 GB).

For later launches, double-click `Local Transcriber.bat`. The optional [shortcut script](tools/create_shortcuts.ps1) adds Desktop and Start menu shortcuts and opens `.ltproj` project files in the editor.

## Testing

```powershell
.\.venv\Scripts\python.exe -m app.cli doctor
.\.venv\Scripts\python.exe tests\test_offline.py
```

`doctor` checks FFmpeg, the packages, the GPU, cached models and speaker-model access. The offline suite needs no GPU or model.

Five suites with 244 checks cover the pipeline, both windows, real audio playback, all five export formats and recovery from a simulated GPU memory failure. All of them passed on Windows 11 on 27 December 2026. [Testing](docs/TESTING.md) lists what each suite proves and what has not been tested.

## Privacy

Recordings are processed on your computer and are not uploaded. The app still uses the network for three things: downloading models, installing packages, and a **check for updates on GitHub at every normal launch**, even when all models are cached. The command line skips the update check.

Transcripts, voice clips and logs stay on disk until you delete them, and logs can contain file names and vocabulary hints. Read [storage and network details](docs/USER_GUIDE.md#privacy) before working with sensitive material.

## Limitations

- When two people talk at once, usually only the louder one is transcribed.
- Replies under about a second ("yeah", "okay") can be dropped or given to the wrong person.
- A word without a mark can still be wrong. Important transcripts need a check by ear.
- Speakers are not recognized from one recording to the next.
- Only Windows is supported.

The user guide has the [full list](docs/USER_GUIDE.md#known-limitations).

## Credits and license

The speech and speaker models are other people's work. This project adds the application around them.

| Built here | Used from others |
|---|---|
| Both windows, the project file format and the editor | [PySide6 / Qt](https://doc.qt.io/qtforpython-6/) (LGPL-3.0) |
| Memory checks, recovery steps and the skipped-speech comparison | [WhisperX](https://github.com/m-bain/whisperX) (BSD-2-Clause), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [CTranslate2](https://github.com/OpenNMT/CTranslate2) (MIT), [PyTorch](https://pytorch.org/) (BSD-3-Clause) |
| Voice comparison rules, turn building and the uncertainty marks | [pyannote.audio](https://github.com/pyannote/pyannote-audio) (MIT) |
| Exporters, including Word without extra packages; tests and benchmark | [FFmpeg](https://ffmpeg.org/) (installed separately) |
| | Models, downloaded separately: [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) by OpenAI (Apache-2.0) in its [faster-whisper conversion](https://huggingface.co/Systran/faster-whisper-large-v3) (MIT), wav2vec 2.0 for English word timing (MIT), and [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) (CC-BY-4.0, requires accepting its conditions) |

**Test recording.** Read by DublinGothic and Ruth Golding for [LibriVox](https://librivox.org/the-importance-of-being-earnest-version-3-by-oscar-wilde/), and in the public domain. [Source, rights and checksums](tests/data/README.md).

### Development and AI assistance

I developed Local Transcriber to address my own need for private, accurate transcription and efficient transcript correction. I defined the requirements, directed product development, and evaluated the application using real recordings. Claude Code assisted extensively with implementation and documentation, and ChatGPT assisted with independent review and validation.

### License

The code is available under the [MIT License](LICENSE). The packages and models above keep their own licenses.
