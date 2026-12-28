# Local Transcriber user guide

[Installation and first run](../README.md#install-on-windows) · [Screenshots](SCREENSHOTS.md) · [Speaker labels](#hugging-face-sign-in-speaker-labels-only) · [Editor](#the-editor) · [Privacy](#privacy) · [Troubleshooting](#troubleshooting)

Examples use `C:\LocalTranscription`. Substitute your checkout path if you installed elsewhere.
Run commands from the repository root. The Start menu shortcut and project file association
require the optional setup step in the [installation guide](../README.md#install-on-windows).

## Starting the app

Double-click `Local Transcriber.bat` in the installation folder. If you installed the shortcuts,
open **Local Transcriber** from the Desktop or Start menu. You can also drag recordings onto the shortcut.

To create or refresh the shortcuts, run the command below in PowerShell from the installation folder. The same script makes `.ltproj` project files open
in the editor when double-clicked (for your Windows user only; no administrator rights needed).
Run it again if you ever move the folder.

```powershell
.\tools\create_shortcuts.ps1
```

## Transcribing a recording

1. **Add files** - drag audio or video files (or whole folders) into the window, or click the drop
   area. Almost any format works (m4a, mp3, wav, caf, mp4, mov, mkv ...). Add several for a batch.
2. **Check the settings** on the right (they are remembered between sessions):
   - *Model* - `large-v3` is the most accurate. `large-v3-turbo` is about twice as fast.
   - *Language* - set it if you know it; "Detect automatically" costs a few seconds.
   - *Hint to keep filler words (not recommended)* - **off by default; leave it off.** Hints make
     Whisper skip words (see *Completeness check*).
   - *Names & terms* - optional spelling hints. Use only when a name keeps being misspelled: on
     the first real recording even this hint made the first pass skip 263 words (the
     double-check put them back). It is easier to fix a name with Find and replace in the editor.
   - *Double-check for skipped speech* - leave this on. It only does anything when a hint is in
     use (filler words, or anything in *Names & terms*): the recording is then transcribed a
     second time without hints and anything the first pass skipped is put back. With no hints
     there is one pass and nothing to double-check. See *Completeness check* below.
   - *Label who is speaking* - speaker labels (needs the one-time Hugging Face sign-in).
   - *Speakers* - detect the number automatically, or give an exact number / a range.
     Giving the exact number (when you know it) is the most reliable. If the count comes out
     wrong, fix it afterwards with **Re-detect speakers...** on the Speakers tab - no need to
     transcribe again (see *Changing how the speakers are counted*).
   - *Performance* - a preset (see *Settings for an 8 GB graphics card*), or your own batch size,
     beam size and precision.
   - *Save in* and the format tick boxes - where transcripts are written and which files are
     produced automatically when a recording finishes.
3. Click **Start transcription**. The Progress box shows each stage (transcription, alignment,
   speakers, export) with its time, the estimated time remaining, live GPU load, VRAM, CPU and
   memory. The Transcript tab fills in live as each 30-second section is recognised.
4. When a file finishes, its transcript appears in the **Transcript** tab and the files are
   written to `C:\LocalTranscription\output\<recording name>\`.

### Naming the speakers

Speakers start out as "Speaker 1", "Speaker 2" ... (in order of first appearance).

1. Open the **Speakers** tab.
2. Click **Play 1 / 2 / 3** to hear short clips of each speaker. The text of the clip is shown.
3. Type each person's name and click **Apply names**.

Every export (TXT, Markdown, JSON, SRT, and the Word file if there is one) is rewritten with the
names in a second or two - nothing is re-transcribed, and you can change the names again at any
time. To rename speakers in an older transcript, use **File > Open existing transcript...** and
pick its `.json` file. If one of the files is open in Word, close it first: the app checks before
it rewrites anything, so the files never end up half old and half new.

### Changing how the speakers are counted

The number of speakers came out wrong, or you let the app count and want to set the number
yourself (or the other way round)? Once a transcription has finished:

1. Open the **Speakers** tab. The line under the table says how the speakers were counted, for
   example *3 speakers, counted automatically* or *2 speakers, the count was set to 2*.
2. Click **Re-detect speakers...**. The choice opens on the other way of counting than the one
   used last: after an automatic count it offers *Exact number*, after a number you set it offers
   *Detect automatically*. *Between min and max* is there too.
3. Click **Re-detect**. The app listens to the recording again - about a minute and a half for a
   half-hour recording on this PC. **Cancel detection** stops it and leaves the transcript as it
   was.
4. When it finishes, the Speakers tab shows the new speakers: after going from a count of 4 back
   to automatic on a two-person recording, the four name fields become two.

It all happens in the main window, and you can follow it the way you follow a transcription:

- the file list shows the file as *Detecting speakers* with a percentage;
- the **Progress** panel names the step (loading, listening for speakers, rewriting the files),
  with the bar, the time so far and the time left. Under the bar, *Transcription* and *Alignment*
  read *kept as it is*, because only the *Speakers* and *Export* steps run;
- the Speakers tab has its own bar, and greys out the old speakers until the new ones replace them;
- the **Activity log** tab lists each step with the time it took.

Nothing is transcribed again: every word stays exactly as it is and only the speakers change.
All the transcript files in the output folder are rewritten and new clips are cut for each
speaker. Names stay with their voices; when two speakers become one, the name of the one who
spoke more is kept. You can do this as often as you like, also for an older transcript opened
with **File > Open existing transcript...**, and it is also how to add speaker labels to a
transcript that was made without them (or before the Hugging Face sign-in was done).

While it runs, **Start transcription**, **Apply names** and **Open in editor** wait. If the
recording has been moved, the app asks where it is now.

**A transcript you have corrected in the editor** is re-detected in the main window like any
other. The editor keeps your corrections in its own project file (see *Projects* below), and that
copy gets the same new speakers: the corrected text is kept, and speakers you changed by hand are
detected afresh, because that is what detecting again means. So that this can be taken back:

- if the editor is open on the transcript, it shows the new speakers straight away and **Ctrl+Z**
  there brings the previous ones back;
- if the editor is closed, its copy as it was is kept beside it as
  `<name>.before-redetect.ltproj`. Open that file with **File > Open project or transcript in
  editor...** to see or export the earlier version; to go back to it for good, rename it to
  `<name>.ltproj`. Each new detection replaces it, and you can delete it when you no longer need it.

### How speakers are told apart

Two things decide who said each word:

1. **The speaker detector** (pyannote) listens to the whole recording and draws up a timeline of
   who spoke when. It is precise about the moment the speaker changes, but it has blind spots: on
   some voices - a far-end voice on a call played through a loudspeaker, for example - it reports
   silence for 20 - 30 seconds while the person is plainly talking, and now and then it hands a
   phrase to the wrong person.
2. **The voice check.** The app then compares every second and a half of the recording with each
   speaker's voice. Wherever a stretch clearly sounds like someone other than the timeline says -
   or the timeline says nobody - the voice wins. This needs about three words or a second of
   speech to go on, so a lone "yeah" or "okay" is left as the detector labelled it.

Finally, single words left stranded at the edge of a sentence go to whoever said the rest of that
sentence. A real change of speaker in the middle of an unpunctuated run-on sentence is kept.

When the voice check did a lot of work, the transcript header says so, for example
*Speaker check: 446 words the speaker detector did not hear were assigned by voice*. Those are
the passages worth a quick listen. On a 32-minute interview where the detector missed about a
tenth of the words, checking against a hand-corrected transcript showed 129 words with the wrong
speaker before the voice check existed and 8 with it - all of them isolated "yeah" / "okay"s
or a word or two at a hand-over. The voice check adds about 10 seconds per half hour of audio.

A transcript made before this was added can get the benefit without transcribing again: use
**Re-detect speakers...** on the Speakers tab.

### Opening and exporting a transcript

The buttons under the **Transcript** tab act on the file selected in the list:

| Button | What it does |
|---|---|
| **Open TXT / Word / Markdown / SRT / JSON** | Opens that file in its usual program. A button is greyed out if that file has not been made yet |
| **Open in editor** | Opens the transcript with its audio in the editor (below) |
| **Export...** | Asks for a folder, then saves all five formats there - Word (.docx), text, Markdown, subtitles and JSON - and shows an *Export finished* message listing the files |
| **Show files** | Opens the transcript's own folder in File Explorer. This only shows the files; it does not export anything |

To get back to a transcript made earlier: **File > Open existing transcript...** (main window), or
**File > Open project or transcript in editor...** (Ctrl+E) to go straight to the editor.

### What you get

For a recording called `Interview.m4a`, in `output\Interview\`:

| File | Contents |
|---|---|
| `Interview.txt` | Plain-text transcript: `[00:01:23] Alex: ...`, a timestamp at every speaker change |
| `Interview.md` | The same as formatted Markdown |
| `Interview.json` | Everything: each turn, each word with start/end time and confidence, speakers, settings, statistics (including `speaker_check`: how many words the voice check labelled or moved). This is the master copy that renaming works from |
| `Interview.srt` | Subtitles with speaker names |
| `Interview.docx` | Word document with colour-coded speaker names. Made by **Export...** in the main window or the editor (or `--formats ...,docx` on the command line), not automatically |
| `speaker_samples\` | Short WAV clips of each speaker, plus `speaker_check.html` to play them in a browser |
| `Interview.ltproj`, `Interview.original.json` | Appear once you open the transcript in the editor: your corrected version, and the untouched machine transcript (see *The editor*) |

The app reads the source recording and leaves it in place. Speaker samples contain excerpts of the recording.

### Markers in a transcript

Speech recognition can omit words or add words that were never spoken. These markers highlight some passages worth reviewing. Unmarked text can still be wrong.

| Marker | Meaning |
|---|---|
| `[?word?]` | Low-confidence word(s): the text did not line up well with the audio. Listen and check |
| `[inaudible 2s]` | That speaker was detected talking, but nothing could be transcribed |
| `[crosstalk - Sam 2s]` | Sam spoke over the current speaker; his words were not transcribed |
| `(overlapping)` | This turn began while the previous speaker was still talking (an interruption) |

SRT subtitles carry the words and names only (no markers), since they are meant for playback.

### Completeness check

Whisper can silently skip part of a 30-second section when it is given a hint prompt. This was
measured here: with a long filler-word prompt, `large-v3` lost 228 of 1,428 words on a 10-minute
test file, and on the first real recording a names-only hint made the first pass skip 263 words.
The app protects against that in three ways:

- hints are off by default to reduce this particular source of omissions,
- the optional filler-word prompt is short (the short one lost nothing in the same test), and
- when verification is enabled and a prompt is used (filler words or *Names & terms*), the audio is
  decoded twice with the same loaded model - with and without the prompt - and the two results are
  compared section by section. A phrase of four or more words that only the unprompted pass heard
  is restored. In the bad case above this restored all 228 words.

When two passes were made, the header of the TXT / Markdown / Word transcript states the outcome,
for example `Completeness check: two passes compared - nothing was skipped`, or lists the sections
where words were restored. If the two passes heard *different* words in a section (unclear audio), nothing is
mixed together; the section is listed in the header so you can check it by ear.

The second pass roughly doubles the transcription stage (about 34 s instead of 19 s per 10 minutes
on the development laptop) and uses no extra VRAM. Details are in the JSON under `stats.verification`.

---

## The editor

Select a finished file and click **Open in editor** (or **File > Open project or transcript in
editor...**, Ctrl+E). The editor is where you listen, correct and export. You can also
double-click a `.ltproj` file in File Explorer (or drag it onto the Local Transcriber shortcut) to
go straight to it.

| To do this | Do this |
|---|---|
| Play / pause | **Play** button or Ctrl+Space. **-5 s / +5 s** to skip, **Speed** for 0.5x - 2x |
| Jump to a word | Click the word. The audio jumps there; the word being spoken is highlighted and the text scrolls along (*Follow playback*) |
| Jump on the timeline | Click the waveform. Mouse wheel zooms, Shift + wheel scrolls. The coloured strip shows who is speaking |
| Correct text | Click in a turn and type. Words you do not touch keep their exact timing. Enter splits a turn; right-click for *Split turn before this word* / *Join with previous turn* |
| Save | Automatic. **Save** (Ctrl+S) saves at once; the status bar shows when it was last saved |
| Undo / redo | Ctrl+Z / Ctrl+Y - every edit, including speaker changes and re-transcriptions |
| Rename a speaker | Type in the *Name* box in the Speakers panel. **Add speaker** creates a new one |
| Merge two speakers | **Merge** button on the speaker's row |
| Wrong number of speakers, or passages given to the wrong person | **Re-detect speakers...** in the Speakers panel. Choose *Detect automatically*, an *Exact number* or *Between min and max*. Only speaker detection and the voice check run again (on this PC, in the background); the text and your corrections to it are kept, names carry over to the matching voices, and Ctrl+Z restores the previous speakers. Turns you had reassigned by hand are labelled afresh, so use it before fixing speakers by hand, not after |
| Give a turn to another speaker | Right-click the turn > *Assign this turn to* (or *New speaker*) |
| Find and replace | Ctrl+F, with *Match case*, *Whole word* and *Replace all* |
| Re-transcribe a passage | Drag across the waveform (or right-click a turn > *Re-transcribe this turn*), then **Re-transcribe selection...**. Pick a model and beam size; it runs on this PC in the background and can be undone |
| Export | **Export...** (Ctrl+E). Choose the folder (**Browse...**), tick the formats - TXT, Markdown, Word (.docx), SRT, JSON - and click **Export**. An *Export finished* message lists the files, with an **Open folder** button. The exported files contain your corrections |
| Open another transcript | **Open...** (Ctrl+O) |
| Dark theme | Ctrl+T in either window (also **View > Dark theme** in the main window) |

**Confidence marks.** A *wavy red* underline means the speech recogniser itself was unsure of the
passage (check the wording). A *dotted amber* underline means the word is probably right but its
timing could not be pinned down. Hover over a marked word for the figures.

**Projects.** The first time a transcript is opened in the editor, two files appear beside it:
`<name>.ltproj` (your corrected version - saved automatically every couple of seconds) and
`<name>.original.json` (the machine transcript, never changed). Opening the transcript again always
returns to your corrected version; nothing is re-processed. The recording itself is only played.
A plain WhisperX `.json` result can be opened the same way.

---

## Settings for an 8 GB graphics card

These are single measurements from development in December 2026, on a Windows 11 laptop with an 8 GB NVIDIA RTX 4060
Laptop GPU, with `large-v3` on a 10-minute recording. [Performance](BENCHMARKS.md) has newer, repeated measurements. "VRAM" is what transcription adds
on top of what Windows and your other apps already use (typically 0.5 - 1.5 GB). Times are for one
transcription pass; with a hint and *Double-check for skipped speech* enabled, the transcription stage runs twice.

**Whole job at the default settings** (Balanced preset, no hints, word timing, 2 speakers): the
first real recording, a 21 min 37 s two-person conversation, took **107 seconds** start to finish - 12 times
faster than real time - with a peak of 5.0 GB of the card's 8 GB in use. This is a single measurement. Hardware, audio, model caching and hints all affect runtime.

| Preset | Precision | Batch | Transcribe time (one pass) | VRAM added |
|---|---|---|---|---|
| **Balanced (recommended)** | int8_float16 | 4 | 20 s | 4.1 GB |
| Fastest | int8_float16 | 8 | 17 s | 5.8 GB |
| Low VRAM | int8_float16 | 1 | 32 s | 2.8 GB |
| Full precision | float16 | 2 | 25 s | 5.1 GB |
| *(custom)* float16 | float16 | 4 | 20 s | 6.4 GB - only with an otherwise idle GPU |
| *do not use:* batch 16, or float16 at batch 8 | | | 55 - 118 s | card full, spills into RAM |

Batch 8 is only about 15% faster than batch 4 but needs 1.7 GB more, so batch 4 is the default.
`int8_float16` stores the model weights as 8-bit integers and computes in 16-bit floats; it halves
the model's footprint. On the 10-minute test recording it produced exactly the same 1,428 words as
`float16` (only a little punctuation differed), so the default favours lower memory use. Other recordings can produce different results.

The `large-v3-turbo` model is the quick option: the same 10 minutes took 10 s at batch 4 with only
2.2 GB of VRAM (about twice as fast as large-v3, at a small cost in accuracy on difficult audio).

**What happens when the card fills up.** On the development laptop, spilling into system memory instead of reporting an out-of-memory error slowed the workload by a factor of 3 to 7. The app
guards against this in three ways, all automatic:

1. *Pre-flight* - before loading the model it checks free VRAM and lowers the batch size if the
   request clearly will not fit.
2. *Watchdog* - if VRAM stays above 94% of the card while transcribing, it stops, halves the batch
   size and carries on.
3. *Error recovery* - a real CUDA out-of-memory error steps the batch size down (4 > 2 > 1), then
   switches to lighter int8 precision, and as a last resort finishes on the CPU. Alignment and
   speaker diarization fall back to the CPU the same way.

Each recovery is shown in the **Activity log** tab and recorded in the JSON (`stats.recoveries`).
With *Free GPU memory between stages* on (the default), each model is unloaded before the next one
loads, so the three stages never compete for VRAM.

Tips: close games, browsers with many tabs and video editors before long jobs; plug in the charger
(the GPU is throttled on battery).

---

## Privacy

Decoding, speech recognition, word alignment and speaker labelling run on your computer.
Local processing still involves several network and storage decisions.

| When | What happens |
|---|---|
| Installation | Git downloads the source. pip downloads dependencies from the package indexes in the install command. |
| Model setup | Missing weights may be downloaded for recognition, alignment or speaker labels. The optional speaker model uses Hugging Face authentication. |
| Transcription | The worker requests Hugging Face offline mode for supported cached configurations. Other languages, uncached models or alignment weights can still require network access. The worker defaults Hugging Face and pyannote telemetry to off unless the environment overrides those settings. |
| Normal desktop startup | The [update checker](../app/updatecheck.py) contacts the configured Git remote and may fetch commits before it offers an update. Accepting the update can also download packages. This check is independent of model caching. |
| Command line | The [CLI](../app/cli.py) skips the desktop update check. A transcription can still need model downloads. |

**What stays on disk.** The default `output\` folder can contain transcripts, speaker names,
audio excerpts, the speaker-check page, project backups and paths to source files. The
`config\` folder can include recent folders and vocabulary hints. Job logs may identify files,
paths, vocabulary, settings and errors. Review logs before sharing them. Exported copies,
backups and cloud-synced folders have their own retention and sharing settings.

**Working with sensitive recordings.** Use a local folder outside any shared or synced directory.
Test the same model, language and speaker settings with sample audio before disconnecting.
If you require zero network traffic, disconnect before starting the app and keep the computer
offline throughout the job. A missing model may prevent a stage from completing.

Keep recordings and exports out of Git. The repository ignores common media, project files and
default output folders, plus folders named `exports` or `transcripts`. Ordinary Markdown, JSON and text files saved elsewhere can still be
staged. Check `git diff --cached --name-only` before committing.

## Hugging Face sign-in (speaker labels only)

Speaker labels use the free but access-gated model `pyannote/speaker-diarization-community-1`.
One-time setup:

1. Sign in at huggingface.co and accept the conditions on
   <https://huggingface.co/pyannote/speaker-diarization-community-1>.
2. Create a **Read** token at <https://huggingface.co/settings/tokens>.
3. In the app choose **Tools > Hugging Face sign-in**, or run
   `C:\LocalTranscription\.venv\Scripts\hf.exe auth login`, and paste the token.

The Hugging Face CLI manages the token in your user profile. The app checks for a token
or cached model and lets the model library handle authentication. Keep tokens out of source
files, logs and screenshots. To transcribe without speaker labels, turn off **Label who is
speaking** or use `--no-diarize`.

---

## Command line (optional)

```powershell
cd C:\LocalTranscription
.venv\Scripts\python.exe -m app.cli transcribe "D:\Audio\meeting.m4a" --speakers 2
.venv\Scripts\python.exe -m app.cli rename "output\meeting\meeting.json" SPEAKER_00=Alex SPEAKER_01=Sam
.venv\Scripts\python.exe -m app.cli doctor
```

`transcribe --help` lists every option. The ones used most:

| Option | Meaning |
|---|---|
| `--speakers N`, or `--min-speakers` / `--max-speakers` | How many people are talking |
| `--name SPEAKER_00=Alex` | Name a speaker straight away (repeatable) |
| `--formats txt,md,json,srt,docx` | Which files to write (default: all but docx) |
| `--model`, `--language`, `--batch-size`, `--beam-size`, `--compute-type`, `--device` | Same as the settings in the window |
| `--vocabulary "..."` | Spelling hints for names and jargon (turns on the second pass) |
| `--verbatim` | Hint to keep filler words - off by default, not recommended |
| `--no-verify` | Skip the second pass when a hint is used; faster, less safe |
| `--no-diarize`, `--no-align` | Skip speaker labels / word timing |

## Maintenance

| Task | How |
|---|---|
| Check that everything works | **Tools > Check installation**, or `python -m app.cli doctor` |
| Run the tests | See [Testing](TESTING.md). `.venv\Scripts\python.exe tests\test_offline.py` is the quick one: no GPU, a few seconds |
| Measure the speed of this computer | `.venv\Scripts\python.exe tools\benchmark.py` (GPU, about 3 minutes) |
| Look at what went wrong | **Tools > Open logs folder** - one log per job; `gui-errors.log` for the window itself |
| Reset preferences | **Tools > Restore default settings** (or delete `config\settings.json`) |
| Free disk space | Models live in `%USERPROFILE%\.cache\huggingface\hub` (large-v3 is 3 GB) and `%USERPROFILE%\.cache\torch`. Deleting a model just means it is downloaded again when next needed |
| NVIDIA driver updates | After a driver change, run the installation check again to verify CUDA availability |

### Updates from GitHub

About 20 seconds after a normal GUI launch, the app checks the configured Git remote for changes. If `main` has
a newer version, the app offers **Update now** or **Ignore (not recommended)**. Update
fast-forwards this folder with git and restarts the app. If `requirements.lock.txt` changed, the restart
first installs the new packages in a console window, which can take a few minutes. Ignore asks again the next
time the app starts.

- The check runs in the background. Offline, it times out after 20 seconds and waits until
  Windows reports a network change, then tries again. While the app stays open it checks once a day.
- During a transcription the question waits until the job is done.
- The updater checks the branch and commit ancestry before offering an update. **Update now** checks
  for edits to tracked files and files in use before attempting a fast-forward on `main`.
- See [the updater implementation](../app/updatecheck.py) for details.

### Updating packages - read this first

The working set of versions is pinned in `requirements.lock.txt`. **Do not run a bare
`pip install -U whisperx` or `pip install torch`**: pip may replace the CUDA build of PyTorch with
the CPU-only build from PyPI, and transcription will either crawl on the CPU or fail with
`Library cublas64_12.dll is not found`.

To repair or rebuild the environment:

```powershell
cd C:\LocalTranscription
.venv\Scripts\python.exe -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

To fix only PyTorch after an accidental replacement:

```powershell
.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

Then run `python -m app.cli doctor`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "Done (no speaker labels)" | The diarization model could not be loaded. Do the Hugging Face sign-in above, then run the file again |
| Very slow, GPU load near 0% | PyTorch lost its CUDA build - see *Updating packages*. `doctor` will say `PyTorch CUDA: available=False` |
| Very slow, VRAM bar full | Another program is using the GPU. Close it, or pick the *Low VRAM* preset |
| `Library cublas64_12.dll is not found` | Same as above: the CUDA build of PyTorch is missing |
| "FFmpeg could not decode ..." | The file is damaged or not really audio/video. Try playing it in a media player |
| A warning about `torchcodec` in a log | Harmless. torchcodec cannot load with FFmpeg 9, but it is not used: audio is decoded by the FFmpeg program itself |
| The window does not open | Run `Local Transcriber (show console).bat` to see the error, and check `logs\gui-errors.log` |
| Speakers swapped or merged, or too many of them | **Re-detect speakers...** on the Speakers tab (or in the editor) with the exact number. If two voices are very similar, check the clips in the Speakers tab |
| "... is open in another program. Close it and try again." | A transcript file (usually the Word file) is open, so it cannot be rewritten. Nothing was changed. Close it and click the button again |
| A passage is under the wrong person's name | Right-click the turn > *Assign this turn to*. If it happens a lot in a transcript made with an older version, **Re-detect speakers...** first: the voice check (see *How speakers are told apart*) fixes most of it |
| "The speakers' voices could not be compared" | The voice check failed for this recording (the log says why); the transcript is labelled from the speaker detector alone, as older versions did |
| "Export failed" | One of the files is open in Word or another program. Close it and export again |
| The editor asks "Where is ...?" | The original recording has been moved or renamed since it was transcribed. Point the editor to it once and it remembers; if you cancel, the text can still be edited but there is no playback |

## Known limitations

- **Overlapping speech.** Whisper transcribes one voice at a time. When two people talk at once,
  usually only the dominant voice is transcribed; the other is flagged as `[crosstalk]`.
- **Very short interjections** ("mm-hmm", "yeah", "okay") under about a second may be dropped or
  attributed to the other speaker: they are too short for the voice check, so they stand as the
  speaker detector labelled them.
- **Very similar voices.** The voice check only overrules the detector when a stretch clearly
  sounds like someone else. Two people who sound alike give it little to go on, and the labels then
  rest on the detector alone.
- **Low-confidence marks are mostly about timing.** On the first real recording the recogniser was
  confident throughout; the 139 marked words were ones whose timing was fuzzy, mostly short words.
- **Verbatim is best-effort.** Whisper was trained to produce readable text and tidies up some
  "um"s, stutters and repeated words, even with the filler-word hint on. Where the completeness check
  restores a skipped phrase, that phrase comes from the unprompted pass, so filler words inside it
  may be missing.
- **The completeness check compares two passes of the same model.** If both passes skip the same
  words the comparison cannot recover them. Speaker detection may flag gaps as `[inaudible]`.
- **Speaker identity is not remembered between recordings.** Each recording is labelled
  independently; you name the speakers once per recording.
- **Word timestamps** are typically accurate to 50 - 100 ms. Numbers and symbols cannot be aligned
  and borrow the timing of neighbouring words (`estimated_time` in the JSON).
- **Languages.** Transcription works for about 100 languages; word alignment for roughly 40. For
  the rest the app still transcribes, with speaker changes resolved per sentence rather than per word.
- **Batch jobs share one set of settings**, and a cancelled file restarts from the beginning.
- **Time-remaining estimates** are rough for the first job with a new model and improve as the app
  learns this machine's speed.

## Folder layout

```
C:\LocalTranscription
  Local Transcriber.bat          launcher (no console)
  Local Transcriber (show console).bat
  README.md                      installation and project overview
  docs\                          this guide, screenshots, testing and performance
  LICENSE                        MIT licence
  requirements.lock.txt          exact package versions
  app\                           the application (engine, exporters, main window, editor, update check)
  config\settings.json           your preferences
  input\                         a convenient place to drop recordings (optional)
  output\                        transcripts, one folder per recording
  logs\                          diagnostic logs
  tests\                         self-tests and the 58-second test recording
  tools\                         shortcuts, .ltproj file type, icon, screenshots and benchmark
  .venv\                         the Python environment (do not move files out of here)
```

## Licence

The application is available under the [MIT license](../LICENSE). The packages and models it uses keep their own
licences, listed under [Credits and license](../README.md#credits-and-license). None of the models is included here.
They are downloaded from their publishers under their own terms, and the pyannote speaker model asks you to accept its
conditions first.

The [test recording](../tests/data/README.md) is a public-domain LibriVox reading.
