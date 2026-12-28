# Screenshots

[Project overview](../README.md) · [User guide](USER_GUIDE.md)

These are the application's own windows, captured while it processed the
[public-domain test recording](../tests/data/README.md) on the development laptop. The speakers were given the names
Alex and Sam. Progress, timings and GPU readings are what
that run produced. Nothing was drawn or retouched. [`tools/make_screenshots.py`](../tools/make_screenshots.py) takes the
whole set again in about a minute and a half.

The file list shows three versions of the recording: the original, the same one repeated six times (long enough to
photograph while it runs), and one with background noise (so that some words really are doubtful).

## Transcribing

**Files waiting.** Drop recordings in, check the settings on the right, and start.

![Main window with three recordings queued and the Start transcription button enabled](screenshots/dashboard-light.png)

**In progress.** Each stage reports its own time, and the text appears as it is recognized.

![Main window at 44 percent of transcription, with live text and GPU readings](screenshots/transcription-progress.png)

**GPU, memory and CPU use** while a recording is transcribed.

![Progress panel with bars for GPU load, graphics memory, CPU and memory](screenshots/gpu-monitoring.png)

**Finished.** The transcript opens with timestamps and speaker names.

![Main window with a finished transcript that names Alex and Sam](screenshots/transcription-complete.png)

**Dark theme.**

![Main window in the dark theme](screenshots/dashboard-dark.png)

## Speakers

**Naming.** Play short clips of each voice and type a name. The exports are rewritten without transcribing again.

![Speakers tab with two voices named Alex and Sam and buttons to play clips](screenshots/speaker-management.png)

**Detecting again.** If the number of speakers is wrong, only the speaker step runs again.

![Dialog that asks how many speakers to look for](screenshots/speaker-redetection-dialog.png)

![Speaker detection running again while transcription and alignment are kept as they are](screenshots/speaker-redetection.png)

## Editing

**Playback.** The word being spoken is highlighted. The strip above the waveform shows who is talking.

![Editor during playback with one word highlighted](screenshots/editor-playback.png)

**Doubtful words.** Dotted underlines mark words whose timing is uncertain. This is the noisy version, and it shows why a
transcript needs a check by ear. The recognizer heard "Blotsom", which has been corrected to "Bloxham" by hand. That error
was not underlined. The app also gave "Lady Bloxham?" to the wrong person: it belongs to Speaker 2. The clean version has
neither mistake.

![Editor with underlined words, one correction made by hand and one line that starts too late](screenshots/editor-confidence.png)

**Find and replace.**

![Editor with the find and replace bar open](screenshots/editor-light.png)

**A selected passage**, ready to be transcribed again, in the dark theme.

![Editor in the dark theme with a passage selected on the waveform](screenshots/editor-dark.png)

## Export and settings

![Export dialog with text, Markdown, Word, subtitle and JSON formats](screenshots/export-options.png)

![Settings panel: model, language, speakers, GPU preset and output formats](screenshots/settings.png)
