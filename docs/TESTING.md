# Testing

[Project overview](../README.md) · [Troubleshooting](USER_GUIDE.md#troubleshooting)

Every suite is a plain Python script that prints each check and exits with an error if one fails. They use the
[public-domain test recording](../tests/data/README.md) and write to temporary folders. Your settings, recordings and
transcripts are not read or changed.

## The suites

Run them from the repository root in PowerShell.

| Command | Needs | Checks | Covers |
|---|---|---|---|
| `.\.venv\Scripts\python.exe tests\test_offline.py` | FFmpeg | 86 | Speaker turns against the published text, markers, restoring skipped speech, voice comparison, exports, renaming, and refusing to write while Word has a file open |
| `.\.venv\Scripts\python.exe tests\test_window.py` | FFmpeg, desktop packages | 20 | Starting the app, adding files by drag and drop, themes, the Help menu, whether every setting can be seen, GPU readings, and files that are missing or damaged |
| `.\.venv\Scripts\python.exe tests\test_gpu.py` | NVIDIA GPU, models | 25 | The whole pipeline with `large-v3`, the words and speaker changes against the published text, real GPU use, and recovery from a simulated memory failure |
| `.\.venv\Scripts\python.exe tests\test_dashboard.py` | NVIDIA GPU, models | 48 | Detecting speakers again in the main window: progress, cancelling without leaving anything running, corrections kept, backups |
| `.\.venv\Scripts\python.exe tests\test_editor.py` | NVIDIA GPU, models, sound device | 65 | Real playback with the highlighted word, editing, undo and redo, autosave, reopening, all five exports, and transcribing a passage again |

`test_editor.py --no-gpu` leaves out the GPU steps. `test_editor.py <transcript.json>` uses a copy of a transcript you
choose. Without an argument it always uses the bundled recording.

The offline suite also runs on Linux, where the Word check is skipped because it depends on Windows file locks.

## Last full run

27 December 2026, on Windows 11 with an RTX 4060 Laptop GPU (8 GB), Python 3.12.10 and the versions in
[`requirements.lock.txt`](../requirements.lock.txt): **244 passed, 0 failed, 0 skipped.**

These were also tried once by hand with the bundled recording:

| Tried | Result |
|---|---|
| An MP4 video, and a WAV file | Both gave 154 words in 6 turns |
| Name hints, automatic language, 1 to 4 speakers | The second pass ran and nothing needed restoring. English and 2 speakers were found, and the hint corrected "Gwendolyn" to "Gwendolen" |
| The CPU-only setting, without the GPU | 154 words in 6 turns, in 66 s |

### Clean install

The published steps were followed on the development laptop with a fresh clone, a new Python environment and no package
cache. Folders for models and settings started out empty.

| Step | Result |
|---|---|
| Installing the packages | No errors or conflicts, about 6 minutes on a fast connection, 8.8 GB |
| Tests that need no GPU or model | 159 passed (`test_offline.py`, `test_window.py` and `test_editor.py --no-gpu`) |
| First transcription, not signed in to Hugging Face | Downloaded 3.5 GB of models by itself and transcribed the recording. Speaker labels were skipped, with instructions |
| `test_gpu.py`, using an existing Hugging Face sign-in and speaker model | 25 passed |

**Speaker labels are the only part that needs an account.** The rest works from the published files. Still taken from the
laptop were Windows itself, Python, Git, FFmpeg and the NVIDIA driver.

## How it is tested

- **Independent answers.** The expected words are the published play, not something the app produced earlier. The moments
  where the voice changes were [measured from the sound](../tests/data/README.md#what-is-said-and-when), without a speech
  or speaker model. Speaker changes have to land within 0.7 seconds of them.
- **Similarity, not accuracy.** Text is compared by word-sequence similarity: the ratio from Python's
  `difflib.SequenceMatcher` over the words, ignoring case and punctuation. Each turn has to reach 0.85 against its
  published line, and the whole transcript 0.90. These are pass marks for a test. They are not a word error rate and say
  nothing about accuracy on other recordings.
- **Real windows.** The interface tests drive the actual windows off-screen with key presses, clicks and drops. The
  editor test plays the audio, muted, and checks that the highlighted word matches the playback position.
- **Failures on purpose.** `TRANSCRIBER_TEST_FAKE_OOM=2` makes the first two attempts fail like a real CUDA memory
  error, so the recovery steps are tested without filling the card. Another test opens a file with an exclusive lock, as
  Word does, and checks that nothing is half-written.
- **Nothing is lost.** Tests compare every word before and after speaker changes, and check that the recording and the
  machine transcript stay byte-for-byte the same.

## Not tested

- Installing on another computer. The clean install below was made on the development laptop.
- Windows 10, other graphics cards, and Python versions other than 3.12.
- Real GPU memory exhaustion. The recovery is only tested with simulated errors.
- The Hugging Face sign-in window, the update installer and the shortcut script.
- Opening an exported Word file in Microsoft Word. The test checks its structure and text only.
- Accuracy on real speech. There is no public accuracy benchmark for this project.
- Languages other than English.

There is no automated build yet, so the tests run by hand.
