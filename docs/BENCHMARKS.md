# Performance

[Project overview](../README.md) · [Choosing settings](USER_GUIDE.md#settings-for-an-8-gb-graphics-card)

The first two sections were measured on 27 December 2026 with the [public-domain test recording](../tests/data/README.md).
[Earlier measurements](#earlier-measurements) are listed separately because they used other recordings and were not
repeated.

## Test computer and settings

| | |
|---|---|
| System | Windows 11 Pro, version 10.0.26300 |
| CPU and memory | Intel Core i7-13700HX, 32 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB (8,188 MiB), driver 621.47, on mains power |
| Python, PyTorch, CUDA | 3.12.10, 2.8.0, 12.8 |
| WhisperX, faster-whisper, CTranslate2, pyannote.audio | 3.8.6, 1.2.1, 4.9.2, 4.2.0 |
| Model and settings | `large-v3`, `int8_float16`, batch size 4, beam size 5, one pass, two speakers |

## Results

Medians of three runs, with the lowest and highest in brackets where they differ. Each run is a new worker process that
transcribes three files in a row, the way the application does.

| | New worker | Warm | Looped |
|---|---|---|---|
| Recording | 57.8 s | 57.8 s | 346.6 s |
| **Total time** | **20.0 s** (19.1 - 20.2) | **11.8 s** (11.3 - 12.0) | **34.0 s** (33.5 - 34.2) |
| Loading AI libraries | 6.9 s (6.7 - 7.6) | 0 | 0 |
| Transcription, including loading the model | 7.9 s (7.8 - 8.8) | 7.5 s (7.2 - 7.7) | 15.6 s (15.2 - 15.7) |
| Word alignment | 1.2 s (1.1 - 1.3) | 1.1 s | 3.8 s |
| Speaker detection | 2.5 s (2.5 - 2.6) | 2.4 s (2.3 - 2.4) | 13.7 s (13.7 - 13.8) |
| Speed, recording length / total time | 2.9x (2.9 - 3.0) | 4.9x (4.8 - 5.1) | 10.2x (10.1 - 10.3) |
| Real-time factor, total time / recording length | 0.35 (0.33 - 0.35) | 0.20 (0.20 - 0.21) | 0.10 |
| Peak GPU memory, whole card | 3,552 MiB (3,552 - 3,584) | 3,562 MiB | 4,266 MiB (4,266 - 4,298) |
| Peak GPU memory above idle | 3,316 MiB (3,316 - 3,348) | 3,184 MiB | 3,888 MiB (3,888 - 3,920) |

- **New worker** is the first file after pressing Start. It includes loading the AI libraries.
- **Warm** is the next file in the same batch. The libraries stay loaded, but each stage loads its model again because
  the default setting frees GPU memory between stages.
- **Looped** is the same recording repeated six times. It shows how fixed costs shrink on a longer file. It is
  still clean speech that repeats itself.

**Other programs were running** during these runs, as on a normal working day. Two sets taken earlier that day under
heavier load had medians of up to 22.5 s, 14.1 s and 36.3 s for the three columns.

**Without a GPU.** One run on the CPU only, with `int8` precision, took 66.3 s for the 58-second recording: 8.1 s to load
the libraries, 34.8 s for transcription, 3.2 s for alignment and 19.4 s for speaker detection.

**Not measured:** the first run after a restart, which can take longer because Windows has not cached the libraries yet.

## What these numbers do not show

- They come from one computer and one short recording. They do not predict the speed on an hour-long meeting,
  noisy audio or another graphics card.
- They say nothing about accuracy.
- GPU memory is read every half second for the whole card, so short peaks can be missed and other programs are included.

## Repeating them

```powershell
.\.venv\Scripts\python.exe tools\benchmark.py --runs 3
```

It takes about three minutes and prints the hardware and a table like the one above. Close other programs that use the
GPU first. A run that had to recover from low memory stops the benchmark instead of being counted.

## Earlier measurements

Recorded during development in December 2026 on the same laptop, one run each, with recordings that are not in this
repository. They led to the default settings.

| Measurement | Result |
|---|---|
| 21 min 37 s conversation, whole job at the default settings | 107 s, 5.0 GB peak |
| 10-minute recording, one transcription pass, batch size 1 / 4 / 8 | 32 s / 20 s / 17 s, adding 2.8 / 4.1 / 5.8 GB |
| Same recording with batch size 16, or `float16` at batch size 8 | 55 to 118 s, because the card was full |
| Same recording with `large-v3-turbo` at batch size 4 | 10 s, adding 2.2 GB |

The [user guide](USER_GUIDE.md#settings-for-an-8-gb-graphics-card) turns these into advice for choosing a preset.
