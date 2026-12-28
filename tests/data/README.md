# Test data

| File | What it is |
|---|---|
| `public domain interview.m4a` | 58 seconds of two people talking, taken from a public-domain audiobook |
| `interview_raw.json` | WhisperX output for that recording, so most tests need no GPU or model. Voice profiles of the readers were left out. |

## Source

| | |
|---|---|
| Work | *The Importance of Being Earnest* by Oscar Wilde, first performed in 1895, Act 1. Lady Bracknell interviews Jack about his property. |
| Recording | LibriVox, version 3, published 29 May 2012, edited by Elizabeth Klett |
| Speakers | Jack (John Worthing): **DublinGothic**, the reader's LibriVox name, written "Dublin Gothic" in the cast list. Lady Bracknell: **Ruth Golding**. |
| Catalog page | <https://librivox.org/the-importance-of-being-earnest-version-3-by-oscar-wilde/> |
| Archive page | <https://archive.org/details/importanceofbeingearnest_1205_librivox> |
| Source file | [`importanceofbeingearnest_1_wilde.mp3`](https://archive.org/download/importanceofbeingearnest_1205_librivox/importanceofbeingearnest_1_wilde.mp3), 43,337,085 bytes |
| Source SHA-256 | `6b3bbdaeb32156d9299a60804a4df20c5e8988a51d02c020ae4b1fd03839d9bc` |
| Excerpt | 31:20.35 to 32:18.10 |
| Excerpt SHA-256 | `32986b01f95cd018894fc73abec2d5bd6ee4bb5f68890769427a38d3d0bc4466` |

The source file matched the SHA-1 checksum published by the Internet Archive.

## Rights

- **Recording.** The archive page carries the [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/).
  LibriVox says that its [readers release their recordings into the public domain][wiki], and that anyone may
  [use them without permission or credit][pd]. The credit above is given by choice.
- **Text.** Wilde died in 1900, so the play is out of copyright even where protection lasts 100 years after the
  author's death.
- **What to know.** LibriVox checks copyright under United States law and advises people elsewhere to check their own.
  The Public Domain Mark is a label and not a license. No signed waiver from the individual readers was seen.

The project's [MIT license](../../LICENSE) covers the code. This recording is in the public domain instead.

## How the excerpt was made

It is one continuous passage. Nothing was cut out, joined, cleaned or made louder. Both ends fall in a pause. The only
steps were cutting, converting MP3 to AAC, and writing the title and source into the file:

```powershell
ffmpeg -ss 1880.35 -to 1938.10 -i importanceofbeingearnest_1_wilde.mp3 -map_metadata -1 -ac 1 -ar 44100 -c:a aac -b:a 96k `
  -metadata title="Excerpt from The Importance of Being Earnest, Act 1" `
  -metadata artist="Ruth Golding and DublinGothic, for LibriVox" `
  -metadata comment="Public domain. Source: archive.org/details/importanceofbeingearnest_1205_librivox" `
  -fflags +bitexact -flags:a +bitexact -movflags +faststart "public domain interview.m4a"
```

FFmpeg 9.1 was used. Another version can produce a file with a different checksum.

## What is said, and when

The text is from the [Project Gutenberg edition](https://www.gutenberg.org/ebooks/844). The readers follow it almost word
for word.

| Starts | Speaker | Line |
|---|---|---|
| 0.30 s | Jack | I have a country house with some land, of course, attached to it, about fifteen hundred acres, I believe; but I don't depend on that for my real income. In fact, as far as I can make out, the poachers are the only people who make anything out of it. |
| 14.10 s | Lady Bracknell | A country house! How many bedrooms? Well, that point can be cleared up afterwards. You have a town house, I hope? A girl with a simple, unspoiled nature, like Gwendolen, could hardly be expected to reside in the country. |
| 32.34 s | Jack | Well, I own a house in Belgrave Square, but it is let by the year to Lady Bloxham. Of course, I can get it back whenever I like, at six months' notice. |
| 41.06 s | Lady Bracknell | Lady Bloxham? I don't know her. |
| 45.02 s | Jack | Oh, she goes about very little. She is a lady considerably advanced in years. |
| 50.91 s | Lady Bracknell | Ah, nowadays that is no guarantee of respectability of character. What number in Belgrave Square? |

The last line ends at 57.51 s.

**The times do not come from the app.** [`tools/speaker_changes.py`](../../tools/speaker_changes.py) finds them from
pauses in the sound and the pitch of each voice, without a speech or speaker model. Jack's lines measure 114 to 160 Hz and
Lady Bracknell's 198 to 260 Hz, so every change of speaker is unmistakable.

[wiki]: https://wiki.librivox.org/index.php/Copyright_and_Public_Domain
[pd]: https://librivox.org/pages/public-domain/
