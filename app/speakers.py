"""Deciding who said each word.

Three sources of evidence are combined, in this order of trust:

1. The diarizer's timeline ("SPEAKER_00 spoke from 12.3 s to 15.9 s"). It is precise about
   *when* the speaker changes, but it can miss speech altogether - on some voices it reports
   silence for tens of seconds while a person is clearly talking - and now and then it hands a
   phrase to the wrong person.
2. A voice track: the recording is cut into short overlapping windows, and every window is
   compared with each speaker's voiceprint. It is blunt about timing (a window is 1.5 s long)
   but very reliable about *who* is talking in any stretch longer than about a second, and it
   exists wherever there is sound, including where the diarizer heard nobody.
3. The sentence structure of the transcript, used only to tidy single words at the edges.

Nothing here needs the models: the voice track is a small table of numbers computed once by
the engine, so the same code labels a new transcript and re-labels an edited project.
"""
from __future__ import annotations

import bisect
import math
from typing import Callable, Optional

VOICE_WINDOW_SEC = 1.5       # length of one voice-track window
VOICE_HOP_SEC = 0.25         # distance between window starts
VOICE_REACH_SEC = 0.5        # windows centred this close to a word speak for it
VOICE_CLEAR = 0.15           # similarity lead needed to label speech the diarizer missed
VOICE_OVERRULE = 0.30        # similarity lead needed to overrule the diarizer
VOICE_LEAN = 0.05            # the faintest lead that still counts as a hint
OVERRULE_MIN_WORDS = 3       # ...and only for a stretch at least this long,
OVERRULE_MIN_SEC = 0.8       # because shorter than this the voice track cannot tell
MIN_CLEAN_WINDOWS = 8        # windows of one speaker alone needed to build a voiceprint
NEAREST_SEC = 1.0            # how far to look for a diarizer interval beside an unlabelled word
SENTENCE_DOMINANCE = 0.75    # share of a sentence one speaker needs to absorb short stray runs
STRAY_MAX_WORDS = 4          # a "short stray run": at most this many words...
STRAY_MAX_SEC = 1.5          # ...and this long
EDGE_MAX_WORDS = 2           # a word or two at the edge of a sentence follow the sentence...
EDGE_MAX_SEC = 1.0
BLIP_MAX_SEC = 0.6           # ...and so does a shorter blip in the middle of it
MINORITY_MAX_SEC = 0.5       # a sentence with less than this of anyone else's speech is one person's
PHANTOM_MAX_SEC = 3.0        # a "speaker" with no words and less speech than this is dropped


class Intervals:
    """Diarization intervals with fast range and nearest-point queries."""

    def __init__(self, rows: list[dict]):
        self.rows = sorted(rows, key=lambda r: r["start"])
        self.starts = [r["start"] for r in self.rows]

    def overlapping(self, start: float, end: float) -> list[dict]:
        hi = bisect.bisect_left(self.starts, end)
        return [r for r in self.rows[:hi] if r["end"] > start]

    def shares(self, start: float, end: float) -> dict[str, float]:
        """Seconds of [start, end] each speaker was heard for."""
        out: dict[str, float] = {}
        for r in self.overlapping(start, end):
            out[r["speaker"]] = out.get(r["speaker"], 0.0) + min(end, r["end"]) - max(start, r["start"])
        return out

    def nearest(self, t: float, max_dist: float) -> Optional[str]:
        best, best_d = None, max_dist
        for r in self.rows:
            d = 0.0 if r["start"] <= t <= r["end"] else min(abs(t - r["start"]), abs(t - r["end"]))
            if d < best_d or (d == best_d and best is None):
                best, best_d = r["speaker"], d
        return best


class VoiceTrack:
    """How much each moment of the recording sounds like each speaker.

    Built from the dictionary the engine produces:
    {"window": 1.5, "hop": 0.25, "speakers": ["SPEAKER_00", ...], "scores": [[0.61, 0.02], ...]}
    where scores[i][k] is the cosine similarity between window i and speaker k's voiceprint.
    """

    def __init__(self, data: dict):
        self.window = float(data["window"])
        self.hop = float(data["hop"])
        self.speakers: list[str] = list(data["speakers"])
        self.scores: list[list[float]] = data["scores"]

    @classmethod
    def load(cls, data: Optional[dict]) -> Optional["VoiceTrack"]:
        try:
            if data and len(data["speakers"]) >= 2 and data["scores"]:
                return cls(data)
        except (KeyError, TypeError, ValueError):
            pass
        return None

    def at(self, t: float) -> Optional[dict[str, float]]:
        """Average similarity to each speaker around time t (windows centred within reach of t)."""
        n = len(self.scores)
        centre = t - self.window / 2
        lo = math.ceil((centre - VOICE_REACH_SEC) / self.hop - 1e-9)
        hi = math.floor((centre + VOICE_REACH_SEC) / self.hop + 1e-9)
        lo, hi = max(lo, 0), min(hi, n - 1)
        if lo > hi:                                   # the very start or end of the recording
            lo = hi = min(max(round(centre / self.hop), 0), n - 1)
        count = hi - lo + 1
        return {s: sum(self.scores[i][k] for i in range(lo, hi + 1)) / count
                for k, s in enumerate(self.speakers)}


def _lead(scores: dict[str, float]) -> tuple[str, float]:
    """The best-matching speaker and how far ahead of the runner-up they are."""
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    return ranked[0][0], ranked[0][1] - ranked[1][1]


def spoken_end(item: dict) -> float:
    """Where a word plausibly ends. The aligner often stretches a word next to a pause across
    the whole pause ("then." lasting 4.6 s); counted at face value such a word would outweigh
    the rest of its sentence. A word cannot take much longer than its letters allow."""
    letters = sum(ch.isalnum() for ch in item["text"])
    return min(item["end"], item["start"] + max(0.35, 0.15 + 0.09 * letters))


def _spoken_at(item: dict, diar: Intervals, speaker: Optional[str]) -> float:
    """The moment a word was most plausibly said, for looking it up in the voice track.
    A word the aligner stretched over a pause sits where the diarizer heard its speaker,
    or failing that at the start of its span."""
    lo, hi, plausible = item["start"], item["end"], spoken_end(item)
    if hi <= plausible + 1e-6:
        return (lo + hi) / 2
    for r in diar.overlapping(lo, hi):
        if r["speaker"] == speaker:
            return (max(lo, r["start"]) + min(hi, r["end"])) / 2
    return (lo + plausible) / 2


def _runs(seq: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for x in seq:
        if out and out[-1][0]["speaker"] == x["speaker"]:
            out[-1].append(x)
        else:
            out.append([x])
    return out


def _length(run: list[dict]) -> float:
    return sum(max(spoken_end(x) - x["start"], 0.02) for x in run)


def _voice_backs(run: list[dict]) -> bool:
    """True when the voice track clearly agrees with the label this run already has.
    (Never for a run too short for the voice track to judge.)"""
    if len(run) < OVERRULE_MIN_WORDS or spoken_end(run[-1]) - run[0]["start"] < OVERRULE_MIN_SEC:
        return False
    votes = [x["_voice"] for x in run if x.get("_voice")]
    label = run[0]["speaker"]
    if not votes or label not in votes[0] or len(votes[0]) < 2:
        return False
    mine = sum(v[label] for v in votes) / len(votes)
    others = max(sum(v[s] for v in votes) / len(votes) for s in votes[0] if s != label)
    return mine - others >= VOICE_CLEAR


def label_words(items: list[dict], rows: list[dict], exclusive: Optional[list[dict]] = None,
                voice: Optional[dict] = None) -> dict:
    """Set item["speaker"] for every word.

    items      words in time order: {"start", "end", "text", "sent"} ("sent" = sentence number)
    rows       the diarizer's timeline (may contain two people talking at once)
    exclusive  the same timeline with at most one speaker at any moment, when available;
               it is the better one for matching against words
    voice      the voice track (see VoiceTrack), when available

    Returns counts describing what was done, for the transcript's statistics.
    """
    stats = {"undetected_words": 0, "undetected_sec": 0.0, "voice_labelled_words": 0, "voice_corrected_words": 0}
    if not items:
        return stats
    diar = Intervals(exclusive or rows)
    anywhere = Intervals(rows) if exclusive else diar
    track = VoiceTrack.load(voice)

    # 1. what the diarizer says, and what the voice track says, about every word
    for x in items:
        lo, hi = x["start"], max(x["end"], x["start"] + 0.02)
        share = diar.shares(lo, hi)
        x["_diar"] = max(share, key=share.get) if share else None
        x["_voice"] = track.at(_spoken_at(x, diar, x["_diar"])) if track else None
        x["speaker"] = x["_diar"]
        if x["_diar"] is None:
            stats["undetected_words"] += 1
            stats["undetected_sec"] += max(spoken_end(x) - lo, 0.02)

    # 2. speech the diarizer did not hear: whose voice is it?
    for x in items:
        if x["speaker"] is None and x["_voice"]:
            who, lead = _lead(x["_voice"])
            if lead >= VOICE_CLEAR:
                x["speaker"] = who
                x["_by_voice"] = True
                stats["voice_labelled_words"] += 1

    # 3. a sustained stretch where the voice is clearly someone else's than the diarizer says
    def objection(x: dict) -> Optional[str]:
        v, label = x["_voice"], x["_diar"]
        if not v or label is None or label not in v:
            return None
        who, _ = _lead(v)
        return who if who != label and v[who] - v[label] >= VOICE_OVERRULE else None

    def leans(x: dict, who: str, label: str) -> bool:
        v = x["_voice"]
        return bool(v) and x["_diar"] == label and _lead(v)[0] == who and v[who] - v[label] >= VOICE_LEAN

    i, n = 0, len(items)
    while i < n:
        who = objection(items[i])
        if not who:
            i += 1
            continue
        label, j = items[i]["_diar"], i
        while j + 1 < n and items[j + 1]["_diar"] == label and objection(items[j + 1]) == who:
            j += 1
        if j - i + 1 >= OVERRULE_MIN_WORDS and spoken_end(items[j]) - items[i]["start"] >= OVERRULE_MIN_SEC:
            a, b = i, j
            while a > 0 and items[a - 1]["sent"] == items[a]["sent"] and leans(items[a - 1], who, label):
                a -= 1
            while b + 1 < n and items[b + 1]["sent"] == items[b]["sent"] and leans(items[b + 1], who, label):
                b += 1
            for x in items[a:b + 1]:
                x["speaker"] = who
                x["_by_voice"] = True
            stats["voice_corrected_words"] += b - a + 1
            j = b
        i = j + 1

    # 4. whatever is still unlabelled: the diarizer's nearest interval, a faint lean of the
    #    voice track (better than nothing), then the neighbours
    for x in items:
        if x["speaker"] is None:
            x["speaker"] = anywhere.nearest((x["start"] + spoken_end(x)) / 2, NEAREST_SEC)
        if x["speaker"] is None and x["_voice"]:
            who, lead = _lead(x["_voice"])
            if lead >= VOICE_LEAN:
                x["speaker"] = who
    prev = None
    for x in items:
        x["speaker"] = x["speaker"] or prev
        prev = x["speaker"]
    nxt = None
    for x in reversed(items):
        x["speaker"] = x["speaker"] or nxt
        nxt = x["speaker"]

    # 5. tidy up inside each sentence
    by_sent: dict = {}
    for x in items:
        by_sent.setdefault(x["sent"], []).append(x)
    for sent in by_sent.values():
        _tidy_sentence(sent)

    stats["undetected_sec"] = round(stats["undetected_sec"], 1)
    for x in items:
        for key in ("_diar", "_voice", "_by_voice"):
            x.pop(key, None)
    return stats


def _tidy_sentence(sent: list[dict]) -> None:
    """Hand stray words to the speaker of the sentence they sit in.

    Only short runs are ever moved: a long run inside someone else's sentence is a real change
    of speaker that the punctuation missed, not a slip.
    """
    for _ in range(3):
        runs = _runs(sent)
        if len(runs) < 2:
            return
        changed = False
        total = sum(_length(r) for r in runs)
        per_speaker: dict[str, float] = {}
        for r in runs:
            per_speaker[r[0]["speaker"]] = per_speaker.get(r[0]["speaker"], 0.0) + _length(r)
        top, top_len = max(per_speaker.items(), key=lambda kv: kv[1])
        if total - top_len < MINORITY_MAX_SEC and all(len(r) <= EDGE_MAX_WORDS for r in runs if r[0]["speaker"] != top):
            for x in sent:                                         # all but a moment of it is one person's
                x["speaker"] = top
            return
        for k, run in enumerate(runs):
            before = runs[k - 1] if k > 0 else None
            after = runs[k + 1] if k + 1 < len(runs) else None
            words, length = len(run), _length(run)
            target = None
            small = words <= EDGE_MAX_WORDS and length < EDGE_MAX_SEC
            if (small and length < BLIP_MAX_SEC and before and after
                    and before[0]["speaker"] == after[0]["speaker"]):
                target = before[0]["speaker"]                      # a blip in the middle
            elif small and before is None and after and len(after) >= 3:
                target = after[0]["speaker"]                       # the first word or two
            elif small and after is None and before and len(before) >= 3:
                target = before[0]["speaker"]                      # the last word or two
            elif (run[0]["speaker"] != top and top_len / total >= SENTENCE_DOMINANCE
                  and words <= STRAY_MAX_WORDS and length < STRAY_MAX_SEC and not _voice_backs(run)):
                target = top                                       # a short slip in a sentence that is clearly one person's
            if target and target != run[0]["speaker"]:
                for x in run:
                    x["speaker"] = target
                changed = True
                break
        if not changed:
            return


def drop_phantom_speakers(rows: list[dict], word_speakers: set) -> list[dict]:
    """Remove "speakers" the diarizer invented from a cough or a click: no words, a moment of sound."""
    seconds: dict[str, float] = {}
    for r in rows:
        seconds[r["speaker"]] = seconds.get(r["speaker"], 0.0) + r["end"] - r["start"]
    ghosts = {s for s, sec in seconds.items() if s not in word_speakers and sec < PHANTOM_MAX_SEC}
    return [r for r in rows if r["speaker"] not in ghosts] if ghosts else rows


# --------------------------------------------------------------------------- building the voice track
# (engine side: needs numpy and the diarizer's voice model; everything above is plain Python)

def voice_scores(starts, vectors, rows: list[dict], exclusive: Optional[list[dict]], labels: list[str],
                 centroids=None, window: float = VOICE_WINDOW_SEC, hop: float = VOICE_HOP_SEC) -> Optional[dict]:
    """Turn window embeddings into a voice track.

    Each speaker's voiceprint is the average of the windows in which, according to the diarizer,
    that speaker was talking alone (the least typical fifth is left out). If a speaker has too
    few such windows, the diarizer's own centroid is used when given.
    """
    import numpy as np

    vectors = np.asarray(vectors, dtype=np.float64)
    if len(vectors) == 0:
        return None
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = np.where(norms > 0, vectors / np.maximum(norms, 1e-12), 0.0)
    unit = np.nan_to_num(unit)
    starts = np.asarray(starts, dtype=np.float64)

    step = 0.02                                               # timeline grid for "who is talking alone"
    size = int((float(starts[-1]) + window) / step) + 2

    def grid(rs: list[dict], label: Optional[str], other: bool = False):
        g = np.zeros(size, dtype=np.float64)
        for r in rs:
            if (r["speaker"] == label) != other:
                g[max(int(r["start"] / step), 0):min(int(r["end"] / step) + 1, size)] = 1.0
        return np.concatenate([[0.0], np.cumsum(g)])

    a = (starts / step).astype(int)
    b = np.minimum(((starts + window) / step).astype(int), size)
    width = np.maximum(b - a, 1)
    prints, used = [], []
    for k, label in enumerate(labels):
        own, others = grid(exclusive or rows, label), grid(rows, label, other=True)
        clean = np.where(((own[b] - own[a]) / width >= 0.9) & ((others[b] - others[a]) == 0))[0]
        print_ = None
        if len(clean) >= MIN_CLEAN_WINDOWS:
            c = unit[clean].mean(axis=0)
            sim = unit[clean] @ (c / max(np.linalg.norm(c), 1e-12))
            c = unit[clean[sim >= np.quantile(sim, 0.2)]].mean(axis=0)
            print_ = c
        elif centroids is not None and k < len(centroids):
            print_ = np.nan_to_num(np.asarray(centroids[k], dtype=np.float64))
        if print_ is not None and np.linalg.norm(print_) > 0:
            prints.append(print_ / np.linalg.norm(print_))
            used.append(label)
    if len(used) < 2:
        return None                                           # one voice: nothing to tell apart
    scores = unit @ np.stack(prints).T
    return {"window": window, "hop": hop, "speakers": used, "scores": np.round(scores, 3).tolist()}


def compute_voice_track(embed: Callable, audio, sample_rate: int, rows: list[dict],
                        exclusive: Optional[list[dict]], labels: list[str], centroids=None,
                        progress: Optional[Callable[[float], None]] = None, batch: int = 128) -> Optional[dict]:
    """Embed the whole recording in short overlapping windows and score them against each speaker.

    embed(batch) takes a float32 array (windows, samples) and returns (windows, dimensions).
    """
    import numpy as np

    size, step = int(VOICE_WINDOW_SEC * sample_rate), int(VOICE_HOP_SEC * sample_rate)
    if len(labels) < 2 or len(audio) < size + step:
        return None
    offsets = np.arange(0, len(audio) - size, step)
    vectors = []
    for i in range(0, len(offsets), batch):
        chunk = np.stack([audio[o:o + size] for o in offsets[i:i + batch]]).astype(np.float32)
        vectors.append(np.asarray(embed(chunk)))
        if progress:
            progress(min(i + batch, len(offsets)) / len(offsets) * 100.0)
    return voice_scores(offsets / sample_rate, np.concatenate(vectors), rows, exclusive, labels, centroids)
