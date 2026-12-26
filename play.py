"""Learn to play a song.  Run: streamlit run play.py"""
import base64
import json
import os
import re
import tempfile
from urllib.parse import quote_plus, urlencode
from urllib.request import Request, urlopen

import librosa
import numpy as np
import streamlit as st

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
OPEN_SHAPES = {"C": "x32010", "D": "xx0232", "E": "022100", "G": "320003",
               "A": "x02220", "Am": "x02210", "Dm": "xx0231", "Em": "022000"}


def guitar_frets(chord):
    """Frets from low E string to high e string."""
    if chord in OPEN_SHAPES:
        return list(OPEN_SHAPES[chord])
    minor = chord.endswith("m")
    root = NOTES.index(chord.rstrip("m"))
    e, a = (root - 4) % 12, (root - 9) % 12
    if e <= a:  # E-shape barre chord
        frets = [e, e + 2, e + 2, e if minor else e + 1, e, e]
    else:       # A-shape barre chord
        frets = ["x", a, a + 2, a + 2, a + 1 if minor else a + 2, a]
    return [str(f) for f in frets]


def guitar_tab(chord):
    frets = guitar_frets(chord)
    return "\n".join(f"{s}|--{f}--" for s, f in zip("eBGDAE", reversed(frets)))


def keyboard_notes(chord):
    root = NOTES.index(chord.rstrip("m"))
    third = 3 if chord.endswith("m") else 4
    return [NOTES[(root + i) % 12] for i in (0, third, 7)]


def bass_position(chord):
    root = NOTES.index(chord.rstrip("m"))
    e, a = (root - 4) % 12, (root - 9) % 12
    return ("E", e) if e <= a else ("A", a)


def piano(chord):
    """Draw one octave with a dot on each key to press."""
    on = keyboard_notes(chord)
    black = list(" " * 29)
    for white, note in ((0, "C#"), (1, "D#"), (3, "F#"), (4, "G#"), (5, "A#")):
        black[3 + 4 * white:5 + 4 * white] = "●●" if note in on else "██"
    white_keys = "CDEFGAB"
    top = "".join(black)
    bottom = "|" + "|".join(" ● " if n in on else "   " for n in white_keys) + "|"
    labels = " " + " ".join(f" {n} " for n in white_keys)
    return "\n".join([top, top, bottom, labels])


def bass_diagram(chord):
    string, fret = bass_position(chord)
    return "\n".join(f"{s}|--{fret if s == string else '-'}--" for s in "GDAE")


def drum_bars(drums, beat_times):
    """Split the drum grid into bars of 4 beats, each with its start time."""
    bars = []
    for i in range(len(drums["Kick  "]) // 16):
        rows = [f"{name} |{''.join(hits[i * 16:i * 16 + 16])}|" for name, hits in drums.items()]
        text = "\n".join(["        1   2   3   4"] + rows)
        bars.append({"t": float(beat_times[i * 4]), "d": f"Bar {i + 1}\n{text}"})
    return bars


def bass_tab(chords):
    lines = {s: f"{s}|" for s in "GDAE"}
    for chord in chords:
        string, fret = bass_position(chord)
        for s in "GDAE":
            lines[s] += (str(fret) if s == string else "").ljust(4, "-") + "|"
    return "\n".join(lines[s] for s in "GDAE")


def viterbi(scores, stay=0.6):
    """Pick the best chord path, so one odd beat does not change the chord."""
    n = scores.shape[1]
    move = np.full((n, n), np.log((1 - stay) / (n - 1)))
    np.fill_diagonal(move, np.log(stay))
    total, back = scores[0], []
    for row in scores[1:]:
        options = total[:, None] + move
        back.append(options.argmax(axis=0))
        total = options.max(axis=0) + row
    path = [int(total.argmax())]
    for pointers in reversed(back):
        path.append(int(pointers[path[-1]]))
    return path[::-1]


def key_chords(chroma_mean):
    """Guess the song's key and return the six common chords in it."""
    major = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    minor = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    scores = [np.corrcoef(np.roll(profile, i), chroma_mean)[0, 1]
              for profile in (major, minor) for i in range(12)]
    best = int(np.argmax(scores))
    root = best % 12 if best < 12 else (best + 3) % 12  # relative major
    return {NOTES[(root + i) % 12] + s for i, s in
            ((0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"))}


def find_chords(y, sr, beats):
    """Match the notes on each beat with chords, then smooth the result."""
    names, templates = [], []
    for i, note in enumerate(NOTES):
        for suffix, third in (("", 4), ("m", 3)):
            t = np.zeros(12)
            t[[i, (i + third) % 12, (i + 7) % 12]] = 1
            names.append(note + suffix)
            templates.append(t / np.linalg.norm(t))
    clean = librosa.effects.harmonic(y, margin=4)
    chroma = librosa.feature.chroma_cqt(
        y=clean, sr=sr, fmin=librosa.note_to_hz("C2"), n_octaves=5)
    edges = librosa.util.fix_frames(beats, x_min=0, x_max=chroma.shape[1])
    notes = np.array([np.median(chroma[:, a:b], axis=1)
                      for a, b in zip(edges[:-1], edges[1:])])
    notes /= np.linalg.norm(notes, axis=1, keepdims=True) + 1e-9
    in_key = key_chords(notes.mean(axis=0))
    bonus = np.array([0.08 if name in in_key else 0.0 for name in names])
    scores = (notes @ np.array(templates).T + bonus) * 10
    timeline = []
    for start, best in zip(edges[:-1], viterbi(scores)):
        if not timeline or timeline[-1][1] != names[best]:
            timeline.append((float(librosa.frames_to_time(start, sr=sr)), names[best]))
    return timeline


def find_drums(percussive, sr, beat_times):
    """Rough guess: low hits = kick, high hits = hi-hat, the rest = snare."""
    if len(beat_times) < 2:
        return None
    steps = np.concatenate([np.linspace(a, b, 4, endpoint=False)
                            for a, b in zip(beat_times[:-1], beat_times[1:])])
    grid = {k: ["-"] * len(steps) for k in ("Hi-hat", "Snare ", "Kick  ")}
    spec = np.abs(librosa.stft(percussive))
    freqs = librosa.fft_frequencies(sr=sr)
    for frame in librosa.onset.onset_detect(y=percussive, sr=sr):
        t = librosa.frames_to_time(frame, sr=sr)
        if t < steps[0] or t > steps[-1]:
            continue
        power = (spec[:, frame:frame + 4] ** 2).sum(axis=1)
        total = power.sum() + 1e-9
        if power[freqs < 150].sum() / total > 0.4:
            drum = "Kick  "
        elif power[freqs > 5000].sum() / total > 0.4:
            drum = "Hi-hat"
        else:
            drum = "Snare "
        grid[drum][int(np.argmin(np.abs(steps - t)))] = "x"
    return grid


def load_verified(title):
    """Read hand-checked chords from chords/<song name>.txt, if it exists."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chords", title + ".txt")
    if not os.path.exists(path):
        return []
    flats = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
    timeline = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                time, chord = line.split()
                minutes, seconds = time.split(":")
                minor = "m" if chord.endswith("m") else ""
                root = chord[:-1] if minor else chord
                root = flats.get(root, root)
                if root not in NOTES:
                    raise ValueError
                timeline.append((int(minutes) * 60 + float(seconds), root + minor))
            except ValueError:
                st.warning(f"Skipped this line: {line.strip()}")
    return sorted(timeline)


def live_player(data, mime, timeline, bars):
    """Audio player that shows the current chord while the song plays."""
    items = [{"t": t, "c": c, "g": guitar_tab(c), "b": bass_diagram(c),
              "k": piano(c) + "\n" + " + ".join(keyboard_notes(c))} for t, c in timeline]
    page = """
<style>
 body{font-family:sans-serif;margin:0;padding:12px;background:#111827;color:#fff;
      border-radius:12px;text-align:center}
 audio{width:100%} #now{font-size:64px;font-weight:bold;color:#4ade80}
 .box{display:inline-block;vertical-align:top;background:#1f2937;border-radius:10px;
      margin:6px;padding:8px 14px}
 pre{text-align:left;font-size:14px;line-height:1.3;margin:6px 0}
</style>
<audio id="a" controls src="data:MIME;base64,AUDIO"></audio>
<div id="now">-</div><div id="next"></div>
<div class="box">Guitar<pre id="g"></pre></div>
<div class="box">Keyboard<pre id="k"></pre></div>
<div class="box">Bass<pre id="b"></pre></div>
<div class="box">Drums<pre id="d">-</pre></div>
<script>
const bars = BARS, chords = CHORDS, audio = document.getElementById("a");
const put = (id, text) => document.getElementById(id).textContent = text;
let shown = -2;
setInterval(() => {
  let bar = null;
  for (const x of bars) if (x.t <= audio.currentTime) bar = x;
  put("d", bar ? bar.d : "-");
  let i = -1;
  while (i + 1 < chords.length && chords[i + 1].t <= audio.currentTime) i++;
  if (i === shown) return;
  shown = i;
  const c = chords[i], n = chords[i + 1];
  put("now", c ? c.c : "-");
  put("next", n ? "Next: " + n.c : "");
  put("g", c ? c.g : "");
  put("k", c ? c.k : "");
  put("b", c ? c.b : "");
}, 100);
</script>"""
    page = (page.replace("MIME", mime).replace("CHORDS", json.dumps(items))
            .replace("BARS", json.dumps(bars)).replace("AUDIO", base64.b64encode(data).decode()))
    if hasattr(st, "iframe"):
        st.iframe(page, height=640)
    else:  # older Streamlit versions
        import streamlit.components.v1 as components
        components.html(page, height=640)


def clean_title(title):
    """Remove extras like (MP3_160K) or (2011 Remaster) from a file name."""
    return re.sub(r"\(.*?\)|\[.*?\]", "", title).replace("_", " ").strip()


@st.cache_data(show_spinner=False, ttl=3600)
def wiki_about(title):
    """First few sentences of the song's Wikipedia page, if one matches."""
    name = clean_title(title)
    query = urlencode({
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": name + " song", "gsrlimit": 5, "prop": "extracts|info",
        "inprop": "url", "exintro": 1, "explaintext": 1, "exsentences": 3,
        "exlimit": "max"})
    request = Request("https://en.wikipedia.org/w/api.php?" + query,
                      headers={"User-Agent": "StudentMusicProject/1.0"})
    with urlopen(request, timeout=8) as reply:
        pages = json.load(reply).get("query", {}).get("pages", {})
    for page in sorted(pages.values(), key=lambda x: x["index"]):
        heading = page["title"].split(" (")[0].lower()
        text = page.get("extract", "")
        if heading in name.lower() and ("song" in text or "single" in text):
            return text, page["fullurl"]
    return None


def show_about(title):
    st.subheader("About this song")
    try:
        found = wiki_about(title)
    except Exception:
        st.write("Couldn't reach Wikipedia. Check your internet connection.")
        return
    if found:
        st.write(found[0])
        st.caption(f"Source: [Wikipedia]({found[1]})")
    else:
        st.write("No matching page found. Try naming the file 'Artist - Song.mp3'.")


@st.cache_data(show_spinner="Listening to the song...")
def analyse(data, suffix):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data)
    try:
        y, sr = librosa.load(f.name, sr=22050)
    finally:
        os.remove(f.name)
    harmonic, percussive = librosa.effects.hpss(y)
    tempo, beats = librosa.beat.beat_track(y=percussive, sr=sr)
    beat_times = librosa.frames_to_time(beats, sr=sr)
    return (float(np.atleast_1d(tempo)[0]), find_chords(harmonic, sr, beats),
            find_drums(percussive, sr, beat_times), beat_times.tolist())


def main():
    st.title("Learn to play a song")
    song = st.file_uploader("Upload a song", type=["mp3", "wav"])
    if not song:
        return
    title = os.path.splitext(song.name)[0]
    st.link_button("Find chords for this song online",
                   "https://www.google.com/search?q=" + quote_plus(title + " chords"))
    show_about(title)
    tempo, timeline, drums, beat_times = analyse(song.getvalue(), os.path.splitext(song.name)[1])
    st.caption(f"Tempo about {tempo:.0f} BPM. All results are estimates, so check by ear.")
    verified = load_verified(title)
    if verified:
        timeline = verified
        st.success("Showing verified chords (entered by hand).")
    else:
        st.info("Showing estimated chords (detected from the audio).")
    mime = "audio/wav" if song.name.lower().endswith(".wav") else "audio/mpeg"
    live_player(song.getvalue(), mime, timeline,
                drum_bars(drums, beat_times) if drums else [])
    used = list(dict.fromkeys(name for _, name in timeline))
    guitar, keys, bass, drum_tab = st.tabs(["Guitar", "Keyboard", "Bass", "Drums"])

    with st.expander("Chord timeline", expanded=True):
        st.dataframe([{"time": f"{int(t // 60)}:{int(t % 60):02d}", "chord": c}
                      for t, c in timeline], hide_index=True)

    with guitar:
        cols = st.columns(4)
        for i, chord in enumerate(used):
            cols[i % 4].markdown(f"**{chord}**")
            cols[i % 4].code(guitar_tab(chord), language=None)
    with keys:
        cols = st.columns(2)
        for i, chord in enumerate(used):
            cols[i % 2].markdown(f"**{chord}**: {' + '.join(keyboard_notes(chord))}")
            cols[i % 2].code(piano(chord), language=None)
    with bass:
        st.write("A simple bass line: play the root note of each chord, in order.")
        cols = st.columns(4)
        for i, chord in enumerate(used):
            cols[i % 4].markdown(f"**{chord}**")
            cols[i % 4].code(bass_diagram(chord), language=None)
        st.write("The whole song in order:")
        names = [c for _, c in timeline]
        for i in range(0, len(names), 8):
            st.code("  ".join(f"{c:<3}" for c in names[i:i + 8]) + "\n"
                    + bass_tab(names[i:i + 8]), language=None)
    with drum_tab:
        if not drums:
            st.write("No clear beat found.")
        else:
            total = len(drums["Kick  "])
            bar = st.number_input("Start at bar", 1, max(1, total // 16), 1)
            for start in range((bar - 1) * 16, min((bar + 7) * 16, total), 32):
                st.code("\n".join(
                    f"{name} |" + "".join(hits[start:start + 16]) + "|"
                    + "".join(hits[start + 16:start + 32]) + "|"
                    for name, hits in drums.items()), language=None)


if __name__ == "__main__":
    main()
