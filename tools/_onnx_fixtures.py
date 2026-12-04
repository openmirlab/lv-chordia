"""Licensed/canonical verification inputs for the independent LV export gate.

Reads: existing bundled test input and verified public-domain/CC-BY source files.
No source media or generated feature/probability arrays enter model publication.
"""
from pathlib import Path
import hashlib
import numpy as np
import librosa
import soundfile as sf

SOURCES = (
    ("orchestra_36", "Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_(string_orchestra).hq.ogg",
     "8e93ff0182a93168b15346c497b164cb49d2a97bf1e987a1149ea579e914532e", "Public Domain Mark 1.0"),
    ("karissa_36", "Karissa_Hobbs_-_Lets_Go_Fishin.ogg",
     "27b3667c396c1831511aa3c415fcf582b6e8be560cafb844c5b67b76b72c1cb3", "CC BY 3.0"),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixtures(repo, cache, additional_audio=(), diagnostic_case=None):
    """Yield the full approved seven-case gate; optional inputs only add gates."""
    source = repo / "tests/fixtures/yellow.wav"
    raw, rate = sf.read(source, dtype="float32", always_2d=True)
    music = librosa.resample(raw.mean(axis=1), orig_sr=rate, target_sr=22050).astype(np.float32)
    cases = []
    for name, seconds in [("music_6", 6), ("music_12", 12), ("music_36", 36),
                          ("music_tail_18", 18), ("music_300", 300)]:
        pcm = np.resize(music, seconds * 22050)
        if name == "music_tail_18":
            pcm[12 * 22050:] = 0
        cases.append((name, pcm, {"source": "existing package regression fixture", "repeat": seconds > len(music)/22050}))
    for name, filename, expected, license_name in SOURCES:
        path = cache / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing verification source: {path}; download https://librosa.org/data/audio/{filename}")
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Verification source SHA256 mismatch: {filename}")
        pcm, _ = librosa.load(path, sr=22050, mono=True)
        pcm = np.ascontiguousarray(pcm[:36 * 22050], dtype=np.float32)
        if len(pcm) != 36 * 22050:
            raise ValueError("Verification source is shorter than 36 seconds")
        cases.append((name, pcm, {"url": f"https://librosa.org/data/audio/{filename}",
                                 "sha256": expected, "license": license_name,
                                 "license_url": "https://librosa.org/data/audio/" + filename.replace(".hq.ogg", ".txt").replace(".ogg", ".txt")}))
    for index, path in enumerate(additional_audio):
        pcm, _ = librosa.load(path, sr=22050, mono=True)
        cases.append((f"additional_{index}", np.ascontiguousarray(pcm, dtype=np.float32),
                      {"source": "additional caller-supplied verification input", "sha256": digest(Path(path).read_bytes())}))
    if diagnostic_case:
        pcm = np.zeros(6 * 22050, np.float32) if diagnostic_case == "silence" else np.resize(music, 6 * 22050) * 1e-5
        cases.insert(0, ("known_" + diagnostic_case, pcm, {"source": "known-limit numeric refusal control"}))
    for name, pcm, source in cases:
        if len(pcm) < 2 or not np.isfinite(pcm).all():
            raise ValueError(f"Invalid verification PCM: {name}")
        yield name, pcm, source
