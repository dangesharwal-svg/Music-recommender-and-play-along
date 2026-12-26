"""Turns a song into 67 numbers that a model can learn from."""
import numpy as np
import librosa


def extract(path):
    y, sr = librosa.load(path, duration=30)  # y = sound samples, sr = samples per second
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)          # tone colour
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)            # notes / harmony
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)    # brightness
    rms = librosa.feature.rms(y=y)                              # loudness
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)              # beats per minute
    tempo = float(np.atleast_1d(tempo)[0])
    vector = np.hstack([mfcc.mean(1), mfcc.std(1), chroma.mean(1),
                        centroid.mean(), centroid.std(),
                        rms.mean(), rms.std(), tempo])
    info = {"tempo": round(tempo), "brightness_hz": round(float(centroid.mean()))}
    return vector, info
