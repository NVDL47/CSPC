import os
import numpy as np
import pandas as pd

VP, VS = 6.2, 3.6

def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real

def envelope(x, fs, win_s):
    w = int(win_s * fs)
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

def analyse(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    Z, N, E = (d[c].to_numpy() for c in ["Z", "N", "E"])
    fs = 1 / (t[1] - t[0])
    Zc = bandpass(Z, fs, 0.5, 10)
    H = np.sqrt(bandpass(N, fs, 0.5, 10) ** 2 + bandpass(E, fs, 0.5, 10) ** 2)
    envZ, envH = envelope(Zc, fs, 0.5), envelope(H, fs, 0.5)
    tP = t[np.argmax(envZ > 0.05 * envZ.max())]
    i0 = np.searchsorted(t, tP + 2)
    tS = t[i0 + np.argmax(envH[i0:] > 0.10 * envH.max())]
    R = (tS - tP) / (1 / VS - 1 / VP)
    PGV = np.sqrt(N ** 2 + E ** 2).max() * 100
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55
    return {"file": os.path.basename(csv_file), "tP_s": tP, "tS_s": tS, "R_km": R, "origin_s": tP - R / VP, "PGV_cm_s": PGV, "M": M}

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    rows = [analyse(f"data/seismogram_{k}.csv") for k in "AB"]
    ev = pd.DataFrame(rows)
    ev.to_csv("results/events.csv", index=False)
    print(ev.round(2)) 