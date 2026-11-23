import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram

from analyse import bandpass, envelope, analyse, VP, VS

os.makedirs("results", exist_ok=True)

d = pd.read_csv("data/seismogram_A.csv")
print(d.columns.tolist(), len(d))
t = d["time_s"].to_numpy()
Z, N, E = (d[c].to_numpy() for c in ["Z", "N", "E"])
fs = 1 / (t[1] - t[0])
print("fs =", fs, "Hz, duration =", t[-1] - t[0], "s")


def plot3(tmax, name, marks=()):
    sel = slice(None) if tmax is None else slice(0, int(tmax * fs))
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
    for a, x, lab in zip(ax, [Z, N, E], ["Z", "N", "E"]):
        a.plot(t[sel], x[sel] * 1000, lw=0.5)
        a.set_ylabel(f"{lab} (mm/s)")
        for m, c in marks:
            a.axvline(m, color=c, ls="--")
    ax[-1].set_xlabel("time (s)")
    fig.savefig(f"results/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


plot3(None, "step1_record")
plot3(60, "step1_first60s")
print("largest |Z| = %.3f mm/s, quiet part (first 60 s) = %.4f mm/s" % (np.abs(Z).max() * 1000, np.abs(Z[:int(60 * fs)]).max() * 1000))

def spectrum(x, fs):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1 / fs)
    return f, np.abs(X) / len(x) * 2


f, A = spectrum(Z, fs)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(A);     ax[0].set_xlabel("array index");      ax[0].set_ylabel("amplitude (m/s)")
ax[1].plot(f, A);  ax[1].set_xlabel("frequency (Hz)");   ax[1].set_ylabel("amplitude (m/s)")
fig.savefig("results/step2a_index_vs_freq.png", dpi=150, bbox_inches="tight")
plt.close(fig)

n = int(60 * fs)
fq, Aq = spectrum(Z[:n], fs)
fig, ax = plt.subplots()
ax.loglog(fq[fq > 0], Aq[fq > 0], label="first 60 s (noise)")
ax.loglog(f[f > 0], A[f > 0], label="whole record", alpha=0.7)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("amplitude (m/s)"); ax.legend()
fig.savefig("results/step2b_spectra.png", dpi=150, bbox_inches="tight")
plt.close(fig)

pos = fq > 0
print("quiet-noise peak at %.2f Hz" % fq[pos][np.argmax(Aq[pos])])

edges = np.logspace(np.log10(0.05), np.log10(40), 15)
print("band (Hz)        quiet      whole      ratio")
for lo, hi in zip(edges[:-1], edges[1:]):
    mq, mw = (fq > lo) & (fq <= hi), (f > lo) & (f <= hi)
    aq, aw = Aq[mq].mean(), A[mw].mean()
    print(f"{lo:6.2f}-{hi:6.2f}   {aq:9.2e}  {aw:9.2e}  {aw / aq:8.1f}")

print("round trip ok:", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))

Zc = bandpass(Z, fs, 0.5, 10)
Nc, Ec = bandpass(N, fs, 0.5, 10), bandpass(E, fs, 0.5, 10)
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
ax[0].plot(t, Zc * 1000, lw=0.5);        ax[0].set_ylabel("filtered Z (mm/s)")
ax[1].plot(t, (Z - Zc) * 1000, lw=0.5);  ax[1].set_ylabel("removed (mm/s)")
ax[1].set_xlabel("time (s)")
fig.savefig("results/step3_filtered_removed.png", dpi=150, bbox_inches="tight")
plt.close(fig)

H = np.sqrt(Nc**2 + Ec**2)
envZ, envH = envelope(Zc, fs, 0.5), envelope(H, fs, 0.5)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
seg = slice(int(100 * fs), int(125 * fs))
ymax = 1.5 * envZ[seg].max() * 1000
for w in [0.05, 0.5, 5]:
    e = envelope(Zc, fs, w) * 1000
    ax[0].plot(t, e, label=f"{w} s")
    ax[1].plot(t, e, label=f"{w} s")
ax[1].set_xlim(100, 125); ax[1].set_ylim(0, ymax)
ax[0].set_title("whole record"); ax[1].set_title("zoom on the P arrival")
for a in ax:
    a.set_xlabel("time (s)"); a.set_ylabel("envelope of Z (mm/s)")
ax[1].legend()
fig.savefig("results/step4_envelopes_zoom.png", dpi=150, bbox_inches="tight")
plt.close(fig)

for w in [0.05, 0.5, 5]:
    e = envelope(Zc, fs, w)
    print(f"window {w} s -> tP = {t[np.argmax(e > 0.05 * e.max())]:.2f} s")

tP = t[np.argmax(envZ > 0.05 * envZ.max())]
i0 = np.searchsorted(t, tP + 2)
tS = t[i0 + np.argmax(envH[i0:] > 0.10 * envH.max())]
pk, _ = find_peaks(envH)
t_peak = t[pk[np.argmax(envH[pk])]]
print("tP = %.2f  tS = %.2f  time of horizontal max = %.2f" % (tP, tS, t_peak))
plot3(None, "step5_picks", marks=[(tP, "r"), (tS, "g"), (t_peak, "k")])

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, envZ * 1000, label="Z envelope (0.5 s)")
ax.plot(t, envH * 1000, label="horizontal envelope (0.5 s)")
ax.axhline(0.05 * envZ.max() * 1000, color="C0", ls=":", label="5 % of Z max")
ax.axhline(0.10 * envH.max() * 1000, color="C1", ls=":", label="10 % of horizontal max")
ax.axvline(tP, color="r", ls="--"); ax.axvline(tS, color="g", ls="--")
ax.set_xlabel("time (s)"); ax.set_ylabel("envelope (mm/s)"); ax.legend()
fig.savefig("results/step5_envelopes_picks.png", dpi=150, bbox_inches="tight")
plt.close(fig)

R = (tS - tP) / (1 / VS - 1 / VP)
print("R = %.1f km, origin time = %.2f s, 1 s error in tS -> %.1f km" % (R, tP - R / VP, 1 / (1 / VS - 1 / VP)))

fsp, tsp, S = spectrogram(Z, fs=fs, nperseg=256)
fig, ax = plt.subplots(figsize=(10, 4))
m = ax.pcolormesh(tsp, fsp, 10 * np.log10(S + 1e-30), shading="auto")
ax.set_ylim(0, 10); ax.set_xlabel("time (s)"); ax.set_ylabel("frequency (Hz)")
fig.colorbar(m, label="power (dB)")
fig.savefig("results/step7_spectrogram.png", dpi=150, bbox_inches="tight")
plt.close(fig)

PGV = np.sqrt(N**2 + E**2).max() * 100
M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55
print("PGV = %.3f cm/s, M = %.2f" % (PGV, M))

rA = analyse("data/seismogram_A.csv")
rB = analyse("data/seismogram_B.csv")
print(pd.DataFrame([rA, rB]).round(2).to_string(index=False))

dB = pd.read_csv("data/seismogram_B.csv")
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, c in zip(ax, ["Z", "N", "E"]):
    a.plot(dB["time_s"], dB[c] * 1000, lw=0.5)
    a.axvline(rB["tP_s"], color="r", ls="--")
    a.axvline(rB["tS_s"], color="g", ls="--")
    a.set_ylabel(f"{c} (mm/s)")
ax[-1].set_xlabel("time (s)")
fig.savefig("results/step9_picks_B.png", dpi=150, bbox_inches="tight")
plt.close(fig)