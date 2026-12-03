import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

from analyse import bandpass, envelope

os.makedirs("results", exist_ok=True)

CSV = "data/phone_raw.csv"
HEIGHTS = np.array([0.10, 0.20, 0.30])
MASS = 0.5
G = 9.81
T_END = 40
LO, HI = 20.0, 150.0
ENV_WIN = 0.1
QUIET = 10
MIN_GAP = 2.0
THRESH = 3

d = pd.read_csv(CSV)
print(d.columns.tolist(), len(d))
t_raw = d["Time (s)"].to_numpy()
a_raw = d["Acceleration z (m/s^2)"].to_numpy()
keep = t_raw <= T_END
t_raw, a_raw = t_raw[keep], a_raw[keep]

dt = np.diff(t_raw)
print("spacing: median %.5f s, min %.5f s, max %.5f s" % (np.median(dt), dt.min(), dt.max()))
fs = 1 / np.median(dt)
t = np.arange(t_raw[0], t_raw[-1], 1 / fs)
a = np.interp(t, t_raw, a_raw)
print("even grid: fs = %.1f Hz, %d samples, mean = %.3f m/s2 (gravity)" % (fs, len(t), a.mean()))

def spectrum(x):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    amp = np.abs(X) / len(x) * 2
    amp[0] /= 2
    return f, amp

f, amp = spectrum(a)
print("amplitude at 0 Hz = %.2f m/s2" % amp[0])
quiet = t < t[0] + QUIET
fq, ampq = spectrum(a[quiet])

fig, ax = plt.subplots()
ax.loglog(fq[fq > 0], ampq[fq > 0], label="first %d s (noise)" % QUIET, alpha=0.7)
ax.loglog(f[f > 0], amp[f > 0], label="whole record", alpha=0.7)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("amplitude (m/s2)"); ax.legend()
fig.savefig("results/phone_spectrum.png", dpi=150, bbox_inches="tight")
plt.close(fig)

edges = [0.5, 1, 2, 5, 10, 20, 40, 80, 150, fs / 2]
print("band (Hz)         quiet      whole      ratio")
for lo, hi in zip(edges[:-1], edges[1:]):
    mq, mw = (fq > lo) & (fq <= hi), (f > lo) & (f <= hi)
    print(f"{lo:6.1f}-{hi:6.1f}   {ampq[mq].mean():9.2e}  {amp[mw].mean():9.2e}  {amp[mw].mean() / ampq[mq].mean():7.1f}")

HI = min(HI, 0.45 * fs)
af = bandpass(a, fs, LO, HI)
env = envelope(af, fs, ENV_WIN)

noise = env[quiet].max()
pk_all, _ = find_peaks(env, height=THRESH * noise, distance=int(MIN_GAP * fs))
print("noise level %.3f m/s2; peaks above %d x noise at t =" % (noise, THRESH), np.round(t[pk_all], 1), "with envelope", np.round(env[pk_all], 2))

n = len(HEIGHTS)
pk = pk_all
if len(pk_all) > n:
    best = np.sort(np.argsort(env[pk_all])[-n:])
    pk = pk_all[best]
    gone = np.setdiff1d(pk_all, pk)
    print("more peaks than drops: kept the %d largest, discarded t =" % n, np.round(t[gone], 1), "(envelope", np.round(env[gone], 2), ")")

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
ax[0].plot(t, a, lw=0.5);     ax[0].set_ylabel("raw z (m/s2)")
ax[1].plot(t, af, lw=0.4, label="filtered %.0f-%.0f Hz" % (LO, HI))
ax[1].plot(t, env, lw=1, label="envelope")
ax[1].plot(t[pk_all], env[pk_all], "x", color="gray", label="all peaks above threshold")
ax[1].plot(t[pk], env[pk], "rv", label="drops used")
ax[1].set_ylabel("m/s2"); ax[1].set_xlabel("time (s)"); ax[1].legend()
fig.savefig("results/phone_record.png", dpi=150, bbox_inches="tight")
plt.close(fig)

if len(pk) != n:
    raise SystemExit("detected %d peaks but expected %d drops: look at results/phone_record.png and adjust LO, HI, ENV_WIN or THRESH" % (len(pk), n))

A = env[pk]
Mphone = np.log10(A / A[0])
E = MASS * G * HEIGHTS
table = pd.DataFrame({"drop_time_s": t[pk], "height_m": HEIGHTS, "energy_J": E, "A_m_s2": A, "M_phone": Mphone, "M_if_A_prop_sqrtE": 0.5 * np.log10(E / E[0])})
print(table.round(3).to_string(index=False))
table.to_csv("results/phone_drops.csv", index=False)

slope, intercept = np.polyfit(np.log10(E), Mphone, 1)
print("slope of M_phone against log10(E): %.2f" % slope)

fig, ax = plt.subplots()
ax.plot(np.log10(E), Mphone, "o", label="measured")
x = np.linspace(np.log10(E).min(), np.log10(E).max(), 20)
ax.plot(x, slope * x + intercept, "--", label=f"fit, slope = {slope:.2f}")
ax.set_xlabel("log10 of drop energy m g h (J)"); ax.set_ylabel("M_phone"); ax.legend()
fig.savefig("results/phone_magnitude.png", dpi=150, bbox_inches="tight")
plt.close(fig)