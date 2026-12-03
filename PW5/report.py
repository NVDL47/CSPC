import pandas as pd

ev = pd.read_csv("results/events.csv")
lines = [f"{r['file']}: P at {r['tP_s']:.1f} s, S at {r['tS_s']:.1f} s, " f"distance {r['R_km']:.0f} km, PGV {r['PGV_cm_s']:.2f} cm/s, " f"magnitude {r['M']:.2f}." for _, r in ev.iterrows()]
lines.append(f"Closer: {ev.loc[ev['R_km'].idxmin(), 'file']}. " f",Stronger: {ev.loc[ev['M'].idxmax(), 'file']}.")
with open("results/report.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n") 