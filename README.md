# CSPC - Computer Science for Physics and Chemistry
My coursework repository. Each practical is under PW<n>/Lab <X>/.
## Setup
Create the environment for a given lab:
	conda env create -f PW<n>/Lab\ <X>/environment.yml
	conda activate cspc
---
## PW1 - Lab A: Reproducible Foundations
**What I built:**
- Created a reproducible conda enviroment, made a .gitignore file, and also added a a file called speed.py to measure how much NumPy is faster.
**Speed comparison (loop vs NumPy):**
- loop : 2.892582396999387 s
- numpy : 0.0002968560002045706 s
- speed-up: 9744.059055589374 x faster
**Tests:** all passing: yes
**Conclusion:**
- Everything worked as expected. I learned how to use git branches, and merging them to create a digital lab environment, and also how to use NumPy to have more efficient codes in the future. Faced no major problem.
---
## PW1 - Lab B: Data, Plotting, and Automation
**What I built:**
- Read observed radioactive decay data from `decay_observed.csv` and compared it against the analytical decay law `N(t) = N0 * exp(-LAMBDA * t)`, using `LAMBDA = 0.3` and the first observed count as `N0`. Plotted both side by side in `figure.png` using a shared-axis subplot in `plot.py`.
- Automated the figure generation with a `Snakefile`, so that running `snakemake --cores 1 figure.png` regenerates `figure.png` from `decay_observed.csv` only when needed, using `plot.py`.
**Result:**
- The observed data follows the same overall exponential decay trend as the analytical curve, although the observed values do not match it exactly.
**Tests:** Snakemake correctly skipped re-running when no inputs changed, and rebuilt `figure.png` when the file was deleted: yes
**Conclusion:**
- Everything worked as expected. I learned how to read CSV data with NumPy, build comparison plots with Matplotlib, and use Snakemake to automate a small pipeline so outputs stay in sync with their inputs. Faced no major problem.
---
## PW2 - Lab A: Motion from Tracking Data
**What I built:**
- Read noisy free-fall position data from `freefall.csv` (time, height) in `analysis.py`, then used `np.gradient` twice to compute velocity from position and acceleration from velocity.
- Integrated the acceleration back up with `cumulative_trapezoid` (adding the starting value each time) to recover velocity and then position, and compared the recovered position to the original measurements.
- Plotted position, velocity, and acceleration as three stacked panels sharing the time axis in `motion.png`, with a dashed line at -9.81 on the acceleration panel.
**Result:**
- Mean acceleration: -8.57968750000008 m/s² (expected = -9.81), with a standard deviation of 28.71612572170628 m/s² (min -> -73.32499999999908, max -> 54.47499999999985).
**Noise observation:**
- Taking the derivative amplifies the noise. So even though the original data seemed to be smooth, obtained acceleration was noisy.
**What integrating back showed:**
- Integrating back somewhat cancels out the noise. It smoothes out the noise.
**Bonus (2D trajectory):** Read trajectory.csv and plotted the 2D path (x vs y), which looked like an infinity symbol that is squished. Recorded velocity almost makes a rectangle.
**Conclusion:**
- Everything worked as expected. I learned how to differentiate and integrate with NumPy and SciPy.
---
## PW2 - Lab B: Optimization in Chemistry
**What I built:**
- In `warmup.py`, minimised the easy function f(x) = (x-3)² + 1 and the harder function g(x) = x⁴ - 3x² + x + 5 with three methods: gradient descent by hand, `newton` applied to the derivative, and `minimize` with SLSQP. For g, I ran each from x0 = 0 and x0 = 2, and checked the sign of g'' at Newton's answer.
- In `kinetics.py`, read `kinetics.csv` (time, concentration), wrote `total_error(k)` as the sum of squared differences from C0·e^(-kt), and minimised it with SLSQP (bounds 0 to 5, start 0.5). Plotted the measured points with the fitted curve in `kinetics.png`.
- In `equilibrium.py`, wrote `k_imbalance(x)` for H2 + I2 ⇌ 2 HI (K = 15.6) and solved it two ways: `newton` root-finding, and SLSQP minimising `k_imbalance(x)**2`. Plotted H2, I2 and HI against the extent x, with the equilibrium marked, in `equilibrium.png`.
- (Bonus) In `titration.py`, read `titration.csv` (volume, pH), computed the slope with `np.gradient`, and found its maximum with `np.argmax`. Plotted the pH curve and its slope side by side in `titration.png`.
**Part 2 - Comparing the methods:**
- On f(x) = (x-3)² + 1, all three methods reached x approx. 3 from x0 = 0. The function is convex, so they agree easily.
- On g(x), the methods disagreed. From x0 = 0, gradient descent and SLSQP reached the global minimum at x approx. -1.307 (g approx. 1.49). Newton instead reached x approx. 0.170, where g'' < 0, so it is a maximum, not a minimum.
- From x0 = 2, all three methods reached the local minimum at x approx. 1.137 (g approx. 3.93), which is higher than the global minimum.
- So the starting point decides which stationary point is found, and Newton only finds a point where g' = 0, which may be a maximum.
**Part 3 - Reaction rate:**
- Fitted rate constant: k = 0.2617613705507395 (expected approx. 0.25). The fitted curve passes through the measured points.
**Part 4 - Equilibrium:**
- Newton gave x = 0.6638476669609822 and SLSQP gave x = 0.6638476594110035. They agree (x is approximately 0.664).
- Equilibrium amounts: H2 = I2 = 0.3361523330390178 mol (approx. 0.336) and HI = 1.3276953339219644 mol (approx. 1.328).
- In the plot, the reactants fall and the product rises as x increases, and the equilibrium line sits at x approx. 0.664.
**Bonus - Titration:**
- Equivalence point: 50.0 mL, where the pH curve jumps and its slope peaks.
**Conclusion:**
- Everything worked as expected. Gradient descent, Newton and SLSQP all work on an easy problem, but on a complicated landscape the start point and the algorithm matter. I also saw that optimisation shows up across chemistry: curve fitting, solving for equilibrium, and finding where a curve is steepest.
---
## PW3 - Data, Distributions, Testing, and Causation
**What I built:**
- In `mechanics.py`, loaded `heart.csv` (Cleveland, UCI/Kaggle) with pandas, plotted the distributions of `age`, `chol`, `trestbps` and `thalach` in `distributions.png`, and checked normality with Q-Q plots (`qqplots.png`) and the Shapiro-Wilk test.
- In `heart_tests.py`, compared `thalach` between disease and healthy patients, computed the mean plus-mius uncertainty for each group (`thalach_means.png`), and measured the age/`thalach` relationship (`age_thalach.png`).
- In `chemicals.py`, correlated benzene and cadmium with malignancy, then repeated it within a narrow `pollution_index` band and as a partial correlation (`chemicals.png`).
**Normality verdicts (Session 1):**
- age: approximately normal (skew = -0.21, excess kurtosis = -0.53, Shapiro p = 0.006)
- chol: not normal (skew = 1.13, excess kurtosis = 4.40, Shapiro p = 5.9e-09)
- trestbps: not normal (skew = 0.70, excess kurtosis = 0.85, Shapiro p = 1.8e-06)
- thalach: not normal, mildly left-skewed (skew = -0.53, excess kurtosis = -0.07, Shapiro p = 7.0e-05)
- Reasoning: Shapiro-Wilk rejects normality for all four, but with 303 patients it also flags tiny deviations. For age the skew and kurtosis are small, so I treat it as roughly normal. chol is strongly right-skewed with heavy tails (max 564), and trestbps is right-skewed. thalach is clearly but moderately skewed to the left.
**Heart rate comparison:**
- Mean thalach: disease = 139.3 (plus-mius 1.9 SEM), healthy = 158.4 (plus-minus 1.5 SEM).
- Test used: Mann-Whitney U, because thalach is not normal. Result: U = 5806.5, p = 1.9e-13. Welch t-test as a cross-check: t = -7.86, p = 9.1e-14.
- Conclusion: the groups differ. Disease patients reach about 19 bpm lower maximum heart rate. The 95% CIs (135.5-143.0 vs 155.4-161.3) do not overlap, which agrees with the test.
**Age vs heart rate:**
- Pearson r = -0.39, Spearman rho = -0.39. Older patients tend to have a lower maximum heart rate (a moderate negative relationship).
**Chemical mystery:**
- Naive: benzene r = 0.38, cadmium r = 0.88, so cadmium appears to be the cause.
- Cadmium is almost perfectly correlated with `pollution_index` (r = 0.98), while benzene is not (r = 0.05).
- After restricting `pollution_index` to 45-55: benzene r = 0.66, cadmium r = -0.04. With pollution removed by regression, benzene r = 0.75 and cadmium r = 0.01.
- Pollution drives cadmium, so cadmium's association with malignancy was a confounding effect. The real cause is benzene, because its association survives when pollution is held fixed, while cadmium's drops to about 0.
**Bonus:**
- Entropy of `target` = 0.995 bits (max 1), with 54% healthy and 46% disease, so the column is almost perfectly balanced and hard to guess.
**Conclusion:**
- Everything worked as expected. Also, Correlation is not causation. And, the test must match the data.
---
## PW4 - Machine Learning: Supervised and Unsupervised
**What I built:**
- In `fetch_concrete.py`, downloaded the UCI concrete data with `ucimlrepo`, renamed the columns and saved `data/concrete.csv`.
- In `sessionA.py`, cleaned and split the data, fitted linear and polynomial regressions, KNN and tree classifiers, and computed metrics, thresholds and feature importances (`A2_scatter.png`, `A4_residuals.png`, `A6_knn_K.png`, `A6_tree_depth.png`, `A8_importance.png`, `A_metrics.csv`, `A_bonus.csv`).
- In `sessionB.py`, ran PCA and K-Means on the wine data and compared the clusters with the cultivars (`B3_scree.png`, `B3_pc1_pc2.png`, `B4_elbow.png`, `B5_clusters.png`, `B_agreement.csv`).
- In `Snakefile`, chained `fetch`, `session_a` and `session_b`, so `snakemake --cores 1` rebuilds everything.
**Concrete data and cleaning:**
- Inputs: cement, slag, ash, water, superplastic, coarse_agg, fine_agg (kg/m3) and age (days); target strength (MPa). 1030 rows, 25 duplicates, 0 missing; 1005 rows left, split 804 train / 201 test.
- A duplicated row can land in both parts, so the test score would be too optimistic. coarse_agg, fine_agg and cement are on much larger scales than superplastic, so scaling is needed.
**Regression:**
- Linear: strength = -23.39 + 0.1167 cement + 0.0981 slag + 0.0846 ash - 0.1314 water + 0.3315 superplastic + 0.0155 coarse_agg + 0.0206 fine_agg + 0.1106 age (MPa; kg/m3; days). Train RMSE 10.00, test RMSE 11.19, test MAE 8.90, train R2 0.610, test R2 0.580. It underfits.
- Polynomial (degree: p, train RMSE, test RMSE, test R2): 1: 8, 10.00, 11.19, 0.580; 2: 44, 6.99, 8.31, 0.769; 3: 164, 4.40, 5.95, 0.881; 4: 494, 2.33, 39.41, -4.21.
- At degree 4 there are 494 features for 804 training rows, so the model memorises the training set. Adjusted R2 does not protect: it is highest at degree 4 (0.945).
**Classification (strength >= 40 MPa, 36% positive):**
- KNN (scaled), test accuracy for K = 1, 3, 5, 7, 15, 25, 51, 101: 0.831, 0.801, 0.816, 0.836, 0.826, 0.806, 0.781, 0.736. K=1 memorises (train 0.998) and K=101 underfits. Chosen K = 7. With the scaler 0.836, without 0.821. Five splits: 0.801, 0.851, 0.821, 0.836, 0.806 (std 0.019), so differences below about 0.02 (scaler, K between 1 and 25) are not meaningful.
- Tree (entropy), test accuracy and leaves: depth 3: 0.796 (8), depth 4: 0.826 (16), depth 5: 0.846 (26), depth 8: 0.856 (61), unlimited: 0.881 (80). The train/test gap is about 0.04 up to depth 5 and 0.12 for the unlimited tree. Chosen depth = 5. The unlimited tree wins on all five splits (0.883 vs 0.832 for depth 4) but has 80 leaves and cannot be read. Root question: `age <= 42`, which makes sense because strength grows with curing time.
- Metrics: KNN TP 54, FP 15, FN 18, TN 114 (accuracy 0.836, precision 0.783, recall 0.750, F1 0.766); tree TP 58, FP 17, FN 14, TN 112 (0.846, 0.773, 0.806, 0.789).
- The dangerous mistake is a false positive (weak concrete approved), controlled by precision. KNN at thresholds 0.3 / 0.5 / 0.7 / 0.9: precision 0.726 / 0.783 / 0.780 / 0.947, recall 0.847 / 0.750 / 0.542 / 0.250.. 0.9 leaves only 1 FP but rejects 54 of the 72 good mixes. I chose it on the test set, so it is slightly optimistic.
**Feature importance:**
- Raw coefficients have different units: superplastic is first raw (0.33) but sixth standardised (1.97 MPa per SD); cement (12.1), slag (8.4) and age (6.9) lead after standardising.
- Tree importance: age 0.31, cement 0.25, superplastic 0.16. Permutation (KNN): age 0.18, cement 0.17, fine_agg 0.08. The methods agree on age and cement; the rest is within noise (std 0.02 to 0.03).
- Consistent with engineers for age and cement. Water looks weak because the models never see the water/cement ratio and water is correlated with other inputs. Importance shows what the model uses, not what causes strength.
**Bonus:**
- Plain linear, test R2: baseline 0.580, log(age) 0.804, log(age) + w/b 0.806, all with 8 features. It beats degree 2 (44 features, 0.769). Degree 3 is better (0.881) but needs 164 features. log(age) gave most of the gain.
**Wine data and PCA:**
- 178 wines, 13 measurements, 3 cultivars (59 / 71 / 48). Largest std: proline (315) and magnesium (14.3); smallest: nonflavanoid phenols (0.12) and hue (0.23).
- Raw PCA: PC1 explains 99.8% with a loading of 0.9998 on proline. PCA does not rescale, so it follows the biggest numbers (proline variance about 99,000 vs about 204 for magnesium). It is not a real chemical difference.
- Scaled PCA: PC1 36.2%, PC2 19.2%; 8 components keep 90% and PC1-PC2 keep 55.4%. PC1: flavanoids, total phenols, OD280, proanthocyanins against nonflavanoid phenols, malic acid, alcalinity. PC2: colour intensity, alcohol, proline against hue. Groups guessed by eye: 3.
**K-Means:**
- Eight single starts (k=3) gave inertias from 1277.9 to 1282.5 (different local minima); `n_init=10` keeps the best (1277.9).
- Inertia for k = 1 to 10: 2314, 1659, 1278, 1181, 1110, 1045, 996, 945, 913, 865. I chose k = 3 at the elbow (drops of 655 and 381, then under 100). k=1 gives 178 x 13 = 2314. Minimising inertia is impossible because it reaches 0 at k = 178.
- Clusters (sizes 65 / 51 / 62): 0 = palest wines with the lowest alcohol (12.25) and proline (510); 1 = darkest (colour 7.23), most malic acid, lowest flavanoids (0.82); 2 = highest proline (1100), alcohol, flavanoids (3.00) and phenols.
**Agreement with the cultivars (k=3):**
- Scaled 0.966, raw 0.702, PC1-PC2 0.966. Raw is worse because proline dominates the distances, as in the raw PCA. PC1-PC2 ties with scaled although it keeps only 55% of the variance, so the structure lies in the first two directions; the errors are different wines, so the tie does not prove PCA helps. All 6 errors in the scaled version are cultivar 1.
- K-Means never saw the cultivars but recovers them with about 97%, so the three varieties have distinct chemical signatures.
**Conclusion:**
- Scaling decides distance-based methods. A model that is too flexible fails on new data, and only a test set and several splits show it. Domain knowledge (log of age) helped more than the first polynomial degrees. Importance is not causation.
---
## PW5 - Signal Processing: Where Was the Earthquake, and How Strong?
**What I built:**
- In `explore.py`, loaded `seismogram_A.csv` (100 Hz, 300 s, channels Z/N/E), plotted the record and its spectra, band-pass filtered it, computed envelopes, picked the P and S arrivals, and computed distance and magnitude (figures in `results/`).
- In `analyse.py`, put steps 3 to 8 into one function `analyse(csv_file)` and ran it unchanged on both records, saving `results/events.csv`. `report.py` reads it and writes `results/report.txt`.
- In `Snakefile`, three rules (`analyse`, `report`, `all`), so `snakemake --cores 1` rebuilds everything.
- In `phone.py`, analysed my own phone recording (`data/phone_raw.csv`) of a water bottle dropped on the floor.
**Record and spectrum:**
- The first weak shaking (about 108 s) is clearest on Z. The later, stronger shaking (from about 144 s) is largest on N and E (about 13 to 15 mm/s against 5.7 mm/s on Z).
- The station is not still before the earthquake: there is a continuous wiggle of about 0.005 mm/s. The largest |Z| is 5.689 mm/s, about 840 times more.
- `fftfreq` gives the frequency in Hz of each element (the index alone has no physical meaning). The spectrum is mirrored because the signal is real, so the value at -f is the conjugate of the value at +f.
- Background noise peaks at 0.15 Hz (microseism, ocean waves). The earthquake adds most energy at about 0.5 to 4 Hz (ratio to the quiet part above 900) and its amplitude then decreases steadily towards high frequencies.
**Filter:**
- `np.allclose(ifft(fft(Z)).real, Z)` is True. Filtering edits the spectrum and goes back to time, so the round trip must not change the signal by itself.
- Cut-offs 0.5 and 10 Hz: the noise drops about 28 times above 0.5 Hz (7e-7 to 2.6e-8) while the signal-to-noise ratio jumps from about 50-125 to about 900. Above about 4 Hz the earthquake amplitude only declines gradually, so 10 Hz is a pragmatic upper limit, not a sharp edge.
- `Z - clean`: before the earthquake it is the continuous microseism wiggle; during it, it is the earthquake motion outside 0.5 to 10 Hz (very slow and very fast).
**Envelope and arrival times:**
- A 0.05 s window is jagged and follows every oscillation. A 5 s window smears the onset: `tP` = 106.49 s, 1.9 s too early (0.5 s gives 108.42 s, 0.05 s gives 108.61 s). That would shift the distance by about 16 km.
- Record A: tP = 108.42 s, tS = 144.08 s, but the horizontal maximum is at 152.03 s, 8 s after the onset. Using the maximum would give tS - tP = 43.6 s and R = 374 km instead of 306 km (22% too far), because the shaking starts well before it peaks.
**Distance and magnitude:**
- R = (tS - tP) / (1/vS - 1/vP) = 306.1 km. A 1 s error in tS changes R by 8.6 km. Origin time = tP - R/vP = 59.04 s after the start of the record.
- Spectrogram (`step7_spectrogram.png`): P arrives at 108 s and is broadband up to 10 Hz (highest frequencies). S (from 144 s) is brightest at low frequencies (below 3 Hz). After about 175 s the energy fades, with the lowest frequencies lasting longest (surface-wave/coda part, not a sharp separate arrival). The spectrogram shows when each frequency is present, which the single spectrum of step 2 cannot.
- PGV = 1.51 cm/s (raw record), M = 6.66. `log10 R` compensates for the amplitude decreasing with distance: without it the same earthquake recorded twice as far would look weaker. Doubling R adds log10(2)/0.55 = 0.55 to M. One magnitude unit more at the same distance means PGV x 10^0.55 = 3.5 with this formula (the intro says about 10 times, so the formula is a different calibration).
**Both earthquakes:**

| record | tP (s) | tS (s) | R (km) | PGV (cm/s) | M |
|---|---|---|---|---|---|
| A | 108.42 | 144.08 | 306.1 | 1.51 | 6.66 |
| B | 84.25 | 102.43 | 156.1 | 0.57 | 5.36 |

- B was closer (156 km against 306 km). A was stronger (M 6.66 against 5.36): its PGV is larger even at twice the distance. The origin times of the two records agree (59.04 s and 59.08 s), which supports the picks.
**Snakemake:**
- Dry run: only `report` and `all` (`events.csv` was already up to date). After `rm -rf results`: `analyse`, `report`, `all` ran in that order, because each output was missing and `report` needs `events.csv`.
- Second run: "Nothing to be done (all requested files are present and up to date)": every output exists and is newer than its inputs.
- (c) Changing `report.py`: `report` and `all` reran, `analyse` did not, because none of its inputs changed.
- (d) Changing `analyse.py`: `analyse`, `report` and `all` all reran, because `events.csv` was rebuilt and `report` depends on it. Snakemake compares timestamps, so it rebuilds exactly what is affected by a change, and nothing else.
**Bonus:**
- 0.5 L bottle dropped from about 10, 20 and 30 cm about 1 m from the phone; I ignored the data after 40 s (I picked up the phone). Sampling about 400.7 Hz with nearly even spacing (2.48 to 2.50 ms), gravity 9.89 m/s2 at 0 Hz.
- The noise is flat (about 4e-4 m/s2 per band) and the drops add energy at 10 to 150 Hz (ratio about 17 to 88), nothing below 2 Hz, so I filtered 20 to 150 Hz (`phone_spectrum.png`). Drops detected at 10.26, 19.02 and 27.10 s (`phone_record.png`).
- Envelope peaks 7.22, 10.45 and 11.07 m/s2, so M_phone = 0, 0.16 and 0.19 against energies mgh = 0.49, 0.98 and 1.47 J (`phone_magnitude.png`). The slope of M_phone against log10(E) is 0.40; it would be 0.5 if the amplitude were proportional to the impact speed. With three hand-made drops of approximate height, this is roughly consistent.
- Relation to step 8: both are logarithms of an amplitude, but M_phone uses the peak of the envelope of the filtered acceleration, while step 8 uses the peak ground velocity of the raw record. There is no distance term because every drop was about 1 m from the phone. M_phone is relative to the smallest drop (zero for it), while step 8 gives an absolute magnitude from a calibrated formula, and one unit of M_phone is 10 times the amplitude, against about 3.5 times the PGV in step 8.
**Conclusion:**
- Looking at the spectrum first tells me which frequencies to keep. An arrival time is the start of the shaking, not its maximum. A logarithmic magnitude needs the distance. One function plus Snakemake reproduces the whole analysis.