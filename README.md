# IS–Phillips–Taylor Rule Dynamics with SINDy

## Project objective

The project uses Sparse Identification of Nonlinear Dynamics (SINDy) to study the output gap, inflation, and the nominal policy rate. The synthetic experiments test equation recovery, controlled responses, and sensitivity to measurement noise. The historical experiment compares SINDy, VAR, and persistence forecasts on quarterly US macroeconomic data. A synthetic policy sweep estimates the Taylor curve, the trade-off between output-gap and inflation variability.

The research questions are:

1. Can SINDy recover the governing equations and coefficients of a known macroeconomic model?
2. Can **SINDy with Control (SINDYc)** identify responses to externally imposed demand and monetary-policy shocks?
3. How do measurement noise, derivative estimation, and optimizer selection affect model recovery?
4. Do the discovered dynamics reproduce held-out trajectories and support short-horizon forecasts?
5. On real data, do sparse nonlinear specifications outperform simple linear/persistence benchmarks?
6. How does varying the policy-response coefficients change the simulated inflation/output variability trade-off?

### Economic scope

The proposal uses an IS–LM–Taylor framework. Under the assumed interest-rate regime, LM describes money-market equilibrium and the simulator evolves the three IS, Phillips, and Taylor states.

---

## Economic model

The continuous-time simulator uses deviations from target and reference values.

- `y(t)` — output gap in percentage points.
- `pi(t)` — inflation rate, `pi_star` — inflation target.
- `i(t)` — nominal policy interest rate.
- `r_star` — reference equilibrium real interest rate.
- `p(t) = pi(t) - pi_star` — inflation deviation.
- `q(t) = i(t) - (r_star + pi_star)` — policy-rate deviation.
- `x(t) = [y(t), p(t), q(t)]^T` — state vector.

The theoretical baseline in original variables is

```math
\begin{aligned}
\dot y &= -\alpha y - \beta\big(i-\pi-r^*\big),\\
\dot\pi &= \kappa y - \delta(\pi-\pi^*),\\
\dot i &= \gamma\left[r^*+\pi^*+\phi_\pi(\pi-\pi^*)+\phi_y y-i\right].
\end{aligned}
```

The equivalent centered form is

```math
\boxed{\begin{aligned}
\dot y &= -\alpha y-\beta(q-p),\\
\dot p &= \kappa y-\delta p,\\
\dot q &= \gamma(\phi_y y+\phi_\pi p-q).
\end{aligned}}
```

The parameters govern output-gap mean reversion (`alpha`), real-rate sensitivity (`beta`), inflation's response to output (`kappa`), inflation reversion (`delta`), rate adjustment (`gamma`), and Taylor-rule responses (`phi_pi`, `phi_y`). `src/config.py` defines the illustrative values. The demo checks the baseline Jacobian eigenvalues before simulating.

### Exogenous controls for SINDYc

The controlled simulator takes a separately observed input vector `u(t) = [u_d(t), u_m(t)]^T`.

- `u_d(t)` — external aggregate-demand/fiscal disturbance to the IS equation.
- `u_m(t)` — external monetary-policy disturbance to the policy-rate adjustment equation.

The controlled synthetic equations are

```math
\begin{aligned}
\dot y &= -\alpha y-\beta(q-p)+b_d u_d(t),\\
\dot p &= \kappa y-\delta p,\\
\dot q &= \gamma(\phi_y y+\phi_\pi p-q)+b_m u_m(t).
\end{aligned}
```

The policy rate deviation `q(t)` is a state, and `u_m(t)` is an external input. SINDYc fits varied training schedules and forecasts the response to a supplied test schedule.

The separate nonlinear-recovery experiment adds `0.05*y*p - 0.03*y**2` to the output-gap derivative.

### Measurement noise

The measurement-noise experiment adds errors to the sampled states.

```math
x_{\mathrm{obs}}(t_k)=x_{\mathrm{true}}(t_k)+\varepsilon_k.
```

The experiment compares raw STLSQ, raw SR3, and STLSQ after Savitzky–Golay filtering. Validation and test use clean simulated states.

---

## Code and outputs

| Component | Source | Output |
| --- | --- | --- |
| Simulator and synthetic experiments | `src/economic_model.py`, `src/simulation.py`, `src/demo_preliminary.py` | Equation recovery, noise sensitivity, and held-out forecasts |
| Identification and evaluation | `src/sindy_models.py`, `src/noise_handling.py`, `src/forecasting.py`, `src/evaluation.py` | Fitted models, recursive rollouts, and forecast errors |
| Historical data and forecasting | `src/data_loader.py`, `src/empirical.py` | Processed FRED data, SINDy and VAR equations, and rolling test errors |
| Policy sweep | `src/taylor_curve.py`, `src/demo_taylor_curve.py` | Simulated and stationary policy variances |
| Report | `docs/final_report/report.tex`, `docs/final_report/plot_results.py` | [Final report (PDF)](docs/final_report/SINDy_Final_Report.pdf) |

From the project root, install the pinned dependencies in Python 3.12 and run the test suite.

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
```

## Prepare real US macroeconomic data

From the repository root, run `python -m src.data_loader`. It downloads the
four native frequency FRED series to `data/raw/` and writes
`data/processed/us_macro_quarterly.csv` and `us_macro_quality.json`. Set
`FRED_API_KEY` in the local environment to prefer the official JSON API. With
no key, the loader uses the public CSV service. Do not put keys in source files.

Existing caches are used by default. Use `--refresh` to attempt a fresh
download or `--offline` to use local files only. If a download is unavailable,
save each FRED series CSV as `data/raw/<SERIES_ID>.csv` and use `--offline`.
To reproduce the report snapshot from the included cache, run
`python -m src.data_loader --offline --end 2026-11-29`.
The `--start` and `--end` arguments select inclusive dates from the raw input
series. Include at least one year of earlier PCE data before the intended first
output quarter so year-over-year inflation can be calculated.

The loader requires three monthly observations for each quarterly PCE index and
federal funds average. It uses reference rates of 2% inflation and 1% real
interest by default. Observation dates are used to align a revised snapshot.
Real-time backtests would require historical release vintages.

## Fit and evaluate quarterly models

Run `python -m src.empirical` with the processed FRED CSV in place. The default
chronological split is 1960 Q1–2007 Q4 for training, 2008 Q1–2016 Q4 for
validation, and 2017 Q1–2026 Q3 for test on the current snapshot. The CLI accepts
`--train-end` and `--validation-end` to change the cutoffs.

Discrete SINDy learns quarterly transitions from polynomial libraries of
degrees 1–5, including a constant and all cross-variable interactions up to
each maximum degree. The degree-five library has 56 features per equation.
States are standardized using training means and standard deviations. Four-
quarter rolling validation RMSE selects the sparsity threshold and degree,
and selects the lag order of an unrestricted VAR from 1–8 quarters. The
selected fits, persistence, and three separate AR(1) regressions are scored
at horizons of 1, 4, and 8 quarters. Each AR(1) uses an intercept and one
own-state lag fitted by ordinary least squares on the training quarters.
The fitted coefficients stay fixed throughout the test and forecasts roll
forward using their own predictions between each observed origin and target.

Results are in `outputs/metrics/empirical_*.csv`, with fitted equations in
`outputs/metrics/empirical_equations.txt` and two plots in `outputs/figures/`.
The equations file shows the best validation fit for each polynomial degree,
the VAR and AR(1) equations, and the normalization used by SINDy. Affine SINDy fits are
also reported in the original units for direct comparison with VAR. Test metrics
include the degree-five fit and the best validation degree-five candidate that
retains interactions when distinct. On the current split, VAR(1) wins among
the VAR orders and each best-per-degree SINDy fit retains three own-lag terms
in standardized coordinates. The interaction fit fails at the 4- and 8-quarter
horizons for the 2020 Q2 origin. The snapshot uses revised observations and
provides a retrospective forecast comparison.

## Estimate the synthetic Taylor curve

Run `python -m src.demo_taylor_curve`. The experiment sweeps 1,344 Taylor rule
coefficient pairs while keeping the rest of the synthetic model fixed. The
same independent AR(1) demand and monetary shocks, held for one quarter at a
time, drive every rule. The default seed is 30. The sweep runs for 5,000 quarters
and discards the first 400 state samples. Variance comparisons use only rules
whose Jacobian eigenvalues all have real parts less than −10⁻¹⁰.

Outputs include `outputs/figures/taylor_curve.png`, the full policy grid and
Pareto points in `outputs/metrics/taylor_policy_grid.csv` and
`taylor_frontier.csv`, and assumptions and endpoints in `taylor_summary.json`.
A separate stationary covariance calculation checks the trade-off without
depending on the realized shock draw. The default sweep has 1,330 stable
rules and 23 efficient rules in simulation. Every efficient simulated rule
uses the upper grid limit for the output response, so the frontier describes
the tested grid and specified shocks. Interest rate variability is recorded
separately from the two frontier objectives. The experiment uses the original
synthetic structural model.

## Run the synthetic demo

```powershell
python -m src.demo_preliminary
```

Open `notebooks/main_demo.ipynb` in VS Code with the same Python environment.
See `docs/preliminary_demo_notes.md` for a short presentation order and caveats.

The demo saves figures and metrics under `outputs/`. Inputs and outputs use
`[y, p, q]` and `[u_d, u_m]` order. One time unit is a quarter; states and rates
are percentage points. The numerical coefficients in `src/config.py` are
illustrative. Training uses four starts, validation and test use distinct
starts. Controlled forecasts assume a known future shock schedule. Noise
comparisons select thresholds on validation trajectories and report final
errors on the separate test trajectory.

The demo records runtime versions in `outputs/metrics/environment.txt`.
