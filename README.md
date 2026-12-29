# Liquid Cooling Fault Detection and RUL Estimation

This is a Python simulation project on catching cooling-loop degradation under closed-loop PID control and estimating remaining useful life (RUL).

When a pump wears down or a cold plate fouls, a PID controller spins the pump faster to keep coolant temperature rise (`ΔT`) near its setpoint. That hides early wear from basic flow and `ΔT` alarms while shrinking control margin.

The detector here is fitted purely from healthy commissioning data (no constants copied from the plant) and never reads GPU power at runtime. Instead, it separates load bursts from faults using three physics residuals:

- **Cold-plate hydraulic residual (`r_R`, kPa):** compares measured `ΔP_cp` against a fitted viscosity-compensated mixed curve `c1*mu(T)*V + c2*V^2`. Load changes and pump wear slide along the curve (`r_R ~ 0`); fouling pushes `ΔP_cp` above it. (Using `ΔP/V^2` on a laminar-heavy microchannel cold plate causes pump wear to look like fouling.)
- **Pump head residual (`r_P`, kPa):** compares measured `ΔP_pump` against a fitted affinity curve `a0*w^2 + a1*w*V + a2*V^2`. Even when PID holds flow flat by adding RPM, wear drops `r_P` negative.
- **Thermal residual (`r_th`, °C):** balances `(T_cp - T_out)` against measured coolant heat pickup `rho*cp*V*(T_out - T_in)` in linear °C space after matching mismatched sensor lags (`1 s`, `4 s`, `8 s`) with discrete lead-lag filters and a causal `V*ΔT` commutation correction. Unknown GPU power and plate thermal capacitance cancel out.

Thresholds are calibrated with one-sided CUSUM on healthy runs and frozen before testing. Once a gradual wear mode trips, 2-state Joseph-form Constant-Velocity Kalman Filters track the wear state and rate (putting the operating point in `H_k` so bursts don't corrupt the slope) and project RUL via Monte Carlo onto the worst-case thermal/flow limit.

---

## 1. Simulated 1.2 kW Direct-to-Chip Loop (`dtc_loop_phm.py`)

**Setup:**
- Nominal `1.2 kW` thermal load into the coolant per cold plate (`500-600 W` idle, `1,020-1,180 W` bursts) with `±1.5 °C` supply-temperature hunting.
- Plant uses 25% propylene glycol (`-2.1%/°C` viscosity slope) while the detector assumes water (`-1.8%/°C`). Cold plate is 50/50 laminar/turbulent at `2.5 L/min`, `R_th = 18.0 mK/W`, `C_cp = 420 J/K`.
- Pump max flow is `3.60 L/min` at `w = 1.0`. PID holds `ΔT = 6.0 °C` (`2.83 L/min` at `1,150 W`), staying unsaturated across bursts (`w = 0.43-0.75` healthy, peaking at `0.83` even with 20% pump wear).
- Worst-case healthy plate temp at `1,200 W / 31.5 °C` supply is `58.0 °C` (`66.0 °C` thermal EoL limit; `2.75 L/min` hydraulic EoL limit).
- Commissioned on seed `101`, thresholds/priors frozen on 300 runs (seeds `202-203`), and tested on unseen seeds `10000+`.

**Results (frozen thresholds, unseen seeds):**

| Check | Fault Size | Result | Latency / Notes |
| :--- | :---: | :--- | :--- |
| Healthy burst + drift (`1,150 W`, `±1.5 °C`) | 0% | `9.42 -> 0.60 °C` (`15.7x` cut) | `0.33 °C` on 5 s blocks |
| Held-out healthy FAR (`1,000 x 10-min` runs) | 0% | `1 / 1,000` (`0.0063` FA/hr) | 95% CI `[0.02%, 0.56%]` (`~2.3 hrs` across 72 plates) |
| 6-class isolation (200 runs each) | 20% (`α=0.15` air) | `1,200 / 1,200` (`[98.1, 100]%` CI) | `18-44 s` median; `0 / 200` pump-to-fouling cross-talk |
| Minimum detectable fault (`MDF_90`, `0.5-20%` sweep) | 1-2% | `1.0%` TIM, `2.0%` pump & fouling | `135-184 s` at MDF, `17-44 s` at 20% |
| Uncalibrated drift stress (100 runs/case) | `-2.6%/°C` visc | `0.0%` FAR, `100%` isolation | Breaks (`81-100%` FAR) on `1σ` DC pressure bias, `3σ` RTD bias, or `2x` noise |
| CV-KF RUL (25 MC runs/mode, `λ = 0.50 / 0.75`) | Monotonic walk | `100%` `α-λ (±20%)` all 3 modes | Med RA `0.950-0.978`; 90% CI cov: fouling `100/76%`, pump `100/100%`, simultaneous `100/88%` |

![DTC Loop Dashboard](figures/dtc_dashboard.png)
![DTC Loop RUL Cones](figures/dtc_rul_cones.png)

---

## 2. Cross-Model Test on ORNL `lassen.fmu` (`ornl_cdu_benchmark.py`)

To test whether the commissioning and residual logic transfers outside my own ODE code, I ran it against one of the 44 modeled compute-block CDUs (`computeBlock[1].cdu[1]`) in ORNL's public [ExaDigiT/POWER9CSM](https://github.com/ExaDigiT/POWER9CSM) Modelica model of LLNL's Lassen cooling system (`lassen.fmu`) using `fmpy`, with added industrial sensor lags and noise.

`audit_fmu_knobs.py` tests candidate FMU parameters live via `setReal()` first. Four knobs moved the physics (`valve.dp_nominal`, `port_a1_nominal.m_flow`, `pump.N_nominal`, `pump.eta_constant`). `pump.diameter_nominal` was frozen at compile time (`0.000` change) and `heatExchanger.UA` is read-only, so both were skipped.

**Results (`dt = 2 s`, fault onset `t = 320 s`):**

| Check | Fault Size | Result | Notes |
| :--- | :---: | :--- | :--- |
| Held-out healthy (300 runs, 3 unseen workloads) | 0% | `0 / 300` (`0.000` FA/hr) | 95% CI upper bound `0.078` FA/hr (`48.3` active hrs) |
| Live 4-fault isolation (50 runs/fault) | `3x` valve, `15->10.5` prim, `1500->1725` RPM, `eta 1->0.75` | `199 / 200` (`99.5%`) | Valve `13 s`, prim CDU `42 s`, pump head `12 s`, pump mech `14 s` |
| PID masking check (`pump_head_wear`) | `~24%` head loss | `0.0000 kg/s` flow drop, `0.0000 kPa` dP drop | PID added `+249.2 RPM`; caught in `12 s` via `r_P` |
| CV-KF RUL (25 MC runs/mode, linear ramps) | EoL `~883-902 s` | `100%` `α-λ (±20%)` | Med RA `0.985-0.994`; 90% CI cov `96-100%`; med error `1.8-2.5 s` |

![ORNL Lassen CDU Isolation](figures/ornl_isolation.png)

---

## Limits and Known Failure Modes

- **Simulation only:** Nothing here has been run on physical hardware or live data-center telemetry yet.
- **Sensor assumptions:** Real servers rarely put flow and `ΔP` meters on every cold plate (the CDU-level sensors in `ornl_cdu_benchmark.py` are much closer to production), and the isothermal 4-valve sweep requires a test bench or service bypass valve.
- **Simultaneous-fault ambiguity:**
  - `hydraulic_clog + tim_degradation` gives `(+, 0, +)`, which is identical to coupled `fouling` and cannot be separated with these three residuals.
  - `simultaneous_fouling_pump` collides with `air_entrainment` on `(+, -, +)`. A frozen high-frequency `r_R` jitter check (`> 1.32`) separated `200 / 200` here, but it assumes two-phase slugging raises 1 Hz `r_R` noise and would fail with a noisy pressure sensor or low-frequency slugging.
  - `(+, -, 0)` and `(0, -, +)` are flagged `ambiguous`.
- **Sensor drift and fleet scaling:** As the drift audit shows, single-sensor CUSUM breaks under uncalibrated DC bias (`>= 1σ`) or unadapted `2x` noise. Production use needs periodic zero-flow tares, redundant RTD checks, rolling variance tracking, and multi-window persistence for rack-scale false-alarm rates.
- **Model simplifications:** The simulated loop's air entrainment is an empirical separated-flow model (not boiling CFD), and the ORNL RUL runs use accelerated deterministic linear ramps (~15 min) matching the CV-KF constant-velocity model.

---

## How to Run

```bash
pip install -r requirements.txt

# Simulated 1.2 kW loop: commissioning, FAR, 6-class isolation, MDF, drift, and RUL (~23 s)
python dtc_loop_phm.py
```

For the ORNL FMU benchmark (`lassen.fmu` ships `win32`/`win64` and `linux64` binaries, no macOS binary; tested on Windows 64-bit):

```bash
git clone --depth 1 [https://github.com/ExaDigiT/POWER9CSM.git](https://github.com/ExaDigiT/POWER9CSM.git)

python audit_fmu_knobs.py
python ornl_cdu_benchmark.py
```

## Files

- `dtc_loop_phm.py` - 1.2 kW simulated cold-plate loop, 3-phase commissioning, CUSUM isolation, MDF/drift audits, and CV-KF RUL.
- `audit_fmu_knobs.py` - Live `FMU2Slave.setReal()` check for `lassen.fmu`.
- `ornl_cdu_benchmark.py` - Commissioning, 4-fault isolation, and RUL benchmark on `computeBlock[1].cdu[1]` of `lassen.fmu`.
- `commissioned_params.json` - Frozen commissioned parameters exported by `dtc_loop_phm.py`.
- `figures/` - Saved benchmark plots.