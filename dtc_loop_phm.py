"""
Closed-loop direct-to-chip (DTC) liquid cooling fault detection, isolation,
and Kalman-filter RUL benchmark (1.2 kW nominal cold-plate thermal load).
"""

from dataclasses import dataclass
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def lpf_batch(x: np.ndarray, tau: float, dt: float = 1.0) -> np.ndarray:
    """First-order discrete low-pass filter along axis=1 for shape (B, T)."""
    if tau <= 1e-6:
        return x.copy()
    a = float(np.exp(-dt / tau))
    y = np.empty_like(x, dtype=float)
    y[:, 0] = x[:, 0]
    for i in range(1, x.shape[1]):
        y[:, i] = a * y[:, i - 1] + (1.0 - a) * x[:, i]
    return y


def lead_lag_batch(x: np.ndarray, tau_from: float, tau_to: float, dt: float = 1.0) -> np.ndarray:
    """Exact discrete biproper lead-lag alignment mapping H(tau_from) -> H(tau_to), tau_to >= tau_from."""
    if tau_to < tau_from - 1e-9:
        raise ValueError(f"lead_lag_batch requires tau_to ({tau_to}) >= tau_from ({tau_from})")
    if abs(tau_to - tau_from) < 1e-9:
        return x.copy()
    if tau_from <= 1e-6:
        return lpf_batch(x, tau_to, dt)
    a1 = float(np.exp(-dt / tau_from))
    a2 = float(np.exp(-dt / tau_to))
    g = (1.0 - a2) / (1.0 - a1)
    y = np.empty_like(x, dtype=float)
    y[:, 0] = x[:, 0]
    for i in range(1, x.shape[1]):
        y[:, i] = a2 * y[:, i - 1] + g * (x[:, i] - a1 * x[:, i - 1])
    return y


def block_mean(x: np.ndarray, block_s: int) -> np.ndarray:
    """Causal non-overlapping block average along axis=1."""
    b, t_len = x.shape
    n_blocks = t_len // block_s
    return x[:, : n_blocks * block_s].reshape(b, n_blocks, block_s).mean(axis=2)


@dataclass(frozen=True)
class TrueDTCPlant:
    """
     thermo-hydraulic plant (isolated from the detector's constants).
    Sized for a modern 1,000-1,200 W direct-to-chip GPU cold plate with unsaturated PID headroom.
    """
    # 25% propylene glycol/water at ~30 degC (detector assumes water visc_slope = -0.018)
    rho: float = 1020.0               # kg/m^3
    cp: float = 3980.0                # J/(kg*K)
    visc_slope: float = -0.021        # 1/degC exponential viscosity slope around 30 degC
    visc_ratio_lg: float = 100.0      # 25% PG / air viscosity ratio (~1.85e-3 / 1.86e-5)

    # Copper cold-plate thermal node
    C_cp: float = 420.0               # J/K
    R_th_nom: float = 0.018           # K/W (18 mK/W skived-copper 1.2 kW cold plate)

    # Centrifugal pump affinity curve (kPa, L/min) — V_max ~ 3.56 L/min @ w=1.0
    a0: float = 95.0
    a1: float = 4.0
    a2: float = 1.5
    tau_pump: float = 1.0             # s motor lag

    # Exact 50/50 laminar + turbulent cold plate at V = 2.5 L/min (25.0 kPa total)
    c1_cp_nom: float = 5.0            # kPa/(L/min)
    c2_cp_nom: float = 2.0            # kPa/(L/min)^2
    c1_man_nom: float = 1.0           # kPa/(L/min)
    c2_man_nom: float = 1.2           # kPa/(L/min)^2

    # Mismatched 1st-order sensor dynamics (s)
    tau_cp: float = 1.0
    tau_out: float = 8.0
    tau_in: float = 4.0
    tau_flow: float = 0.5
    tau_press: float = 0.3

    # 1-sigma white measurement noise
    sig_omega: float = 0.002
    sig_V: float = 0.020              # L/min
    sig_dP_pump: float = 0.30         # kPa
    sig_dP_cp: float = 0.25           # kPa
    sig_T_in: float = 0.04            # degC
    sig_T_out: float = 0.04           # degC
    sig_T_cp: float = 0.05            # degC

    # Closed-loop PID regulating dT_cool = T_out_meas - T_in_meas = 6.0 degC
    pid_kp: float = 0.030
    pid_ki: float = 0.0022
    pid_kd: float = 0.030
    pid_tau_d: float = 4.0
    w_min: float = 0.30
    w_max: float = 1.00
    w_max_slew: float = 0.05          # max delta-omega / s

    def eval_true_worst_case(
        self,
        foul_s: float,
        eta_val: float,
        Q_max: float = 1200.0,
        T_in_max: float = 31.5,
        w_max: float = 1.0,
    ) -> tuple[float, float]:
        """Exact steady-state (T_cp_worst, V_max) on the worst-case design envelope."""
        T_bulk = T_in_max + 3.0
        V_tot = 3.5
        G_flow = 200.0
        for _ in range(6):
            mu_rel = float(np.clip(np.exp(self.visc_slope * (T_bulk - 30.0)), 0.65, 1.35))
            c1_tot = (self.c1_cp_nom * (1.0 + 1.5 * foul_s) + self.c1_man_nom) * mu_rel
            c2_tot = self.c2_cp_nom * (1.0 + 1.0 * foul_s) + self.c2_man_nom
            A = self.a2 + c2_tot
            B = self.a1 * w_max + c1_tot
            C = -eta_val * self.a0 * (w_max ** 2)
            V_tot = (-B + np.sqrt(max(B * B - 4.0 * A * C, 1e-9))) / (2.0 * A)
            G_flow = self.rho * self.cp * (V_tot / 60000.0)
            T_bulk = T_in_max + 0.5 * (Q_max / G_flow)
        R_th = self.R_th_nom * (1.0 + 1.0 * foul_s)
        T_cp_worst = T_in_max + Q_max / G_flow + Q_max * R_th
        return float(T_cp_worst), float(V_tot)

    def simulate(
        self,
        Q_gpu: np.ndarray,
        T_in: np.ndarray,
        omega_profile: np.ndarray | None = None,
        pid_enabled: bool = True,
        dT_setpoint: float = 6.0,
        fault_mode: str = "healthy",
        fault_severity: float = 0.20,
        t_fault: int = 200,
        ramp_s: float = 150.0,
        manifold_scale: np.ndarray | None = None,
        custom_foul: np.ndarray | None = None,
        custom_eta_pump: np.ndarray | None = None,
        noise_scale: float = 1.0,
        sensor_bias: dict[str, float] | None = None,
        dt: float = 1.0,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        """Vectorized batch simulation for Q_gpu, T_in of shape (B, T)."""
        rng = np.random.default_rng(seed)
        B, T = Q_gpu.shape
        t = np.arange(T, dtype=float) * dt
        if manifold_scale is None:
            manifold_scale = np.ones((B, T), dtype=float)
        if (not pid_enabled) and (omega_profile is None):
            raise ValueError("omega_profile must be provided when pid_enabled=False")

        bias = sensor_bias or {}
        b_dPc = float(bias.get("dP_cp", 0.0))
        b_dPp = float(bias.get("dP_pump", 0.0))
        b_Tcp = float(bias.get("T_cp", 0.0))
        b_Tout = float(bias.get("T_out", 0.0))
        b_V = float(bias.get("V", 0.0))

        ramp_hyd = np.zeros((B, T))
        ramp_tim = np.zeros((B, T))
        eta_pump = np.ones((B, T))
        alpha_air = np.zeros((B, T))

        r_std = np.clip((t - t_fault) / ramp_s, 0.0, 1.0)[None, :]
        if custom_foul is not None:
            ramp_hyd = custom_foul.astype(float).copy()
            ramp_tim = custom_foul.astype(float).copy()
        if custom_eta_pump is not None:
            eta_pump = custom_eta_pump.astype(float).copy()

        if custom_foul is None and custom_eta_pump is None:
            if fault_mode == "fouling":
                ramp_hyd[:] = fault_severity * r_std
                ramp_tim[:] = fault_severity * r_std
            elif fault_mode == "hydraulic_clog":
                ramp_hyd[:] = fault_severity * r_std
            elif fault_mode == "tim_degradation":
                ramp_tim[:] = fault_severity * r_std
            elif fault_mode == "pump_wear":
                r_pw = np.clip((t - t_fault) / 120.0, 0.0, 1.0)[None, :]
                eta_pump[:] = 1.0 - fault_severity * r_pw
            elif fault_mode == "simultaneous_fouling_pump":
                r_pw = np.clip((t - t_fault) / 120.0, 0.0, 1.0)[None, :]
                ramp_hyd[:] = fault_severity * r_std
                ramp_tim[:] = fault_severity * r_std
                eta_pump[:] = 1.0 - fault_severity * r_pw
            elif fault_mode == "air_entrainment":
                r_air = np.clip((t - t_fault) / 100.0, 0.0, 1.0)[None, :]
                alpha_peak = float(fault_severity)
                slug = rng.normal(0.0, 0.012, size=(B, T)) * (t >= t_fault)[None, :]
                alpha_air[:] = np.clip(alpha_peak * r_air + slug, 0.0, 0.24)
            elif fault_mode != "healthy":
                raise ValueError(f"Unknown fault_mode: {fault_mode}")

        # Equilibrium initialization at t = 0
        if pid_enabled:
            T_bulk0 = T_in[:, 0] + 0.5 * dT_setpoint
            mu_rel0 = np.exp(self.visc_slope * (T_bulk0 - 30.0))
            c1_0 = (self.c1_cp_nom + self.c1_man_nom * manifold_scale[:, 0]) * mu_rel0
            c2_0 = self.c2_cp_nom + self.c2_man_nom * manifold_scale[:, 0]
            V_tgt0 = np.clip((Q_gpu[:, 0] / (self.rho * self.cp * dT_setpoint)) * 60000.0, 0.60, 3.20)
            rhs0 = c1_0 * V_tgt0 + (self.a2 + c2_0) * (V_tgt0 ** 2)
            w0 = (self.a1 * V_tgt0 + np.sqrt((self.a1 * V_tgt0) ** 2 + 4.0 * self.a0 * rhs0)) / (2.0 * self.a0)
            w_true = np.clip(w0, self.w_min, self.w_max)
            w_cmd = w_true.copy()
            w_bias = w_true.copy()
        else:
            w_true = omega_profile[:, 0].astype(float).copy()
            w_cmd = w_true.copy()
            w_bias = w_true.copy()

        mu_init = np.exp(self.visc_slope * (T_in[:, 0] - 30.0))
        c1_init = (self.c1_cp_nom + self.c1_man_nom * manifold_scale[:, 0]) * mu_init
        c2_init = self.c2_cp_nom + self.c2_man_nom * manifold_scale[:, 0]
        A0 = self.a2 + c2_init
        B0 = self.a1 * w_true + c1_init
        C0 = -self.a0 * (w_true ** 2)
        V0 = (-B0 + np.sqrt(B0**2 - 4.0 * A0 * C0)) / (2.0 * A0)
        G_flow0 = self.rho * self.cp * (V0 / 60000.0)
        T_out_curr = T_in[:, 0] + Q_gpu[:, 0] / G_flow0
        T_cp_curr = T_out_curr + Q_gpu[:, 0] * self.R_th_nom

        a_pump = float(np.exp(-dt / self.tau_pump))
        a_flow = float(np.exp(-dt / self.tau_flow))
        a_press = float(np.exp(-dt / self.tau_press))
        a_tin = float(np.exp(-dt / self.tau_in))
        a_tout = float(np.exp(-dt / self.tau_out))
        a_tcp = float(np.exp(-dt / self.tau_cp))
        a_d = float(np.exp(-dt / self.pid_tau_d))

        s_V = np.zeros(B)
        s_dPp = np.zeros(B)
        s_dPc = np.zeros(B)
        s_Tin = np.zeros(B)
        s_Tout = np.zeros(B)
        s_Tcp = np.zeros(B)
        integ = np.zeros(B)
        d_filt = np.zeros(B)
        e_prev = np.zeros(B)

        omega_meas = np.zeros((B, T))
        V_meas = np.zeros((B, T))
        dP_pump_meas = np.zeros((B, T))
        dP_cp_meas = np.zeros((B, T))
        T_in_meas = np.zeros((B, T))
        T_out_meas = np.zeros((B, T))
        T_cp_meas = np.zeros((B, T))

        for i in range(T):
            if i > 0:
                if not pid_enabled:
                    w_cmd = omega_profile[:, i]
                w_true = a_pump * w_true + (1.0 - a_pump) * w_cmd

            f_hyd = ramp_hyd[:, i]
            f_tim = ramp_tim[:, i]
            air = alpha_air[:, i]
            m_sc = manifold_scale[:, i]
            T_in_i = T_in[:, i]

            T_bulk = 0.5 * (T_in_i + T_out_curr)
            mu_rel = np.clip(np.exp(self.visc_slope * (T_bulk - 30.0)), 0.65, 1.35)

            # Phenomenological separated-flow two-phase representation: phi_l^2 = 1 / (1 - alpha)^2
            liq_frac = np.clip(1.0 - air, 0.50, 1.0)
            phi2_sep = 1.0 / (liq_frac ** 2)

            c1_cp = phi2_sep * self.c1_cp_nom * mu_rel * (1.0 + 1.5 * f_hyd) * liq_frac
            c2_cp = phi2_sep * self.c2_cp_nom * (1.0 + 1.0 * f_hyd) * (liq_frac ** 2)
            c1_tot = c1_cp + phi2_sep * self.c1_man_nom * mu_rel * m_sc * liq_frac
            c2_tot = c2_cp + phi2_sep * self.c2_man_nom * m_sc * (liq_frac ** 2)

            eta_eff = eta_pump[:, i] * (1.0 - 2.4 * air)
            A = self.a2 + c2_tot
            Bq = self.a1 * w_true + c1_tot
            C = -eta_eff * self.a0 * (w_true ** 2)
            V_tot = (-Bq + np.sqrt(np.maximum(Bq**2 - 4.0 * A * C, 1e-9))) / (2.0 * A)
            V_si = V_tot / 60000.0

            dP_pump_i = c1_tot * V_tot + c2_tot * (V_tot ** 2)
            dP_cp_i = c1_cp * V_tot + c2_cp * (V_tot ** 2)

            R_th = self.R_th_nom * (1.0 + 1.0 * f_tim) * (1.0 + 2.5 * air)
            G_th = 1.0 / R_th
            G_flow = self.rho * self.cp * liq_frac * V_si
            T_out_curr = (G_th * T_cp_curr + G_flow * T_in_i) / (G_th + G_flow)
            Q_cool = G_flow * (T_out_curr - T_in_i)

            if i == 0:
                s_V, s_dPp, s_dPc = V_tot.copy(), dP_pump_i.copy(), dP_cp_i.copy()
                s_Tin, s_Tout, s_Tcp = T_in_i.copy(), T_out_curr.copy(), T_cp_curr.copy()
            else:
                s_V = a_flow * s_V + (1.0 - a_flow) * V_tot
                s_dPp = a_press * s_dPp + (1.0 - a_press) * dP_pump_i
                s_dPc = a_press * s_dPc + (1.0 - a_press) * dP_cp_i
                s_Tin = a_tin * s_Tin + (1.0 - a_tin) * T_in_i
                s_Tout = a_tout * s_Tout + (1.0 - a_tout) * T_out_curr
                s_Tcp = a_tcp * s_Tcp + (1.0 - a_tcp) * T_cp_curr

            jitter = 1.0 + 0.80 * (air / 0.15)
            ns = noise_scale
            omega_meas[:, i] = np.clip(w_true + rng.normal(0.0, self.sig_omega * ns, B), 0.25, 1.05)
            V_meas[:, i] = np.maximum(s_V + b_V + rng.normal(0.0, self.sig_V * ns, B) * jitter, 0.10)
            dP_pump_meas[:, i] = s_dPp + b_dPp + rng.normal(0.0, self.sig_dP_pump * ns, B) * jitter
            dP_cp_meas[:, i] = s_dPc + b_dPc + rng.normal(0.0, self.sig_dP_cp * ns, B) * jitter
            T_in_meas[:, i] = s_Tin + rng.normal(0.0, self.sig_T_in * ns, B)
            T_out_meas[:, i] = s_Tout + b_Tout + rng.normal(0.0, self.sig_T_out * ns, B)
            T_cp_meas[:, i] = s_Tcp + b_Tcp + rng.normal(0.0, self.sig_T_cp * ns, B)

            if pid_enabled:
                e = (T_out_meas[:, i] - T_in_meas[:, i]) - dT_setpoint
                if i == 0:
                    e_prev = e.copy()
                d_filt = a_d * d_filt + (1.0 - a_d) * ((e - e_prev) / dt)
                e_prev = e.copy()

                u_raw = w_bias + self.pid_kp * e + self.pid_ki * integ + self.pid_kd * d_filt
                u_sat = np.clip(u_raw, self.w_min, self.w_max)
                can_integ = (
                    (u_raw == u_sat)
                    | ((u_raw > self.w_max) & (e < 0.0))
                    | ((u_raw < self.w_min) & (e > 0.0))
                )
                integ = np.where(can_integ, integ + e * dt, integ)
                w_cmd = np.clip(u_sat, w_cmd - self.w_max_slew * dt, w_cmd + self.w_max_slew * dt)

            T_cp_curr = T_cp_curr + dt * (Q_gpu[:, i] - Q_cool) / self.C_cp

        return {
            "omega_meas": omega_meas,
            "Q_gpu": Q_gpu,
            "T_in_true": T_in,
            "V_meas": V_meas,
            "dP_pump_meas": dP_pump_meas,
            "dP_cp_meas": dP_cp_meas,
            "T_in_meas": T_in_meas,
            "T_out_meas": T_out_meas,
            "T_cp_meas": T_cp_meas,
        }


class DTCFaultDetector:
    """Data-commissioned, Data-commissioned physics-residual detector."""

    def __init__(self, visc_slope_nom: float = -0.018, block_s: int = 5, warmup_s: int = 30):
        self.visc_slope_nom = visc_slope_nom
        self.block_s = block_s
        self.warmup_s = warmup_s

        # Commissioned parameters (frozen after fit_commissioning)
        self.T_ref = 30.0
        self.rho_cp_hat = 996.0 * 4180.0
        self.a_hat = None
        self.c_hat = None
        self.c_man_hat = None
        self.tau_cp_hat = None
        self.tau_out_hat = None
        self.tau_in_hat = None
        self.R_th_hat = None
        self.phi_span_comm = (0.0, 0.0)

        # Calibration stats & frozen thresholds
        self.stats = {}
        self.thresholds = {}
        self.r_eff = {}
        self.rho1_cal = {}
        self.hf_rR_sigma = 0.36
        self.hf_jitter_ratio_thresh = 1.32

    def _align_thermal(
        self,
        T_cp_m: np.ndarray,
        T_out_m: np.ndarray,
        T_in_m: np.ndarray,
        V_m: np.ndarray,
        tau_cp: float,
        tau_out: float,
        tau_in: float,
        dt: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tau_max = max(tau_out, tau_in)
        T_cp_a = lpf_batch(T_cp_m, tau_max, dt)
        T_out_a = lpf_batch(lead_lag_batch(T_out_m, tau_out, tau_max, dt), tau_cp, dt)
        T_in_a = lpf_batch(lead_lag_batch(T_in_m, tau_in, tau_max, dt), tau_cp, dt)
        V_a = lpf_batch(lpf_batch(V_m, tau_cp, dt), tau_max, dt)
        return T_cp_a, T_out_a, T_in_a, V_a

    @staticmethod
    def _thermal_noise_floor(
        tau_cp: float,
        tau_out: float,
        tau_in: float,
        k_flow: float,
        c_flow_v: float,
        sig2_cp: float,
        sig2_out: float,
        sig2_in: float,
        sig2_V: float,
        dt: float = 1.0,
    ) -> float:
        imp = np.zeros((1, 80), dtype=float)
        imp[0, 1] = 1.0
        tau_max = max(tau_out, tau_in)
        h_cp = lpf_batch(imp, tau_max, dt)[0]
        h_out = lpf_batch(lead_lag_batch(imp, tau_out, tau_max, dt), tau_cp, dt)[0]
        h_in = lpf_batch(lead_lag_batch(imp, tau_in, tau_max, dt), tau_cp, dt)[0]
        h_V = lpf_batch(lpf_batch(imp, tau_cp, dt), tau_max, dt)[0]
        return float(
            sig2_cp * np.sum(h_cp**2)
            + (k_flow**2) * sig2_out * np.sum(h_out**2)
            + ((k_flow - 1.0) ** 2) * sig2_in * np.sum(h_in**2)
            + (c_flow_v**2) * sig2_V * np.sum(h_V**2)
        )

    def fit_commissioning(self, plant: TrueDTCPlant, dt: float = 1.0, seed: int = 101) -> None:
        """3-phase healthy commissioning protocol (Data-commissioned)."""
        rng_comm = np.random.default_rng(seed + 17)
        plateaus = [
            (1.0, 0.45), (1.0, 0.63), (1.0, 0.82), (1.0, 1.00),
            (4.0, 0.55), (4.0, 0.78), (4.0, 1.00),
            (15.0, 0.65), (15.0, 1.00),
            (60.0, 0.65), (60.0, 1.00),
        ]
        p_len = 40
        tA_end = len(plateaus) * p_len   # 440 s
        tB_end = tA_end + 500            # 940 s
        T = tB_end + 300                 # 1240 s

        omega = np.full((1, T), 0.78)
        manifold = np.ones((1, T))
        Q_gpu = np.zeros((1, T))
        T_in = np.full((1, T), 30.0)

        for idx, (m_sc, w_val) in enumerate(plateaus):
            s0, s1 = idx * p_len, (idx + 1) * p_len
            manifold[0, s0:s1] = m_sc
            omega[0, s0:s1] = w_val

        for k, q_val in enumerate([550.0, 1100.0, 550.0, 1100.0, 550.0]):
            Q_gpu[0, tA_end + k * 100 : tA_end + (k + 1) * 100] = q_val

        Q_gpu[0, tB_end:T] = 600.0
        for k, tin_val in enumerate([30.0, 33.5, 28.5, 33.5, 28.5]):
            T_in[0, tB_end + k * 60 : tB_end + (k + 1) * 60] = tin_val

        data = plant.simulate(
            Q_gpu=Q_gpu,
            T_in=T_in,
            omega_profile=omega,
            pid_enabled=False,
            fault_mode="healthy",
            manifold_scale=manifold,
            dt=dt,
            seed=seed,
        )

        # --- Phase A: Plateau-averaged OLS (28 samples -> std dev cut by sqrt(28) ~= 5.3x) ---
        w_p, V_p, dPp_p, dPc_p, Tb_p, v_vars = [], [], [], [], [], []
        for idx in range(len(plateaus)):
            sl = slice(idx * p_len + 12, (idx + 1) * p_len)
            w_p.append(float(np.mean(data["omega_meas"][0, sl])))
            V_p.append(float(np.mean(data["V_meas"][0, sl])))
            dPp_p.append(float(np.mean(data["dP_pump_meas"][0, sl])))
            dPc_p.append(float(np.mean(data["dP_cp_meas"][0, sl])))
            Tb_p.append(0.5 * float(np.mean(data["T_in_meas"][0, sl] + data["T_out_meas"][0, sl])))
            v_vars.append(0.5 * float(np.var(np.diff(data["V_meas"][0, sl]))))

        w_p = np.array(w_p)
        V_p = np.array(V_p)
        dPp_p = np.array(dPp_p)
        dPc_p = np.array(dPc_p)
        Tb_p = np.array(Tb_p)
        self.T_ref = float(np.mean(Tb_p))
        self.phi_span_comm = (float(np.min(V_p / w_p)), float(np.max(V_p / w_p)))
        mu_p = np.exp(self.visc_slope_nom * (Tb_p - self.T_ref))

        self.a_hat, *_ = np.linalg.lstsq(np.column_stack([w_p**2, w_p * V_p, V_p**2]), dPp_p, rcond=None)
        self.c_hat, *_ = np.linalg.lstsq(np.column_stack([mu_p * V_p, V_p**2]), dPc_p, rcond=None)

        dP_man_open = dPp_p[:4] - dPc_p[:4]
        self.c_man_hat, *_ = np.linalg.lstsq(
            np.column_stack([mu_p[:4] * V_p[:4], V_p[:4] ** 2]), dP_man_open, rcond=None
        )
        self.c_man_hat = np.maximum(self.c_man_hat, 0.0)

        sig2_cp = 0.5 * float(np.var(np.diff(data["T_cp_meas"][0, 20:tA_end])))
        sig2_out = 0.5 * float(np.var(np.diff(data["T_out_meas"][0, 20:tA_end])))
        sig2_in = 0.5 * float(np.var(np.diff(data["T_in_meas"][0, 20:tA_end])))
        sig2_V = float(np.mean(v_vars))

        # --- Phase B: Caloric rho*cp + R_th + noise-corrected transient lag ID ---
        sl_b = slice(tA_end, tB_end)
        T_cp_b = data["T_cp_meas"][:, sl_b]
        T_out_b = data["T_out_meas"][:, sl_b]
        T_in_b = data["T_in_meas"][:, sl_b]
        V_b = data["V_meas"][:, sl_b]
        Q_comm_b = Q_gpu[0, sl_b] * (1.0 + rng_comm.normal(0.0, 0.01, size=500))

        ss_mask = np.zeros(500, dtype=bool)
        for k in [1, 2, 3, 4]:
            ss_mask[k * 100 + 80 : (k + 1) * 100] = True

        V_dT_ss = (V_b[0, ss_mask] / 60000.0) * (T_out_b[0, ss_mask] - T_in_b[0, ss_mask])
        self.rho_cp_hat = float(np.dot(V_dT_ss, Q_comm_b[ss_mask]) / np.dot(V_dT_ss, V_dT_ss))

        Q_ss = self.rho_cp_hat * V_dT_ss
        dT_ss = T_cp_b[0, ss_mask] - T_out_b[0, ss_mask]
        self.R_th_hat = float(np.dot(Q_ss, dT_ss) / np.dot(Q_ss, Q_ss))

        trans_b = np.zeros(500, dtype=bool)
        for edge in [100, 200, 300, 400]:
            trans_b[edge : edge + 25] = True

        V_mean_b = float(np.mean(V_b))
        G_flow_b = self.rho_cp_hat * (V_mean_b / 60000.0)
        k_b = 1.0 + self.R_th_hat * G_flow_b
        Q_tr_b = self.rho_cp_hat * (V_b[0, trans_b] / 60000.0) * (T_out_b[0, trans_b] - T_in_b[0, trans_b])
        c_flow_v_b = self.R_th_hat * float(np.sqrt(np.mean(Q_tr_b**2))) / V_mean_b

        best_score_b = np.inf
        best_lags_b = (1.0, 8.0)
        for tau_cp_c in np.arange(0.4, 2.2, 0.2):
            for tau_out_c in np.arange(4.5, 11.5, 0.5):
                Tcp_a, Tout_a, Tin_a, V_a = self._align_thermal(
                    T_cp_b, T_out_b, T_in_b, V_b, float(tau_cp_c), float(tau_out_c), float(tau_out_c), dt
                )
                Q_a = self.rho_cp_hat * (V_a[0, trans_b] / 60000.0) * (Tout_a[0, trans_b] - Tin_a[0, trans_b])
                r_lin = (Tcp_a[0, trans_b] - Tout_a[0, trans_b]) - self.R_th_hat * Q_a
                noise_v = self._thermal_noise_floor(
                    float(tau_cp_c), float(tau_out_c), float(tau_out_c),
                    k_b, c_flow_v_b, sig2_cp, sig2_out, sig2_in, sig2_V, dt
                )
                score = float(np.mean(r_lin**2)) - noise_v
                if score < best_score_b:
                    best_score_b = score
                    best_lags_b = (float(tau_cp_c), float(tau_out_c))

        self.tau_cp_hat, self.tau_out_hat = best_lags_b

        # --- Phase C: Supply-temp step lag ID for tau_in ---
        sl_c = slice(tB_end, T)
        T_cp_c = data["T_cp_meas"][:, sl_c]
        T_out_c = data["T_out_meas"][:, sl_c]
        T_in_c = data["T_in_meas"][:, sl_c]
        V_c = data["V_meas"][:, sl_c]

        trans_c = np.zeros(300, dtype=bool)
        for edge in [60, 120, 180, 240]:
            trans_c[edge : edge + 25] = True

        V_mean_c = float(np.mean(V_c))
        G_flow_c = self.rho_cp_hat * (V_mean_c / 60000.0)
        k_c = 1.0 + self.R_th_hat * G_flow_c
        Q_tr_c = self.rho_cp_hat * (V_c[0, trans_c] / 60000.0) * (T_out_c[0, trans_c] - T_in_c[0, trans_c])
        c_flow_v_c = self.R_th_hat * float(np.sqrt(np.mean(Q_tr_c**2))) / V_mean_c

        best_score_c = np.inf
        best_tau_in = self.tau_out_hat
        for tau_in_c in np.arange(0.5, 10.5, 0.5):
            Tcp_a, Tout_a, Tin_a, V_a = self._align_thermal(
                T_cp_c, T_out_c, T_in_c, V_c, self.tau_cp_hat, self.tau_out_hat, float(tau_in_c), dt
            )
            Q_a = self.rho_cp_hat * (V_a[0, trans_c] / 60000.0) * (Tout_a[0, trans_c] - Tin_a[0, trans_c])
            r_lin = (Tcp_a[0, trans_c] - Tout_a[0, trans_c]) - self.R_th_hat * Q_a
            noise_v = self._thermal_noise_floor(
                self.tau_cp_hat, self.tau_out_hat, float(tau_in_c),
                k_c, c_flow_v_c, sig2_cp, sig2_out, sig2_in, sig2_V, dt
            )
            score = float(np.mean(r_lin**2)) - noise_v
            if score < best_score_c:
                best_score_c = score
                best_tau_in = float(tau_in_c)

        self.tau_in_hat = best_tau_in

    def compute_residuals(self, data: dict[str, np.ndarray], dt: float = 1.0) -> dict[str, np.ndarray]:
        """Compute physics-aware residuals + operating-point regressors (zero runtime Q_gpu usage)."""
        w = data["omega_meas"]
        V = data["V_meas"]
        T_bulk = 0.5 * (data["T_in_meas"] + data["T_out_meas"])
        mu_nom = np.exp(self.visc_slope_nom * (T_bulk - self.T_ref))

        dP_pump_hat = self.a_hat[0] * (w**2) + self.a_hat[1] * w * V + self.a_hat[2] * (V**2)
        r_P = data["dP_pump_meas"] - dP_pump_hat

        dP_cp_hat = self.c_hat[0] * mu_nom * V + self.c_hat[1] * (V**2)
        r_R = data["dP_cp_meas"] - dP_cp_hat

        Tcp_a, Tout_a, Tin_a, V_a = self._align_thermal(
            data["T_cp_meas"],
            data["T_out_meas"],
            data["T_in_meas"],
            V,
            self.tau_cp_hat,
            self.tau_out_hat,
            self.tau_in_hat,
            dt,
        )
        dT_a = Tout_a - Tin_a

        tau_max = max(self.tau_out_hat, self.tau_in_hat)
        a_cp = float(np.exp(-dt / self.tau_cp_hat)) if self.tau_cp_hat > 1e-6 else 0.0
        a_max = float(np.exp(-dt / tau_max)) if tau_max > 1e-6 else 0.0
        var_k = (a_cp / ((1.0 - a_cp) ** 2)) + (a_max / ((1.0 - a_max) ** 2))

        d_win = 4
        dV_dt = np.zeros_like(V_a)
        ddT_dt = np.zeros_like(dT_a)
        dV_dt[:, d_win:] = (V_a[:, d_win:] - V_a[:, :-d_win]) / (d_win * dt)
        ddT_dt[:, d_win:] = (dT_a[:, d_win:] - dT_a[:, :-d_win]) / (d_win * dt)
        dV_dt = np.clip(dV_dt, -0.25, 0.25)
        ddT_dt = np.clip(ddT_dt, -1.5, 1.5)

        Q_a_uncomp = self.rho_cp_hat * (V_a * dT_a / 60000.0)
        Q_a = self.rho_cp_hat * ((V_a * dT_a + var_k * (dt**2) * dV_dt * ddT_dt) / 60000.0)

        r_th_degC = (Tcp_a - Tout_a) - self.R_th_hat * Q_a
        r_th_uncomp_degC = (Tcp_a - Tout_a) - self.R_th_hat * Q_a_uncomp

        Q_raw = self.rho_cp_hat * (V / 60000.0) * (data["T_out_meas"] - data["T_in_meas"])
        r_th_naive_degC = (data["T_cp_meas"] - data["T_out_meas"]) - self.R_th_hat * Q_raw

        return {
            "r_R": r_R,
            "r_P": r_P,
            "r_th": r_th_degC,
            "r_th_uncomp": r_th_uncomp_degC,
            "r_th_block": block_mean(r_th_degC, self.block_s),
            "r_th_naive": r_th_naive_degC,
            "dP_cp_hat": np.maximum(dP_cp_hat, 1.0),
            "Q_a_block": np.maximum(block_mean(Q_a, self.block_s), 50.0),
            "a0_w2": self.a_hat[0] * (w**2),
        }

    @staticmethod
    def _cusum_batch(z: np.ndarray, k_sigma: float) -> np.ndarray:
        S = np.zeros_like(z)
        for i in range(1, z.shape[1]):
            S[:, i] = np.maximum(0.0, S[:, i - 1] + z[:, i] - k_sigma)
        return S

    def calibrate_thresholds(
        self, cal_data: dict[str, np.ndarray], target_quantile: float = 0.997, margin: float = 1.25, dt: float = 1.0
    ) -> None:
        """Calibrate & FREEZE residual moments, CUSUM thresholds, Bartlett variances, and HF jitter baseline."""
        res = self.compute_residuals(cal_data, dt=dt)
        w_idx = self.warmup_s
        wb_idx = self.warmup_s // self.block_s

        self.hf_rR_sigma = float(np.std(np.diff(res["r_R"][:, w_idx:], axis=1)) / np.sqrt(2.0))

        configs = [
            ("r_R", res["r_R"][:, w_idx:], +1.0, 1.0),
            ("r_P", res["r_P"][:, w_idx:], -1.0, 1.0),
            ("r_th", res["r_th_block"][:, wb_idx:], +1.0, 1.0),
        ]
        for name, arr, direction, k_sig in configs:
            mu = float(np.mean(arr))
            sig = float(np.std(arr)) + 1e-9
            self.stats[name] = (mu, sig, direction, k_sig)

            x0 = arr[:, :-1] - mu
            x1 = arr[:, 1:] - mu
            rho1 = float(np.sum(x0 * x1) / (np.sqrt(np.sum(x0**2) * np.sum(x1**2)) + 1e-12))
            rho1_pos = float(np.clip(rho1, 0.0, 0.85))
            self.rho1_cal[name] = rho1
            self.r_eff[name] = (sig**2) * ((1.0 + rho1_pos) / (1.0 - rho1_pos))

            z = direction * (arr - mu) / sig
            S = self._cusum_batch(z, k_sig)
            max_S = np.max(S, axis=1)
            self.thresholds[name] = max(float(np.quantile(max_S, target_quantile) * margin), 6.0)

    def evaluate_batch(self, data: dict[str, np.ndarray], dt: float = 1.0) -> dict[str, object]:
        """Run all 3 frozen CUSUM detectors and output raw 3-bit + HF-jitter-resolved classes."""
        res = self.compute_residuals(data, dt=dt)
        B, T = data["V_meas"].shape
        w_idx = self.warmup_s
        wb_idx = self.warmup_s // self.block_s

        arrays = {
            "r_R": (res["r_R"][:, w_idx:], w_idx, 1),
            "r_P": (res["r_P"][:, w_idx:], w_idx, 1),
            "r_th": (res["r_th_block"][:, wb_idx:], wb_idx, self.block_s),
        }

        alarms, t_detect = {}, {}
        for name, (arr, offset, step_s) in arrays.items():
            mu, sig, direction, k_sig = self.stats[name]
            z = direction * (arr - mu) / sig
            S = self._cusum_batch(z, k_sig)
            hit = S > self.thresholds[name]
            tripped = np.any(hit, axis=1)
            first_idx = np.argmax(hit, axis=1)
            times = np.where(tripped, (first_idx + offset + 1) * step_s - 1, -1.0)
            alarms[name] = tripped
            t_detect[name] = times

        aR, aP, aTh = alarms["r_R"], alarms["r_P"], alarms["r_th"]
        pred_3bit = np.full(B, "healthy", dtype=object)
        pred_3bit[aR & (~aP) & aTh] = "fouling"
        pred_3bit[aR & (~aP) & (~aTh)] = "hydraulic_clog"
        pred_3bit[(~aR) & (~aP) & aTh] = "tim_degradation"
        pred_3bit[(~aR) & aP & (~aTh)] = "pump_wear"
        pred_3bit[aR & aP & aTh] = "air_entrainment"
        pred_3bit[(aR & aP & (~aTh)) | ((~aR) & aP & aTh)] = "ambiguous"

        pred_hf = pred_3bit.copy()
        hf_ratios = np.ones(B, dtype=float)
        triple_idxs = np.where(aR & aP & aTh)[0]
        for idx in triple_idxs:
            t_start_hf = int(max(t_detect["r_R"][idx], t_detect["r_P"][idx]))
            if T - t_start_hf < 40:
                t_start_hf = max(w_idx, T - 80)
            seg = res["r_R"][idx, t_start_hf:]
            hf_sig = float(np.std(np.diff(seg)) / np.sqrt(2.0))
            ratio = hf_sig / max(self.hf_rR_sigma, 1e-6)
            hf_ratios[idx] = ratio
            pred_hf[idx] = "air_entrainment" if ratio > self.hf_jitter_ratio_thresh else "simultaneous_fouling_pump"

        return {
            "alarms": alarms,
            "t_detect": t_detect,
            "pred_3bit": pred_3bit,
            "pred_hf": pred_hf,
            "hf_ratios": hf_ratios,
            "residuals": res,
        }

    def predict_worst_case_vec(
        self,
        delta_h: np.ndarray,
        dR_th: np.ndarray,
        d_p: np.ndarray,
        Q_max: float = 1200.0,
        T_in_max: float = 31.5,
        w_max: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized worst-case (T_cp_worst, V_max) using ONLY commissioned detector parameters."""
        delta_h = np.maximum(np.asarray(delta_h, dtype=float), 0.0)
        dR_th = np.maximum(np.asarray(dR_th, dtype=float), 0.0)
        eta_h = np.clip(1.0 - np.asarray(d_p, dtype=float), 0.05, 1.2)

        a0_h, a1_h, a2_h = float(self.a_hat[0]), float(self.a_hat[1]), float(self.a_hat[2])
        T_bulk = np.full_like(delta_h, T_in_max + 3.0)
        V_tot = np.full_like(delta_h, 3.0)
        G_flow = np.full_like(delta_h, 200.0)

        for _ in range(5):
            mu_rel = np.clip(np.exp(self.visc_slope_nom * (T_bulk - self.T_ref)), 0.65, 1.35)
            c1_tot = (self.c_hat[0] * (1.0 + delta_h) + self.c_man_hat[0]) * mu_rel
            c2_tot = self.c_hat[1] * (1.0 + delta_h) + self.c_man_hat[1]
            A = np.maximum(c2_tot - a2_h, 1e-6)
            B = c1_tot - a1_h * w_max
            C = -eta_h * a0_h * (w_max ** 2)
            V_tot = (-B + np.sqrt(np.maximum(B * B - 4.0 * A * C, 1e-9))) / (2.0 * A)
            G_flow = self.rho_cp_hat * (V_tot / 60000.0)
            T_bulk = T_in_max + 0.5 * (Q_max / G_flow)

        T_cp_worst = T_in_max + Q_max / G_flow + Q_max * (self.R_th_hat + dR_th)
        return T_cp_worst, V_tot

    def export_commissioned_json(self, path: str, d_p_crit: float | None = None) -> None:
        payload = {
            "T_ref": float(self.T_ref),
            "rho_cp_hat": float(self.rho_cp_hat),
            "visc_slope_nom": float(self.visc_slope_nom),
            "a_hat": [float(v) for v in self.a_hat],
            "c_hat": [float(v) for v in self.c_hat],
            "c_man_hat": [float(v) for v in self.c_man_hat],
            "tau_cp_hat": float(self.tau_cp_hat),
            "tau_out_hat": float(self.tau_out_hat),
            "tau_in_hat": float(self.tau_in_hat),
            "R_th_hat": float(self.R_th_hat),
            "hf_rR_sigma": float(self.hf_rR_sigma),
            "hf_jitter_ratio_thresh": float(self.hf_jitter_ratio_thresh),
            "stats": {k: [float(x) for x in v] for k, v in self.stats.items()},
            "thresholds": {k: float(v) for k, v in self.thresholds.items()},
            "r_eff": {k: float(v) for k, v in self.r_eff.items()},
            "d_p_crit": float(d_p_crit) if d_p_crit is not None else None,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


class DegradationRULTracker:
    """Frozen-prior Joseph-form Constant-Velocity Kalman Filter prognostics engine."""

    def __init__(
        self,
        detector: DTCFaultDetector,
        T_cp_limit: float = 66.0,
        V_min_limit: float = 2.75,
        Q_max: float = 1200.0,
        T_in_max: float = 31.5,
        w_max: float = 1.0,
    ):
        self.det = detector
        self.T_cp_limit = T_cp_limit
        self.V_min_limit = V_min_limit
        self.Q_max = Q_max
        self.T_in_max = T_in_max
        self.w_max = w_max

        self.qa_hyd = (1.5e-6) ** 2
        self.qa_th = (2.5e-8) ** 2
        self.qa_pump = (1.2e-6) ** 2
        self.epistemic_dp_frac = 0.025

        lo, hi = 0.0, 0.90
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            _, v_mid = self.det.predict_worst_case_vec(
                np.array([0.0]), np.array([0.0]), np.array([mid]), Q_max, T_in_max, w_max
            )
            if v_mid[0] > V_min_limit:
                lo = mid
            else:
                hi = mid
        self.d_p_crit = 0.5 * (lo + hi)

    @staticmethod
    def _run_cv_kf(
        y: np.ndarray, h: np.ndarray, dt: float, r_var: float, q_a: float, p0_diag: tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        N = len(y)
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=float)
        Q = q_a * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]], dtype=float)
        I2 = np.eye(2, dtype=float)

        x = np.zeros(2, dtype=float)
        P = np.diag(np.array(p0_diag, dtype=float))
        x_hist = np.zeros((N, 2), dtype=float)
        P_hist = np.zeros((N, 2, 2), dtype=float)

        for k in range(N):
            if k > 0:
                x = F @ x
                P = F @ P @ F.T + Q
            H = np.array([h[k], 0.0], dtype=float)
            S = float(H @ P @ H + r_var)
            K = (P @ H) / S
            x = x + K * float(y[k] - H @ x)
            I_KH = I2 - np.outer(K, H)
            P = I_KH @ P @ I_KH.T + np.outer(K, K) * r_var
            P = 0.5 * (P + P.T)
            x_hist[k] = x
            P_hist[k] = P
        return x_hist, P_hist

    def track_thermal_envelope_rul(
        self,
        res: dict[str, np.ndarray],
        run_idx: int,
        t_start_h: int,
        eval_times: list[int],
        include_pump: bool = False,
        t_start_p: int | None = None,
        n_mc: int = 400,
        horizon_max: float = 4000.0,
        seed: int = 0,
    ) -> dict[int, dict[str, float]]:
        rng = np.random.default_rng(seed)
        mu_R = self.det.stats["r_R"][0]
        mu_th = self.det.stats["r_th"][0]
        bs = self.det.block_s

        y_h = res["r_R"][run_idx, t_start_h:] - mu_R
        h_h = res["dP_cp_hat"][run_idx, t_start_h:]
        xh, Ph = self._run_cv_kf(y_h, h_h, 1.0, self.det.r_eff["r_R"], self.qa_hyd, (0.25, 1e-4))

        b_start = t_start_h // bs
        y_th = res["r_th_block"][run_idx, b_start:] - mu_th
        h_th = res["Q_a_block"][run_idx, b_start:]
        xth, Pth = self._run_cv_kf(y_th, h_th, float(bs), self.det.r_eff["r_th"], self.qa_th, (1e-4, 1e-8))

        if include_pump:
            ts_p = t_start_p if t_start_p is not None else t_start_h
            mu_P = self.det.stats["r_P"][0]
            y_p = -(res["r_P"][run_idx, ts_p:] - mu_P)
            h_p = res["a0_w2"][run_idx, ts_p:]
            xp, Pp = self._run_cv_kf(y_p, h_p, 1.0, self.det.r_eff["r_P"], self.qa_pump, (0.25, 1e-4))
        else:
            ts_p, xp, Pp = t_start_h, None, None

        preds = {}
        for t_ev in eval_times:
            ih = max(0, min(t_ev - t_start_h, len(xh) - 1))
            ith = max(0, min((t_ev // bs) - b_start, len(xth) - 1))
            ip = max(0, min(t_ev - ts_p, len(xp) - 1)) if include_pump else 0

            s_h = rng.multivariate_normal(xh[ih], Ph[ih] + np.diag([1e-12, 1e-18]), size=n_mc)
            s_th = rng.multivariate_normal(xth[ith], Pth[ith] + np.diag([1e-14, 1e-20]), size=n_mc)
            s_p = (
                rng.multivariate_normal(xp[ip], Pp[ip] + np.diag([1e-12, 1e-18]), size=n_mc)
                if include_pump
                else None
            )

            lo_p, hi_p = 0.0, horizon_max
            for _ in range(18):
                mid = 0.5 * (lo_p + hi_p)
                dp_pt = xp[ip, 0] + max(xp[ip, 1], 1e-9) * mid if include_pump else 0.0
                tcp_p, _ = self.det.predict_worst_case_vec(
                    np.array([xh[ih, 0] + max(xh[ih, 1], 1e-9) * mid]),
                    np.array([xth[ith, 0] + max(xth[ith, 1], 1e-11) * mid]),
                    np.array([dp_pt]),
                    self.Q_max, self.T_in_max, self.w_max,
                )
                if tcp_p[0] < self.T_cp_limit:
                    lo_p = mid
                else:
                    hi_p = mid
            tau_est = max(0.5 * (lo_p + hi_p), 50.0)

            dh0 = np.maximum(s_h[:, 0], 0.0)
            rh = np.maximum(s_h[:, 1] + rng.normal(0.0, np.sqrt(self.qa_hyd * tau_est / 3.0), n_mc), 1e-9)
            dR0 = np.maximum(s_th[:, 0], 0.0)
            rth = np.maximum(s_th[:, 1] + rng.normal(0.0, np.sqrt(self.qa_th * tau_est / 3.0), n_mc), 1e-11)
            if include_pump:
                dp0 = np.maximum(s_p[:, 0], 0.0)
                rp = np.maximum(s_p[:, 1] + rng.normal(0.0, np.sqrt(self.qa_pump * tau_est / 3.0), n_mc), 1e-9)
            else:
                dp0 = np.zeros(n_mc, dtype=float)
                rp = np.zeros(n_mc, dtype=float)

            lo = np.zeros(n_mc, dtype=float)
            hi = np.full(n_mc, horizon_max, dtype=float)
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                tcp_m, _ = self.det.predict_worst_case_vec(
                    dh0 + rh * mid, dR0 + rth * mid, dp0 + rp * mid, self.Q_max, self.T_in_max, self.w_max
                )
                lo = np.where(tcp_m < self.T_cp_limit, mid, lo)
                hi = np.where(tcp_m < self.T_cp_limit, hi, mid)

            rul_draws = 0.5 * (lo + hi)
            preds[t_ev] = {
                "p05": float(np.percentile(rul_draws, 5)),
                "p50": float(np.percentile(rul_draws, 50)),
                "p95": float(np.percentile(rul_draws, 95)),
            }
        return preds

    def track_pump_wear_rul(
        self,
        res: dict[str, np.ndarray],
        run_idx: int,
        t_start: int,
        eval_times: list[int],
        n_mc: int = 400,
        horizon_max: float = 4000.0,
        seed: int = 0,
    ) -> dict[int, dict[str, float]]:
        rng = np.random.default_rng(seed)
        mu_P = self.det.stats["r_P"][0]
        y_p = -(res["r_P"][run_idx, t_start:] - mu_P)
        h_p = res["a0_w2"][run_idx, t_start:]
        xp, Pp = self._run_cv_kf(y_p, h_p, 1.0, self.det.r_eff["r_P"], self.qa_pump, (0.25, 1e-4))

        preds = {}
        for t_ev in eval_times:
            ip = max(0, min(t_ev - t_start, len(xp) - 1))
            s_p = rng.multivariate_normal(xp[ip], Pp[ip] + np.diag([1e-12, 1e-18]), size=n_mc)
            tau_est = np.clip((self.d_p_crit - xp[ip, 0]) / max(xp[ip, 1], 1e-7), 50.0, horizon_max)

            d_p_crit_draws = np.maximum(
                rng.normal(self.d_p_crit, self.epistemic_dp_frac * self.d_p_crit, size=n_mc), 0.10
            )
            dp0 = np.maximum(s_p[:, 0], 0.0)
            rp = np.maximum(s_p[:, 1] + rng.normal(0.0, np.sqrt(self.qa_pump * tau_est / 3.0), n_mc), 1e-8)
            rul_draws = np.clip((d_p_crit_draws - dp0) / rp, 0.0, horizon_max)
            preds[t_ev] = {
                "p05": float(np.percentile(rul_draws, 5)),
                "p50": float(np.percentile(rul_draws, 50)),
                "p95": float(np.percentile(rul_draws, 95)),
            }
        return preds


def make_random_scenarios(B: int, T: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Generate B  GPU workloads (500-600 W idle, 1,020-1,180 W bursts) & +/-1.5 C T_in drift."""
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)[None, :]

    base = rng.uniform(500.0, 600.0, size=(B, 1))
    Q_gpu = np.repeat(base, T, axis=1)
    for b in range(B):
        for win_start in range(55, max(56, T - 140), 240):
            t0 = int(rng.integers(win_start, min(win_start + 85, T - 95)))
            dur = int(rng.integers(60, 95))
            Q_gpu[b, t0 : min(t0 + dur, T)] = rng.uniform(1020.0, 1180.0)

    per1 = rng.uniform(140.0, 220.0, size=(B, 1))
    per2 = rng.uniform(55.0, 90.0, size=(B, 1))
    ph1 = rng.uniform(0.0, 2.0 * np.pi, size=(B, 1))
    ph2 = rng.uniform(0.0, 2.0 * np.pi, size=(B, 1))
    T_in = 30.0 + 1.10 * np.sin(2.0 * np.pi * t / per1 + ph1) + 0.40 * np.sin(2.0 * np.pi * t / per2 + ph2)
    return Q_gpu, T_in


def main():
    t0_wall = time.perf_counter()

    # --- Gate 0: Exact discrete lead-lag cancellation ---
    step_sig = np.zeros((1, 200))
    step_sig[0, 40:] = 3.0
    assert np.allclose(
        lead_lag_batch(lpf_batch(step_sig, 4.0, 1.0), 4.0, 8.0, 1.0),
        lpf_batch(step_sig, 8.0, 1.0),
        atol=1e-12,
    ), "Discrete lead-lag pole-zero cancellation failed!"

    plant = TrueDTCPlant()
    det = DTCFaultDetector()

    # 
    # DEVELOPMENT PHASE (SEEDS 101..299): COMMISSION & FREEZE ALL THRESHOLDS
    # 
    det.fit_commissioning(plant, seed=101)
    true_rho_cp = plant.rho * plant.cp
    print("=== 1. Data-Driven Commissioning (Development Seed 101; Parameters Frozen After) ===")
    print(f"Commissioning phi=V/w span:   [{det.phi_span_comm[0]:.2f}, {det.phi_span_comm[1]:.2f}]")
    print(f"Pump [a0, a1, a2]:            {np.round(det.a_hat, 3)}  (True: [{plant.a0}, {-plant.a1}, {-plant.a2}])")
    print(f"Cold plate [c1, c2] @ 30C:    {np.round(det.c_hat, 3)}  (True: [{plant.c1_cp_nom}, {plant.c2_cp_nom}])")
    print(f"Nominal manifold [c1m, c2m]:  {np.round(det.c_man_hat, 3)}  (True: [{plant.c1_man_nom}, {plant.c2_man_nom}])")
    print(f"Caloric rho*cp:               {det.rho_cp_hat/1e6:.4f} MJ/(m3*K)  (True: {true_rho_cp/1e6:.4f})")
    print(f"Identified R_th_hat:          {det.R_th_hat*1e3:.2f} mK/W  (True: {plant.R_th_nom*1e3:.2f} mK/W)")
    print(f"Lags [tau_cp, out, in]:       [{det.tau_cp_hat:.1f}, {det.tau_out_hat:.1f}, {det.tau_in_hat:.1f}] s  "
          f"(True: [{plant.tau_cp:.1f}, {plant.tau_out:.1f}, {plant.tau_in:.1f}] s)\n")

    assert abs(det.a_hat[0] - plant.a0) / plant.a0 < 0.03, "a0 ID error > 3%"
    assert det.a_hat[1] < 0.0 and det.a_hat[2] < 0.0, "Pump curve a1/a2 signs invalid!"
    assert abs(det.c_hat[0] - plant.c1_cp_nom) / plant.c1_cp_nom < 0.06, "c1 ID error > 6%"
    assert abs(det.c_hat[1] - plant.c2_cp_nom) / plant.c2_cp_nom < 0.06, "c2 ID error > 6%"
    assert abs(det.rho_cp_hat - true_rho_cp) / true_rho_cp < 0.015, "Caloric rho*cp ID error > 1.5%"
    assert abs(det.R_th_hat - plant.R_th_nom) / plant.R_th_nom < 0.025, "R_th ID error > 2.5%"
    assert abs(det.tau_cp_hat - plant.tau_cp) <= 0.4 + 1e-9, "tau_cp ID error > 0.4 s"
    assert abs(det.tau_out_hat - plant.tau_out) <= 0.5 + 1e-9, "tau_out ID error > 0.5 s"
    assert abs(det.tau_in_hat - plant.tau_in) <= 0.5 + 1e-9, "tau_in ID error > 0.5 s"

    q_cal, tin_cal = make_random_scenarios(300, 600, seed=202)
    cal_data = plant.simulate(q_cal, tin_cal, pid_enabled=True, fault_mode="healthy", seed=203)
    det.calibrate_thresholds(cal_data, target_quantile=0.997, margin=1.25)
    rul_engine = DegradationRULTracker(det, T_cp_limit=66.0, V_min_limit=2.75, Q_max=1200.0, T_in_max=31.5, w_max=1.0)
    print("FROZEN CUSUM thresholds (h_sigma):", {k: round(v, 2) for k, v in det.thresholds.items()})
    print(f"FROZEN HF r_R baseline sigma:     {det.hf_rR_sigma:.3f} kPa (ratio thresh={det.hf_jitter_ratio_thresh:.2f})")
    print(f"FROZEN d_p_crit (V_max=2.75 L/m): {rul_engine.d_p_crit:.3f} (epistemic +-2.5% prior)\n")

    # 
    # FROZEN UNSEEN-SEED AUDIT (SEEDS 10000+ ONLY — ZERO PARAMETER TUNING BELOW)
    # 

    # --- 2. Healthy PID Headroom & Transient Immunity (Unseen Seed 10000) ---
    t = np.arange(600, dtype=float)
    q_ab = np.full((1, 600), 550.0)
    q_ab[0, 80:160] = 1150.0
    q_ab[0, 320:400] = 1150.0
    tin_ab = (30.0 + 1.10 * np.sin(2.0 * np.pi * t / 160.0) + 0.40 * np.sin(2.0 * np.pi * t / 65.0))[None, :]
    ab_healthy = plant.simulate(q_ab, tin_ab, pid_enabled=True, fault_mode="healthy", seed=10000)
    res_ab = det.compute_residuals(ab_healthy)

    w_max_healthy = float(np.max(ab_healthy["omega_meas"][0, 40:]))
    w_span_healthy = float(np.ptp(ab_healthy["omega_meas"][0, 40:]))
    naive_p2p = float(np.ptp(res_ab["r_th_naive"][0, 40:]))
    align_p2p = float(np.ptp(res_ab["r_th"][0, 40:]))
    align_blk_p2p = float(np.ptp(res_ab["r_th_block"][0, 8:]))

    print("=== 2. Unsaturated PID Headroom & 1,150 W Burst Immunity (Fresh Seed 10000) ===")
    print(f"Healthy PID speed range:        min={np.min(ab_healthy['omega_meas'][0, 40:]):.3f}, "
          f"max={w_max_healthy:.3f} (NO saturation at w=1.00; span={w_span_healthy:.3f})")
    print(f"Naive linear r_th p2p (1 Hz):   {naive_p2p:.2f} degC")
    print(f"Aligned + comp r_th p2p (1 Hz): {align_p2p:.2f} degC  ({naive_p2p / align_p2p:.1f}x reduction)")
    print(f"Aligned + comp r_th p2p (5 s):  {align_blk_p2p:.2f} degC")
    assert w_max_healthy < 0.95, f"Healthy PID saturated during 1,150 W burst (max w={w_max_healthy:.3f})!"
    assert naive_p2p / align_p2p > 6.0, "Lag alignment failed to achieve >6x transient suppression"

    # --- 3. Held-Out Healthy FAR (1,000 Fresh Unseen 10-Min Runs, Seeds 10001/10002) ---
    q_h, tin_h = make_random_scenarios(1000, 600, seed=10001)
    h_data = plant.simulate(q_h, tin_h, pid_enabled=True, fault_mode="healthy", seed=10002)
    h_eval = det.evaluate_batch(h_data)
    n_fa = int(np.sum(h_eval["pred_3bit"] != "healthy"))
    far = n_fa / 1000.0
    ci_lo, ci_hi = wilson_ci(n_fa, 1000)
    far_upper_rack = ci_hi if n_fa == 0 else far
    mtbfa_plate_days = (10.0 / max(far_upper_rack, 1e-6)) / (60.0 * 24.0)
    mtbfa_rack72_hrs = (10.0 / (72.0 * max(far_upper_rack, 1e-6))) / 60.0

    print("\n=== 3. Fresh-Seed Held-Out Healthy FAR Audit (1,000 Unseen 10-Min Runs) ===")
    print(f"Combined FAR: {n_fa} / 1000 ({far*100:.2f}%, 95% Wilson CI: [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%])")
    print(f"Per-channel:  r_R={int(h_eval['alarms']['r_R'].sum())}, "
          f"r_P={int(h_eval['alarms']['r_P'].sum())}, r_th={int(h_eval['alarms']['r_th'].sum())}")
    print(f"Rack-scale reality check (at {'95% CI upper' if n_fa==0 else 'point'} FAR={far_upper_rack*100:.2f}%): "
          f"~{mtbfa_plate_days:.1f} days/plate => ~{mtbfa_rack72_hrs:.1f} hrs across a 72-GPU rack")
    assert far <= 0.015, f"Fresh-seed FAR {far*100:.2f}% exceeded frozen 1.5% gate!"

    # --- 4. Fresh-Seed 6-Class Isolation (5 Single + 1 Simultaneous Fault; 200 Runs Each) ---
    fault_specs = [
        ("fouling", 0.20, ["r_R", "r_th"]),
        ("hydraulic_clog", 0.20, ["r_R"]),
        ("tim_degradation", 0.20, ["r_th"]),
        ("pump_wear", 0.20, ["r_P"]),
        ("air_entrainment", 0.15, ["r_R", "r_P", "r_th"]),
        ("simultaneous_fouling_pump", 0.20, ["r_R", "r_P", "r_th"]),
    ]
    classes_hf = ["healthy", "fouling", "hydraulic_clog", "tim_degradation", "pump_wear",
                  "air_entrainment", "simultaneous_fouling_pump", "ambiguous"]

    print("\n=== 4. Fresh-Seed 6-Class Isolation (5 Single + 1 Simultaneous Fault; 200 Runs Each) ===")
    hdr = f"{'True Fault':<25}" + "".join(f"{c[:8]:>9}" for c in classes_hf) + " | 95% CI / Iso Lat"
    print(hdr)
    print("-" * len(hdr))

    t_fault = 200.0
    sample_runs = {"healthy": ab_healthy}
    d2_results = {}
    for idx, (mode, sev, req_ch) in enumerate(fault_specs):
        q_f, tin_f = make_random_scenarios(200, 600, seed=11000 + idx)
        f_data = plant.simulate(
            q_f, tin_f, pid_enabled=True, fault_mode=mode, fault_severity=sev, t_fault=int(t_fault), seed=11100 + idx
        )
        f_eval = det.evaluate_batch(f_data)
        d2_results[mode] = (f_data, f_eval)
        sample_runs[mode] = plant.simulate(
            q_ab, tin_ab, pid_enabled=True, fault_mode=mode, fault_severity=sev, t_fault=int(t_fault), seed=11200 + idx
        )

        counts = [int(np.sum(f_eval["pred_hf"] == c)) for c in classes_hf]
        k_ok = int(np.sum(f_eval["pred_hf"] == mode))
        lo_c, hi_c = wilson_ci(k_ok, 200)
        td_mat = np.vstack([f_eval["t_detect"][ch] for ch in req_ch])
        valid = np.all(td_mat >= t_fault, axis=0)
        iso_lat = np.max(td_mat[:, valid], axis=0) - t_fault
        lat_s = f"{np.median(iso_lat):4.1f} s" if np.any(valid) else "N/A"
        print(f"{mode:<25}" + "".join(f"{n:>9d}" for n in counts) + f" | [{lo_c*100:4.1f},{hi_c*100:5.1f}]% {lat_s}")
        assert k_ok / 200.0 >= 0.95, f"Fresh-seed {mode} accuracy below 95%: {k_ok}/200"

    pw_data, pw_eval = d2_results["pump_wear"]
    sim_data, sim_eval = d2_results["simultaneous_fouling_pump"]
    air_data, air_eval = d2_results["air_entrainment"]
    pw_xtalk = int(pw_eval["alarms"]["r_R"].sum())
    w_pw_burst_max = float(np.max(sample_runs["pump_wear"]["omega_meas"][0, 320:400]))
    w_h_mean = float(np.mean(h_data["omega_meas"][:, 320:]))
    w_pw_mean = float(np.mean(pw_data["omega_meas"][:, 320:]))
    sim_3bit_coll = int(np.sum(sim_eval["pred_3bit"] == "air_entrainment"))
    sim_hf_sep = int(np.sum(sim_eval["pred_hf"] == "simultaneous_fouling_pump"))

    print(f"\nPump-wear -> r_R cross-talk:              {pw_xtalk} / 200")
    print(f"PID burst masking (20% wear @ 1,150 W):   peak w={w_pw_burst_max:.3f} (<1.00 unsaturated!); "
          f"mean w: healthy={w_h_mean:.3f} vs wear={w_pw_mean:.3f}")
    print(f"Simultaneous fouling+pump 3-bit audit:    raw 3-bit collided w/ air in {sim_3bit_coll}/200; "
          f"HF-jitter resolved {sim_hf_sep}/200 "
          f"(med ratio: smooth={np.median(sim_eval['hf_ratios']):.2f} vs air={np.median(air_eval['hf_ratios']):.2f})")
    assert pw_xtalk <= 3, f"Pump-wear cross-talk exceeded bound ({pw_xtalk}/200)"
    assert w_pw_burst_max < 0.99 and (w_pw_mean - w_h_mean) > 0.04, "PID burst masking failed!"

    # --- 5. Extended MDF & Latency Sweep (0.5% to 20% Peak Degradation; 100 Fresh Runs / Cell) ---
    severities = [0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20]
    sev_modes = [("fouling", ["r_R", "r_th"]), ("pump_wear", ["r_P"]), ("tim_degradation", ["r_th"])]
    sev_table = {m: {"det_rate": [], "iso_rate": [], "med_lat": []} for m, _ in sev_modes}

    print("\n=== 5. Minimum Detectable Fault (MDF) & Latency Sweep (0.5% to 20%; 100 Fresh Runs / Cell) ===")
    print(f"{'Fault Mode':<18} | {'Sev':>6} | {'Any-Alarm Recall':>16} | {'Exact-Iso Recall':>16} | {'Med Iso Lat':>11}")
    print("-" * 79)
    for m_idx, (mode, req_ch) in enumerate(sev_modes):
        for s_idx, sev in enumerate(severities):
            q_s, tin_s = make_random_scenarios(100, 600, seed=12000 + m_idx * 20 + s_idx)
            s_data = plant.simulate(
                q_s, tin_s, pid_enabled=True, fault_mode=mode, fault_severity=sev, t_fault=200, seed=12500 + m_idx * 20 + s_idx
            )
            s_ev = det.evaluate_batch(s_data)
            any_det = float(np.mean(s_ev["pred_hf"] != "healthy"))
            exact_iso = float(np.mean(s_ev["pred_hf"] == mode))
            td_mat = np.vstack([s_ev["t_detect"][ch] for ch in req_ch])
            valid = np.all(td_mat >= 200.0, axis=0)
            med_lat = float(np.median(np.max(td_mat[:, valid], axis=0) - 200.0)) if np.any(valid) else np.nan
            sev_table[mode]["det_rate"].append(any_det * 100.0)
            sev_table[mode]["iso_rate"].append(exact_iso * 100.0)
            sev_table[mode]["med_lat"].append(med_lat)
            lat_str = f"{med_lat:6.1f} s" if np.isfinite(med_lat) else "    N/A"
            print(f"{mode:<18} | {sev*100:5.1f}% | {any_det*100:15.1f}% | {exact_iso*100:15.1f}% | {lat_str}")

    print("\nMinimum Detectable Fault Summary (lowest tested severity with >=90% recall):")
    for mode, _ in sev_modes:
        iso_arr = sev_table[mode]["iso_rate"]
        det_arr = sev_table[mode]["det_rate"]
        mdf_det = next((f"{severities[i]*100:.1f}%" for i, v in enumerate(det_arr) if v >= 90.0), ">20%")
        mdf_iso = next((f"{severities[i]*100:.1f}%" for i, v in enumerate(iso_arr) if v >= 90.0), ">20%")
        print(f"  {mode:<18}: Any-Alarm MDF_90 = {mdf_det:<5} | Exact-Isolation MDF_90 = {mdf_iso}")

    # --- 6. Robustness & Uncalibrated Sensor-Drift Sensitivity Audit (100 Fresh Runs / Stress) ---
    print("\n=== 6. Robustness & Uncalibrated Sensor-Drift Audit (Frozen Detector, 100 Runs / Case) ===")
    print(f"{'Stress Perturbation (No Recalibration)':<40} | {'Healthy FAR':>11} | {'Fouling Iso':>11} | {'PumpWear Iso':>12}")
    print("-" * 84)
    stress_cases = [
        ("Nominal baseline (fresh 100 runs)", plant, 1.0, {}),
        ("2.0x white sensor noise (all channels)", plant, 2.0, {}),
        ("Glycol viscosity slope -2.6%/C (vs -2.1)", TrueDTCPlant(visc_slope=-0.026), 1.0, {}),
        ("Unmodeled bias: dP_cp +0.25 kPa", plant, 1.0, {"dP_cp": +0.25}),
        ("Unmodeled bias: dP_pump -0.35 kPa", plant, 1.0, {"dP_pump": -0.35}),
        ("Unmodeled bias: T_cp +0.15 degC", plant, 1.0, {"T_cp": +0.15}),
    ]
    for c_idx, (label, pl_use, ns_use, bias_use) in enumerate(stress_cases):
        q_st, tin_st = make_random_scenarios(100, 600, seed=13000 + c_idx)
        d_h = pl_use.simulate(q_st, tin_st, pid_enabled=True, fault_mode="healthy",
                              noise_scale=ns_use, sensor_bias=bias_use, seed=13100 + c_idx)
        d_f = pl_use.simulate(q_st, tin_st, pid_enabled=True, fault_mode="fouling", fault_severity=0.20,
                              noise_scale=ns_use, sensor_bias=bias_use, seed=13200 + c_idx)
        d_p = pl_use.simulate(q_st, tin_st, pid_enabled=True, fault_mode="pump_wear", fault_severity=0.20,
                              noise_scale=ns_use, sensor_bias=bias_use, seed=13300 + c_idx)
        far_st = float(np.mean(det.evaluate_batch(d_h)["pred_hf"] != "healthy")) * 100.0
        foul_st = float(np.mean(det.evaluate_batch(d_f)["pred_hf"] == "fouling")) * 100.0
        pw_st = float(np.mean(det.evaluate_batch(d_p)["pred_hf"] == "pump_wear")) * 100.0
        print(f"{label:<40} | {far_st:10.1f}% | {foul_st:10.1f}% | {pw_st:11.1f}%")

    # --- 7. Fresh-Seed  RUL Validation: Fouling, Pump Wear & Simultaneous (25 Runs Each) ---
    B_rul, T_rul, t_on = 25, 1800, 200
    lambdas = [0.50, 0.75]
    print("\n=== 7. Fresh-Seed RUL Validation (Frozen Priors; 25 Unseen MC Runs / Mode) ===")
    rul_demos = {}

    # 7A. Solo Coupled Fouling
    rng_f = np.random.default_rng(15001)
    q_rf, tin_rf = make_random_scenarios(B_rul, T_rul, seed=15002)
    f_rates = rng_f.uniform(0.35 / 1300.0, 0.35 / 950.0, size=(B_rul, 1))
    inc_f = np.zeros((B_rul, T_rul))
    inc_f[:, t_on:] = np.maximum(0.0, f_rates + rng_f.normal(0.0, 0.00018, size=(B_rul, T_rul - t_on)))
    f_traj = np.cumsum(inc_f, axis=1)
    f_data_r = plant.simulate(q_rf, tin_rf, pid_enabled=True, custom_foul=f_traj, seed=15003)
    f_ev_r = det.evaluate_batch(f_data_r)

    m_foul = {lam: {"ra": [], "alpha": [], "cov": [], "err": [], "serr": []} for lam in lambdas}
    for b in range(B_rul):
        tcp_c = np.array([plant.eval_true_worst_case(f_traj[b, i], 1.0)[0] for i in range(T_rul)])
        eol_i = np.where(tcp_c >= 66.0)[0]
        assert len(eol_i) > 0, f"Fouling run {b} did not reach EoL"
        t_eol = int(eol_i[0])
        t_start = max(det.warmup_s, int(f_ev_r["t_detect"]["r_R"][b]))
        eval_ts = [int(t_on + lam * (t_eol - t_on)) for lam in lambdas]
        preds = rul_engine.track_thermal_envelope_rul(f_ev_r["residuals"], b, t_start, eval_ts, False, seed=15100 + b)
        for lam, tev in zip(lambdas, eval_ts):
            tr = float(t_eol - tev)
            p = preds[tev]
            m_foul[lam]["ra"].append(1.0 - abs(p["p50"] - tr) / max(tr, 1.0))
            m_foul[lam]["alpha"].append(abs(p["p50"] - tr) <= 0.20 * tr)
            m_foul[lam]["cov"].append(p["p05"] <= tr <= p["p95"])
            m_foul[lam]["err"].append(abs(p["p50"] - tr))
            m_foul[lam]["serr"].append(p["p50"] - tr)
        if b == 0:
            dts = list(range(max(t_start + 80, 420), t_eol - 20, 40))
            dp = rul_engine.track_thermal_envelope_rul(f_ev_r["residuals"], 0, t_start, dts, False, seed=15199)
            rul_demos["Solo Coupled Fouling (EoL: T_cp=66C)"] = (t_eol, dts, dp)

    # 7B. Solo Pump Wear
    rng_p = np.random.default_rng(15201)
    q_rp, tin_rp = make_random_scenarios(B_rul, T_rul, seed=15202)
    p_rates = rng_p.uniform(0.353 / 1300.0, 0.353 / 950.0, size=(B_rul, 1))
    inc_p = np.zeros((B_rul, T_rul))
    inc_p[:, t_on:] = np.maximum(0.0, p_rates + rng_p.normal(0.0, 0.00022, size=(B_rul, T_rul - t_on)))
    eta_traj = np.clip(1.0 - np.cumsum(inc_p, axis=1), 0.35, 1.0)
    p_data_r = plant.simulate(q_rp, tin_rp, pid_enabled=True, custom_eta_pump=eta_traj, seed=15203)
    p_ev_r = det.evaluate_batch(p_data_r)

    m_pw = {lam: {"ra": [], "alpha": [], "cov": [], "err": [], "serr": []} for lam in lambdas}
    for b in range(B_rul):
        vm_c = np.array([plant.eval_true_worst_case(0.0, eta_traj[b, i])[1] for i in range(T_rul)])
        eol_i = np.where(vm_c <= 2.75)[0]
        assert len(eol_i) > 0, f"Pump wear run {b} did not reach EoL"
        t_eol = int(eol_i[0])
        t_start = max(det.warmup_s, int(p_ev_r["t_detect"]["r_P"][b]))
        eval_ts = [int(t_on + lam * (t_eol - t_on)) for lam in lambdas]
        preds = rul_engine.track_pump_wear_rul(p_ev_r["residuals"], b, t_start, eval_ts, seed=15300 + b)
        for lam, tev in zip(lambdas, eval_ts):
            tr = float(t_eol - tev)
            p = preds[tev]
            m_pw[lam]["ra"].append(1.0 - abs(p["p50"] - tr) / max(tr, 1.0))
            m_pw[lam]["alpha"].append(abs(p["p50"] - tr) <= 0.20 * tr)
            m_pw[lam]["cov"].append(p["p05"] <= tr <= p["p95"])
            m_pw[lam]["err"].append(abs(p["p50"] - tr))
            m_pw[lam]["serr"].append(p["p50"] - tr)
        if b == 0:
            dts = list(range(max(t_start + 80, 360), t_eol - 20, 40))
            dp = rul_engine.track_pump_wear_rul(p_ev_r["residuals"], 0, t_start, dts, seed=15399)
            rul_demos["Solo Pump Wear (EoL: V_max=2.75 L/m)"] = (t_eol, dts, dp)

    # 7C. Simultaneous Fouling + Pump Wear
    rng_s = np.random.default_rng(15401)
    q_rs, tin_rs = make_random_scenarios(B_rul, T_rul, seed=15402)
    sf_rates = rng_s.uniform(0.28 / 1300.0, 0.28 / 950.0, size=(B_rul, 1))
    sp_rates = rng_s.uniform(0.28 / 1300.0, 0.28 / 950.0, size=(B_rul, 1))
    inc_sf = np.zeros((B_rul, T_rul))
    inc_sp = np.zeros((B_rul, T_rul))
    inc_sf[:, t_on:] = np.maximum(0.0, sf_rates + rng_s.normal(0.0, 0.00014, size=(B_rul, T_rul - t_on)))
    inc_sp[:, t_on:] = np.maximum(0.0, sp_rates + rng_s.normal(0.0, 0.00016, size=(B_rul, T_rul - t_on)))
    sf_traj = np.cumsum(inc_sf, axis=1)
    seta_traj = np.clip(1.0 - np.cumsum(inc_sp, axis=1), 0.35, 1.0)
    s_data_r = plant.simulate(q_rs, tin_rs, pid_enabled=True, custom_foul=sf_traj, custom_eta_pump=seta_traj, seed=15403)
    s_ev_r = det.evaluate_batch(s_data_r)

    m_sim = {lam: {"ra": [], "alpha": [], "cov": [], "err": [], "serr": []} for lam in lambdas}
    for b in range(B_rul):
        tcp_c = np.array([plant.eval_true_worst_case(sf_traj[b, i], seta_traj[b, i])[0] for i in range(T_rul)])
        eol_i = np.where(tcp_c >= 66.0)[0]
        assert len(eol_i) > 0, f"Simultaneous run {b} did not reach EoL"
        t_eol = int(eol_i[0])
        ts_h = max(det.warmup_s, int(s_ev_r["t_detect"]["r_R"][b]))
        ts_p = max(det.warmup_s, int(s_ev_r["t_detect"]["r_P"][b]))
        eval_ts = [int(t_on + lam * (t_eol - t_on)) for lam in lambdas]
        preds = rul_engine.track_thermal_envelope_rul(
            s_ev_r["residuals"], b, ts_h, eval_ts, include_pump=True, t_start_p=ts_p, seed=15500 + b
        )
        for lam, tev in zip(lambdas, eval_ts):
            tr = float(t_eol - tev)
            p = preds[tev]
            m_sim[lam]["ra"].append(1.0 - abs(p["p50"] - tr) / max(tr, 1.0))
            m_sim[lam]["alpha"].append(abs(p["p50"] - tr) <= 0.20 * tr)
            m_sim[lam]["cov"].append(p["p05"] <= tr <= p["p95"])
            m_sim[lam]["err"].append(abs(p["p50"] - tr))
            m_sim[lam]["serr"].append(p["p50"] - tr)
        if b == 0:
            dts = list(range(max(max(ts_h, ts_p) + 80, 420), t_eol - 20, 40))
            dp = rul_engine.track_thermal_envelope_rul(
                s_ev_r["residuals"], 0, ts_h, dts, include_pump=True, t_start_p=ts_p, seed=15599
            )
            rul_demos["Simultaneous Fouling + Pump (T_cp=66C)"] = (t_eol, dts, dp)

    for title, md in [
        ("Solo Coupled Fouling (EoL: T_cp >= 66.0 C @ 1,200 W)", m_foul),
        ("Solo Pump Wear (EoL: V_max <= 2.75 L/min @ w=1.0)", m_pw),
        ("Simultaneous Fouling + Pump Wear (EoL: T_cp >= 66.0 C)", m_sim),
    ]:
        print(f"\n{title}:")
        for lam in lambdas:
            med_ra = float(np.median(md[lam]["ra"]))
            a_acc = float(np.mean(md[lam]["alpha"]))
            cov = float(np.mean(md[lam]["cov"]))
            mae = float(np.median(md[lam]["err"]))
            bias = float(np.median(md[lam]["serr"]))
            print(f"  lambda={lam:.2f} | Med RA={med_ra:.3f} | alpha-lambda(+-20%)={a_acc*100:5.1f}% "
                  f"| 90% CI Cov={cov*100:5.1f}% | Med |Err|={mae:5.1f} s | Bias={bias:+5.1f} s")
            assert med_ra >= 0.85, f"{title} Med RA < 0.85 at lambda={lam}"
            assert a_acc >= 0.80, f"{title} alpha-lambda < 80% at lambda={lam}"
            assert cov >= 0.70, f"{title} 90% CI Cov < 70% at lambda={lam}"

    det.export_commissioned_json("commissioned_params.json", d_p_crit=rul_engine.d_p_crit)
    print(f"\nALL FROZEN FRESH-SEED GATES PASSED in {time.perf_counter() - t0_wall:.1f} s.")
    print("Exported -> commissioned_params.json")

    # 
    # FIGURE 1: 4-PANEL PORTFOLIO DASHBOARD (MASKING, MDF+LATENCY, MULTI-FAULT)
    # 
    res_pw = det.compute_residuals(sample_runs["pump_wear"])
    res_sim = det.compute_residuals(sample_runs["simultaneous_fouling_pump"])
    res_air = det.compute_residuals(sample_runs["air_entrainment"])

    fig1, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))

    # Top-Left: Burst + T_in drift immunity
    ax = axes[0, 0]
    ax.plot(t, res_ab["r_th_naive"][0], color="tab:red", alpha=0.45, label="Naive Linear r_th")
    ax.plot(t, res_ab["r_th"][0], color="tab:green", lw=1.6, label="Lead-Lag + Commutation Comp")
    ax.set_title("A. Healthy 1,150 W Burst + +/-1.5 C Drift Immunity", fontsize=9.5)
    ax.set_ylabel("r_th (degC)")
    ax.set_xlabel("Time (s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Top-Right: Unsaturated PID feedback masking across both idle AND 1,150 W bursts
    ax = axes[0, 1]
    l1, = ax.plot(t, sample_runs["healthy"]["omega_meas"][0], color="gray", ls="--", label="Healthy PID w")
    l2, = ax.plot(t, sample_runs["pump_wear"]["omega_meas"][0], color="tab:blue", label="20% Wear PID w (unsaturated)")
    ax.axvline(200, color="k", ls=":", alpha=0.6)
    ax.set_ylim(0.28, 1.05)
    ax.set_ylabel("Pump Speed (w)")
    ax.set_xlabel("Time (s)")
    ax_r = ax.twinx()
    l3, = ax_r.plot(t, res_pw["r_P"][0], color="tab:purple", alpha=0.85, label="r_P (kPa)")
    l4, = ax_r.plot(t, res_pw["r_R"][0], color="tab:orange", alpha=0.85, label="r_R (0 xtalk)")
    ax_r.set_ylabel("Residuals (kPa)")
    ax.set_title("B. Unsaturated PID Masking & 0/200 Cross-Talk", fontsize=9.5)
    ax.legend(handles=[l1, l2, l3, l4], loc="lower left", fontsize=7.5, ncol=2)
    ax.grid(True, alpha=0.3)

    # Bottom-Left: Log-Scale MDF Recall (solid) + Median Isolation Latency (dashed)
    ax = axes[1, 0]
    ax_lat = ax.twinx()
    sev_pct = np.array([s * 100.0 for s in severities], dtype=float)
    handles_c = []
    for mode, short_lbl, col, mk in [
        ("fouling", "Fouling", "tab:orange", "o"),
        ("pump_wear", "Pump Wear", "tab:blue", "s"),
        ("tim_degradation", "TIM Deg.", "tab:green", "^"),
    ]:
        iso_vals = np.array(sev_table[mode]["iso_rate"], dtype=float)
        lat_vals = np.array(sev_table[mode]["med_lat"], dtype=float)
        lat_masked = np.where(iso_vals >= 50.0, lat_vals, np.nan)
        h_rec, = ax.plot(sev_pct, iso_vals, f"{mk}-", color=col, lw=1.9, ms=5, label=f"{short_lbl} Recall")
        h_lat, = ax_lat.plot(sev_pct, lat_masked, f"{mk}--", color=col, lw=1.2, ms=3.5, alpha=0.72, label=f"{short_lbl} Lat (s)")
        handles_c.extend([h_rec, h_lat])

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 3, 5, 10, 20]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.5%", "1%", "2%", "3%", "5%", "10%", "20%"]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_title("C. MDF Recall Knee (Solid) & Median Latency (Dashed)", fontsize=9.5)
    ax.set_xlabel("Peak Fault Severity (Log Scale, 100 Fresh Runs/Pt)")
    ax.set_ylabel("Exact Isolation Recall (%)")
    ax.set_ylim(-4, 108)
    ax_lat.set_ylabel("Median Isolation Latency (s)")
    ax_lat.set_ylim(0, 320)
    ax.legend(handles=handles_c, loc="center right", fontsize=7.0, ncol=2)
    ax.grid(True, alpha=0.3)

    # Bottom-Right: Simultaneous Fouling+Pump Wear vs Two-Phase Air
    ax = axes[1, 1]
    ax.plot(t, res_air["r_R"][0], color="tab:red", alpha=0.75, label="Air Entrainment r_R (noisy slugging)")
    ax.plot(t, res_sim["r_R"][0], color="tab:blue", alpha=0.85, label="Simultaneous Fouling+Pump r_R (smooth)")
    ax.axvline(200, color="k", ls=":", alpha=0.6)
    ax.set_title("D. Resolving (+,-,+) Collision via HF Hydraulic Jitter", fontsize=9.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("r_R (kPa)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/dtc_dashboard.png", dpi=150)

    # 
    # FIGURE 2: 3-PANEL RUL CONES (SOLO FOULING, SOLO PUMP, SIMULTANEOUS)
    # 
    fig2, axes2 = plt.subplots(1, 3, figsize=(14.0, 4.4))
    for ax, (title, (t_eol, ts_list, p_dict)) in zip(axes2, rul_demos.items()):
        ts_np = np.array(ts_list, dtype=float)
        true_r = t_eol - ts_np
        p05 = np.array([p_dict[ti]["p05"] for ti in ts_list])
        p50 = np.array([p_dict[ti]["p50"] for ti in ts_list])
        p95 = np.array([p_dict[ti]["p95"] for ti in ts_list])

        ax.plot(ts_np, true_r, "k-", lw=2.0, label="True RUL")
        ax.fill_between(ts_np, 0.80 * true_r, 1.20 * true_r, color="gray", alpha=0.22, label="+-20% alpha-lambda")
        ax.plot(ts_np, p50, "o-", color="tab:blue", ms=3.5, label="CV-KF Median")
        ax.fill_between(ts_np, p05, p95, color="tab:blue", alpha=0.22, label="90% CI")
        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel("Operating Time (s)")
        ax.set_ylabel("Remaining Useful Life (s)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7.5)

    plt.tight_layout()
    plt.savefig("figures/dtc_rul_cones.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()