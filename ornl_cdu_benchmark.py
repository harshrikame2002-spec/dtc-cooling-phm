"""
Cross-model fault isolation and RUL benchmark on one CDU subsystem
(computeBlock[1].cdu[1]) of ORNL's ExaDigiT/POWER9CSM lassen.fmu via FMI 2.0.
"""

from pathlib import Path
import shutil
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from fmpy import read_model_description, extract
from fmpy.fmi2 import FMU2Slave


PREFIX = "simulator[1].datacenter[1].computeBlock[1]."

CHANNELS = [
    "cdu[1].summary.m_flow_prim",
    "cdu[1].summary.m_flow_sec",
    "cdu[1].summary.W_flow_CDUP",
    "cdu[1].summary.T_prim_s_C",
    "cdu[1].summary.T_prim_r_C",
    "cdu[1].summary.T_sec_s_C",
    "cdu[1].summary.T_sec_r_C",
    "cdu[1].summary.p_prim_s",
    "cdu[1].summary.p_prim_r",
    "cdu[1].summary.p_sec_s",
    "cdu[1].summary.p_sec_r",
    "cdu[1].controlBus.opening_valve",
    "cdu[1].controlBus.Nrel_pump",
    "cdu[1].valve.dp",
    "cdu[1].pump.dp",
    "cdu[1].pump.N",
]


def lpf_batch(x: np.ndarray, tau: float, dt: float) -> np.ndarray:
    """First-order discrete low-pass filter along axis=1 for shape (B, T)."""
    if tau <= 1e-6:
        return x.copy()
    a = float(np.exp(-dt / tau))
    y = np.empty_like(x, dtype=float)
    y[:, 0] = x[:, 0]
    for i in range(1, x.shape[1]):
        y[:, i] = a * y[:, i - 1] + (1.0 - a) * x[:, i]
    return y


class LassenFMURunner:
    """Managed FMI 2.0 Co-Simulation runner for computeBlock[1] of ORNL lassen.fmu."""

    def __init__(self, fmu_path: Path):
        self.fmu_path = fmu_path
        self.md = read_model_description(str(fmu_path))
        self.by_name = {v.name: v for v in self.md.modelVariables}
        self.unzipdir = extract(str(fmu_path))

        self.ch_vrs = [self.by_name[PREFIX + c].valueReference for c in CHANNELS]
        self.input_vars = [
            v for v in self.md.modelVariables
            if getattr(v, "causality", "") == "input" and getattr(v, "type", "") == "Real"
        ]
        self.in_vrs = [v.valueReference for v in self.input_vars]
        self.q_b1_idx = next(
            i for i, v in enumerate(self.input_vars)
            if v.name == "simulator_1_datacenter_1_computeBlock_1_cabinet_1_sources_Q_flow_total"
        )
        self.q_other_idxs = [
            i for i, v in enumerate(self.input_vars)
            if v.name.endswith("_Q_flow_total") and i != self.q_b1_idx
        ]
        self.t_ext_idx = next(
            i for i, v in enumerate(self.input_vars)
            if v.name.endswith("_sources_T_ext")
        )
        self.base_in = [float(v.start) if v.start is not None else 297.2 for v in self.input_vars]

    def close(self) -> None:
        shutil.rmtree(self.unzipdir, ignore_errors=True)

    def run_scenario(
        self,
        q_block1_w: np.ndarray,
        t_ext_k: np.ndarray,
        q_others_w: float = 70000.0,
        dt: float = 2.0,
        knob_rel_name: str | None = None,
        knob_traj: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Run a single deterministic FMU trajectory and return SI/kPa/degC 1D arrays."""
        N = len(q_block1_w)
        out = {c: np.zeros(N, dtype=float) for c in CHANNELS}
        t_arr = np.arange(1, N + 1, dtype=float) * dt

        knob_vr = self.by_name[PREFIX + knob_rel_name].valueReference if knob_rel_name else None

        fmu = FMU2Slave(
            guid=self.md.guid,
            unzipDirectory=self.unzipdir,
            modelIdentifier=self.md.coSimulation.modelIdentifier,
            instanceName="lassen_a1",
        )
        try:
            in_vec = list(self.base_in)
            for idx in self.q_other_idxs:
                in_vec[idx] = q_others_w
            in_vec[self.q_b1_idx] = float(q_block1_w[0])
            in_vec[self.t_ext_idx] = float(t_ext_k[0])

            fmu.instantiate()
            fmu.setupExperiment(startTime=0.0)
            fmu.enterInitializationMode()
            fmu.setReal(self.in_vrs, in_vec)
            fmu.exitInitializationMode()

            for step in range(N):
                t_cur = step * dt
                in_vec[self.q_b1_idx] = float(q_block1_w[step])
                in_vec[self.t_ext_idx] = float(t_ext_k[step])
                fmu.setReal(self.in_vrs, in_vec)
                if knob_vr is not None and knob_traj is not None:
                    fmu.setReal([knob_vr], [float(knob_traj[step])])

                fmu.doStep(currentCommunicationPoint=t_cur, communicationStepSize=dt)
                vals = fmu.getReal(self.ch_vrs)
                for c, val in zip(CHANNELS, vals):
                    out[c][step] = val
        finally:
            try:
                fmu.terminate()
            except Exception:
                pass
            try:
                fmu.freeInstance()
            except Exception:
                pass

        return {
            "t": t_arr,
            "m_prim": out["cdu[1].summary.m_flow_prim"],
            "m_sec": out["cdu[1].summary.m_flow_sec"],
            "W_pump": out["cdu[1].summary.W_flow_CDUP"],
            "T_prim_s": out["cdu[1].summary.T_prim_s_C"],
            "T_prim_r": out["cdu[1].summary.T_prim_r_C"],
            "T_sec_s": out["cdu[1].summary.T_sec_s_C"],
            "T_sec_r": out["cdu[1].summary.T_sec_r_C"],
            "dP_prim_tot": (out["cdu[1].summary.p_prim_s"] - out["cdu[1].summary.p_prim_r"]) / 1000.0,
            "dP_vlv": out["cdu[1].valve.dp"] / 1000.0,
            "dP_pump": out["cdu[1].pump.dp"] / 1000.0,
            "open_vlv": out["cdu[1].controlBus.opening_valve"],
            "N_rpm": out["cdu[1].pump.N"],
            "Q_block1": q_block1_w.copy(),
            "T_ext_C": t_ext_k - 273.15,
        }


def add_industrial_sensor_layer(
    clean: dict[str, np.ndarray], n_mc: int, dt: float = 2.0, seed: int = 0
) -> dict[str, np.ndarray]:
    """
    Overlay realistic industrial CDU sensor lags & measurement noise onto noiseless FMU streams.
    Returns shape (n_mc, T) arrays so detector & RUL are audited under realistic instrumentation.
    """
    rng = np.random.default_rng(seed)
    T = len(clean["t"])

    def tile(key: str) -> np.ndarray:
        return np.repeat(clean[key][None, :], n_mc, axis=0)

    # Realistic 1st-order industrial transducer lags + white noise
    m_prim = np.maximum(lpf_batch(tile("m_prim"), 1.0, dt) + rng.normal(0.0, 0.030, (n_mc, T)), 0.10)
    m_sec = np.maximum(lpf_batch(tile("m_sec"), 1.0, dt) + rng.normal(0.0, 0.080, (n_mc, T)), 0.50)
    dP_prim_tot = lpf_batch(tile("dP_prim_tot"), 0.5, dt) + rng.normal(0.0, 0.45, (n_mc, T))
    dP_vlv = lpf_batch(tile("dP_vlv"), 0.5, dt) + rng.normal(0.0, 0.35, (n_mc, T))
    dP_pump = lpf_batch(tile("dP_pump"), 0.5, dt) + rng.normal(0.0, 0.40, (n_mc, T))
    open_vlv = np.clip(lpf_batch(tile("open_vlv"), 0.5, dt) + rng.normal(0.0, 0.0020, (n_mc, T)), 0.05, 1.0)
    N_rpm = np.maximum(lpf_batch(tile("N_rpm"), 0.5, dt) + rng.normal(0.0, 3.0, (n_mc, T)), 100.0)
    W_pump = np.maximum(lpf_batch(tile("W_pump"), 0.5, dt) + rng.normal(0.0, 15.0, (n_mc, T)), 50.0)
    T_sec_s = lpf_batch(tile("T_sec_s"), 4.0, dt) + rng.normal(0.0, 0.05, (n_mc, T))
    T_sec_r = lpf_batch(tile("T_sec_r"), 4.0, dt) + rng.normal(0.0, 0.05, (n_mc, T))

    return {
        "m_prim": m_prim,
        "m_sec": m_sec,
        "dP_prim_tot": dP_prim_tot,
        "dP_vlv": dP_vlv,
        "dP_pump": dP_pump,
        "open_vlv": open_vlv,
        "N_rpm": N_rpm,
        "W_pump": W_pump,
        "T_sec_s": T_sec_s,
        "T_sec_r": T_sec_r,
    }


def make_workload_profile(T_s: int, dt: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate bursty non-saturated single-block HPC workload (42-115 kW) + outdoor T_ext drift."""
    rng = np.random.default_rng(seed)
    N = int(round(T_s / dt))
    t = np.arange(N, dtype=float) * dt

    base_q = float(rng.uniform(52000.0, 68000.0))
    q = np.full(N, base_q, dtype=float)
    # Schedule 2-4 realistic GPU job bursts after the 140 s settle period
    t_cursor = int(rng.integers(170, 230))
    while t_cursor < T_s - 90:
        dur = int(rng.integers(70, 130))
        amp = float(rng.uniform(88000.0, 114000.0))
        q[(t >= t_cursor) & (t < t_cursor + dur)] = amp
        t_cursor += dur + int(rng.integers(90, 160))

    per1 = float(rng.uniform(240.0, 380.0))
    per2 = float(rng.uniform(90.0, 150.0))
    ph1 = float(rng.uniform(0.0, 2.0 * np.pi))
    ph2 = float(rng.uniform(0.0, 2.0 * np.pi))
    t_ext = 293.15 + 3.0 * np.sin(2.0 * np.pi * t / per1 + ph1) + 1.2 * np.sin(2.0 * np.pi * t / per2 + ph2)
    return q, t_ext


class LassenCDUDetector:
    """
    Zero-shared-constant physics-residual detector & CV-KF RUL engine for ORNL lassen.fmu CDU.
    Channels:
      - r_vlv  (+): Primary control valve hydraulic impedance residual (kPa)
      - r_prim (+): Non-valve primary CDU/HX hydraulic impedance residual (kPa)
      - r_P    (-): Secondary centrifugal pump affinity head residual (kPa)
      - r_eta  (+): Temperature-compensated pump electrical efficiency residual (W)
    """

    def __init__(self, dt: float = 2.0, warmup_s: int = 160):
        self.dt = dt
        self.warmup_idx = int(round(warmup_s / dt))

        # Commissioned model parameters
        self.b_vlv = None        # [b1, b2] for dP_vlv = b1*x + b2*x^2, x = m_prim / open_vlv
        self.c_prim = None       # [c1, c2] for dP_prim_cdu = c1*m + c2*m^2
        self.a_pump = None       # [a0, a1, a2] for dP_pump = n^2*(a0 + a1*phi + a2*phi^2)
        self.phi_mean = 15.0
        self.phi_std = 2.0
        self.alpha_eta = None    # [alpha0, alpha1] for W_pump = m_sec*dP*(alpha0 + alpha1*(T_sec - T_ref))
        self.T_sec_ref = 40.0
        self.comm_rmse = {}

        # Out-of-sample CUSUM & Bartlett KF stats
        self.stats = {}
        self.thresholds = {}
        self.r_eff = {}
        self.rho1_cal = {}

    def fit_commissioning(self, comm_noisy: dict[str, np.ndarray]) -> None:
        """Fit all 4 physical curves strictly from one noisy healthy FMU sweep (idx 0)."""
        sl = slice(self.warmup_idx, None)
        m_p = comm_noisy["m_prim"][0, sl]
        m_s = comm_noisy["m_sec"][0, sl]
        dp_ptot = comm_noisy["dP_prim_tot"][0, sl]
        dp_v = comm_noisy["dP_vlv"][0, sl]
        dp_p = comm_noisy["dP_pump"][0, sl]
        op = comm_noisy["open_vlv"][0, sl]
        n_krpm = comm_noisy["N_rpm"][0, sl] / 1000.0
        w_p = comm_noisy["W_pump"][0, sl]
        t_s = 0.5 * (comm_noisy["T_sec_s"][0, sl] + comm_noisy["T_sec_r"][0, sl])

        # 1. Primary valve mixed linear + quadratic law in x = m_prim / open_vlv
        x_v = m_p / op
        X_v = np.column_stack([x_v, x_v**2])
        self.b_vlv, *_ = np.linalg.lstsq(X_v, dp_v, rcond=None)
        self.comm_rmse["r_vlv"] = float(np.sqrt(np.mean((dp_v - X_v @ self.b_vlv) ** 2)))

        # 2. Non-valve primary CDU/HX mixed linear + quadratic law in m_prim
        dp_pcdu = dp_ptot - dp_v
        X_pr = np.column_stack([m_p, m_p**2])
        self.c_prim, *_ = np.linalg.lstsq(X_pr, dp_pcdu, rcond=None)
        self.comm_rmse["r_prim"] = float(np.sqrt(np.mean((dp_pcdu - X_pr @ self.c_prim) ** 2)))

        # 3. Secondary centrifugal pump affinity law in standardized phi = m_sec / n_krpm
        phi = m_s / n_krpm
        psi = dp_p / (n_krpm**2)
        self.phi_mean = float(np.mean(phi))
        self.phi_std = max(float(np.std(phi)), 0.5)
        phi_z = (phi - self.phi_mean) / self.phi_std
        X_pmp = np.column_stack([np.ones_like(phi_z), phi_z, phi_z**2])
        # Mild Ridge regularization on curvature prevents extrapolation blow-up
        reg = np.diag([0.0, 1e-4, 1e-2])
        self.a_pump = np.linalg.solve(X_pmp.T @ X_pmp + reg, X_pmp.T @ psi)
        dp_p_hat = (n_krpm**2) * (X_pmp @ self.a_pump)
        self.comm_rmse["r_P"] = float(np.sqrt(np.mean((dp_p - dp_p_hat) ** 2)))

        # 4. Temperature-compensated pump electrical efficiency curve
        self.T_sec_ref = float(np.mean(t_s))
        hyd_proxy = m_s * dp_p
        X_eta = np.column_stack([hyd_proxy, hyd_proxy * (t_s - self.T_sec_ref)])
        self.alpha_eta, *_ = np.linalg.lstsq(X_eta, w_p, rcond=None)
        self.comm_rmse["r_eta"] = float(np.sqrt(np.mean((w_p - X_eta @ self.alpha_eta) ** 2)))

    def compute_residuals(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        m_p = data["m_prim"]
        m_s = data["m_sec"]
        dp_v = data["dP_vlv"]
        dp_pcdu = data["dP_prim_tot"] - dp_v
        dp_p = data["dP_pump"]
        op = data["open_vlv"]
        n_krpm = data["N_rpm"] / 1000.0
        w_p = data["W_pump"]
        t_s = 0.5 * (data["T_sec_s"] + data["T_sec_r"])

        x_v = m_p / op
        dp_v_hat = self.b_vlv[0] * x_v + self.b_vlv[1] * (x_v**2)
        r_vlv = dp_v - dp_v_hat

        dp_pcdu_hat = self.c_prim[0] * m_p + self.c_prim[1] * (m_p**2)
        r_prim = dp_pcdu - dp_pcdu_hat

        phi_z = ((m_s / n_krpm) - self.phi_mean) / self.phi_std
        psi_hat = self.a_pump[0] + self.a_pump[1] * phi_z + self.a_pump[2] * (phi_z**2)
        dp_p_hat = (n_krpm**2) * psi_hat
        r_P = dp_p - dp_p_hat

        hyd_proxy = m_s * dp_p
        w_hat = hyd_proxy * (self.alpha_eta[0] + self.alpha_eta[1] * (t_s - self.T_sec_ref))
        r_eta = w_p - w_hat

        return {
            "r_vlv": r_vlv,
            "r_prim": r_prim,
            "r_P": r_P,
            "r_eta": r_eta,
            "dP_vlv_hat": np.maximum(dp_v_hat, 1.0),
            "W_hat": np.maximum(w_hat, 100.0),
        }

    @staticmethod
    def _cusum_batch(z: np.ndarray, k_sigma: float) -> np.ndarray:
        S = np.zeros_like(z)
        for i in range(1, z.shape[1]):
            S[:, i] = np.maximum(0.0, S[:, i - 1] + z[:, i] - k_sigma)
        return S

    def calibrate_thresholds(
        self, cal_batches: list[dict[str, np.ndarray]], target_quantile: float = 0.996, margin: float = 1.25
    ) -> None:
        """Calibrate residual moments, CUSUM thresholds & Bartlett variances across healthy calibration scenarios."""
        merged = {k: np.vstack([b[k] for b in cal_batches]) for k in cal_batches[0]}
        res = self.compute_residuals(merged)
        wi = self.warmup_idx

        configs = [
            ("r_vlv", res["r_vlv"][:, wi:], +1.0, 1.0),
            ("r_prim", res["r_prim"][:, wi:], +1.0, 1.0),
            ("r_P", res["r_P"][:, wi:], -1.0, 1.0),
            ("r_eta", res["r_eta"][:, wi:], +1.0, 1.0),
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
            self.thresholds[name] = max(float(np.quantile(max_S, target_quantile) * margin), 6.5)

    def evaluate_batch(self, data: dict[str, np.ndarray]) -> dict[str, object]:
        """Run all 4 CUSUM detectors and isolate into 4 physical ORNL fault classes + healthy."""
        res = self.compute_residuals(data)
        B = data["m_prim"].shape[0]
        wi = self.warmup_idx

        alarms, t_detect = {}, {}
        for name in ("r_vlv", "r_prim", "r_P", "r_eta"):
            mu, sig, direction, k_sig = self.stats[name]
            arr = res[name][:, wi:]
            z = direction * (arr - mu) / sig
            S = self._cusum_batch(z, k_sig)
            hit = S > self.thresholds[name]
            tripped = np.any(hit, axis=1)
            first_idx = np.argmax(hit, axis=1)
            times = np.where(tripped, (first_idx + wi + 1) * self.dt, -1.0)
            alarms[name] = tripped
            t_detect[name] = times

        aV, aPr, aP, aE = alarms["r_vlv"], alarms["r_prim"], alarms["r_P"], alarms["r_eta"]
        pred = np.full(B, "ambiguous", dtype=object)
        pred[(~aV) & (~aPr) & (~aP) & (~aE)] = "healthy"
        pred[aV & (~aPr) & (~aP) & (~aE)] = "valve_fouling"
        pred[aV & aPr & (~aP) & (~aE)] = "primary_cdu_fouling"
        pred[(~aV) & (~aPr) & aP & (~aE)] = "pump_head_wear"
        pred[(~aV) & (~aPr) & (~aP) & aE] = "pump_mech_wear"

        return {"alarms": alarms, "t_detect": t_detect, "pred": pred, "residuals": res}

    @staticmethod
    def _run_cv_kf(
        y: np.ndarray, h: np.ndarray, dt: float, r_var: float, q_a: float, p0_diag: tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """2-state Constant-Velocity Joseph-form Kalman Filter on y[k] = h[k]*theta[k] + v[k]."""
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

    def track_linear_state_rul(
        self,
        res: dict[str, np.ndarray],
        channel: str,
        regressor_key: str,
        run_idx: int,
        start_idx: int,
        eval_idxs: list[int],
        theta_crit: float,
        q_a: float,
        n_mc: int = 400,
        horizon_max: float = 3000.0,
        seed: int = 0,
    ) -> dict[int, dict[str, float]]:
        """Track operating-point-invariant wear state theta via CV-KF and project RUL to theta_crit."""
        rng = np.random.default_rng(seed)
        mu = self.stats[channel][0]
        y = res[channel][run_idx, start_idx:] - mu
        h = res[regressor_key][run_idx, start_idx:]
        x_h, P_h = self._run_cv_kf(y, h, self.dt, self.r_eff[channel], q_a, (0.5, 1e-4))

        preds = {}
        for ev_i in eval_idxs:
            k = max(0, min(ev_i - start_idx, len(x_h) - 1))
            Pk = P_h[k] + np.diag([1e-12, 1e-18])
            draws = rng.multivariate_normal(x_h[k], Pk, size=n_mc)

            tau_est = np.clip((theta_crit - x_h[k, 0]) / max(x_h[k, 1], 1e-7), 40.0, horizon_max)
            th0 = np.maximum(draws[:, 0], 0.0)
            rate = np.maximum(draws[:, 1] + rng.normal(0.0, np.sqrt(q_a * tau_est / 3.0), n_mc), 1e-8)
            rul_s = np.clip((theta_crit - th0) / rate, 0.0, horizon_max)
            preds[ev_i] = {
                "p05": float(np.percentile(rul_s, 5)),
                "p50": float(np.percentile(rul_s, 50)),
                "p95": float(np.percentile(rul_s, 95)),
            }
        return preds


def main():
    t0_wall = time.perf_counter()
    fmu_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("POWER9CSM/fmus/lassen.fmu")
    if not fmu_path.exists():
        matches = sorted(Path(".").rglob("lassen.fmu"))
        if not matches:
            print("Could not find lassen.fmu")
            sys.exit(1)
        fmu_path = matches[0]

    dt = 2.0
    T_iso = 740      # 160 s warmup + 580 s active window
    N_iso = int(round(T_iso / dt))
    t_iso = np.arange(1, N_iso + 1, dtype=float) * dt
    t_fault = 320.0

    runner = LassenFMURunner(fmu_path)
    det = LassenCDUDetector(dt=dt, warmup_s=160)

    try:
        # 
        # 1. HEALTHY COMMISSIONING SWEEP ON ORNL LASSEN FMU
        # 
        print(f"Running ORNL lassen.fmu  benchmark ({fmu_path})...")
        q_comm = np.full(N_iso, 65000.0)
        q_comm[(t_iso >= 160) & (t_iso < 260)] = 35000.0
        q_comm[(t_iso >= 260) & (t_iso < 360)] = 70000.0
        q_comm[(t_iso >= 360) & (t_iso < 480)] = 125000.0
        q_comm[(t_iso >= 480) & (t_iso < 600)] = 50000.0
        q_comm[t_iso >= 600] = 105000.0
        text_comm = 293.15 + 4.5 * np.sin(2.0 * np.pi * t_iso / 360.0)

        clean_comm = runner.run_scenario(q_comm, text_comm, dt=dt)
        noisy_comm = add_industrial_sensor_layer(clean_comm, n_mc=1, dt=dt, seed=101)
        det.fit_commissioning(noisy_comm)

        print("\n=== 1. Data-Driven Commissioning on ORNL lassen.fmu (No Copied Plant Constants) ===")
        print(f"Valve curve [b1, b2]:     {np.round(det.b_vlv, 4)}  | Fit RMSE = {det.comm_rmse['r_vlv']:.3f} kPa")
        print(f"Prim CDU curve [c1, c2]:  {np.round(det.c_prim, 4)}  | Fit RMSE = {det.comm_rmse['r_prim']:.3f} kPa")
        print(f"Pump affinity [a0,a1,a2]: {np.round(det.a_pump, 3)}  | Fit RMSE = {det.comm_rmse['r_P']:.3f} kPa")
        print(f"Pump eff [a0, a1_T]:      {np.round(det.alpha_eta, 5)}  | Fit RMSE = {det.comm_rmse['r_eta']:.2f} W")

        assert det.comm_rmse["r_vlv"] < 1.5, f"Valve commissioning RMSE too high: {det.comm_rmse['r_vlv']}"
        assert det.comm_rmse["r_prim"] < 1.5, f"Prim CDU commissioning RMSE too high: {det.comm_rmse['r_prim']}"
        assert det.comm_rmse["r_P"] < 2.0, f"Pump affinity commissioning RMSE too high: {det.comm_rmse['r_P']}"
        assert det.comm_rmse["r_eta"] < 40.0, f"Pump eff commissioning RMSE too high: {det.comm_rmse['r_eta']}"

        # 
        # 2. CALIBRATION (3 HEALTHY SCENARIOS x 50 NOISE = 150 RUNS)
        # 
        cal_batches = []
        for s_idx in range(3):
            q_c, te_c = make_workload_profile(T_iso, dt, seed=200 + s_idx)
            clean_c = runner.run_scenario(q_c, te_c, dt=dt)
            cal_batches.append(add_industrial_sensor_layer(clean_c, n_mc=50, dt=dt, seed=250 + s_idx))
        det.calibrate_thresholds(cal_batches, target_quantile=0.996, margin=1.25)
        print("\nCalibrated CUSUM thresholds:", {k: round(v, 2) for k, v in det.thresholds.items()})
        print("Empirical lag-1 autocorr:   ", {k: round(v, 3) for k, v in det.rho1_cal.items()})

        # 
        # 3. HELD-OUT HEALTHY FAR AUDIT (3 NEW SCENARIOS x 100 NOISE = 300 RUNS)
        # 
        h_batches = []
        clean_h_ref = None
        for s_idx in range(3):
            q_h, te_h = make_workload_profile(T_iso, dt, seed=300 + s_idx)
            clean_h = runner.run_scenario(q_h, te_h, dt=dt)
            if s_idx == 0:
                clean_h_ref = (q_h, te_h, clean_h)
            h_batches.append(add_industrial_sensor_layer(clean_h, n_mc=100, dt=dt, seed=350 + s_idx))

        h_merged = {k: np.vstack([b[k] for b in h_batches]) for k in h_batches[0]}
        h_eval = det.evaluate_batch(h_merged)
        n_fa = int(np.sum(h_eval["pred"] != "healthy"))
        far_pct = 100.0 * n_fa / len(h_eval["pred"])

        print("\n=== 2. Held-Out Healthy Audit on ORNL lassen.fmu (300 Independent Runs) ===")
        print(
            f"Combined FAR: {n_fa} / 300 ({far_pct:.2f}%) | "
            f"r_vlv={int(h_eval['alarms']['r_vlv'].sum())}, r_prim={int(h_eval['alarms']['r_prim'].sum())}, "
            f"r_P={int(h_eval['alarms']['r_P'].sum())}, r_eta={int(h_eval['alarms']['r_eta'].sum())}"
        )
        assert far_pct <= 2.0, f"Held-out FMU FAR {far_pct:.2f}% exceeded 2.0% gate!"

        # 
        # 4. LIVE 4-FAULT ISOLATION & PID MASKING BENCHMARK (50 MC RUNS / FAULT)
        # 
        q_ref, te_ref, clean_healthy_base = clean_h_ref
        ramp = np.clip((t_iso - t_fault) / 180.0, 0.0, 1.0)
        fault_specs = [
            ("valve_fouling", "cdu[1].valve.dp_nominal", 50000.0 * (1.0 + 2.0 * ramp), ["r_vlv"]),
            ("primary_cdu_fouling", "cdu[1].port_a1_nominal.m_flow", 15.0 - 4.5 * ramp, ["r_vlv", "r_prim"]),
            ("pump_head_wear", "cdu[1].pump.N_nominal", 1500.0 + 225.0 * ramp, ["r_P"]),
            ("pump_mech_wear", "cdu[1].pump.efficiencyChar.eta_constant", 1.0 - 0.25 * ramp, ["r_eta"]),
        ]

        classes = ["healthy", "valve_fouling", "primary_cdu_fouling", "pump_head_wear", "pump_mech_wear", "ambiguous"]
        print("\n=== 3. Live Mid-Run 4-Fault Isolation on ORNL lassen.fmu (Onset t=320 s, 50 Runs/Fault) ===")
        hdr = f"{'True FMU Fault':<21}" + "".join(f"{c[:10]:>11}" for c in classes) + " | Med Iso Lat"
        print(hdr)
        print("-" * len(hdr))

        fault_clean_map = {}
        fault_res_map = {}
        for f_idx, (mode, knob, traj, req_ch) in enumerate(fault_specs):
            clean_f = runner.run_scenario(q_ref, te_ref, dt=dt, knob_rel_name=knob, knob_traj=traj)
            noisy_f = add_industrial_sensor_layer(clean_f, n_mc=50, dt=dt, seed=450 + f_idx)
            ev_f = det.evaluate_batch(noisy_f)
            fault_clean_map[mode] = clean_f
            fault_res_map[mode] = ev_f["residuals"]

            counts = [int(np.sum(ev_f["pred"] == c)) for c in classes]
            td_mat = np.vstack([ev_f["t_detect"][ch] for ch in req_ch])
            valid = np.all(td_mat >= t_fault, axis=0)
            iso_lat = np.max(td_mat[:, valid], axis=0) - t_fault
            lat_s = f"{np.median(iso_lat):5.1f} s" if np.any(valid) else "N/A"
            print(f"{mode:<21}" + "".join(f"{n:>11d}" for n in counts) + f" | {lat_s}")

            acc = float(np.mean(ev_f["pred"] == mode))
            assert acc >= 0.94, f"ORNL FMU {mode} isolation accuracy below 94%: {acc*100:.1f}%"

        # Verify closed-loop PID feedback masking on pump_head_wear
        pw_c = fault_clean_map["pump_head_wear"]
        post_sl = slice(int(500 / dt), None)
        max_dm_sec = float(np.max(np.abs(pw_c["m_sec"][post_sl] - clean_healthy_base["m_sec"][post_sl])))
        max_dp_pmp = float(np.max(np.abs(pw_c["dP_pump"][post_sl] - clean_healthy_base["dP_pump"][post_sl])))
        mean_dN = float(np.mean(pw_c["N_rpm"][post_sl] - clean_healthy_base["N_rpm"][post_sl]))
        print(
            f"\nPID Feedback-Masking Audit (pump_head_wear post-500 s): "
            f"max|dm_sec|={max_dm_sec:.4f} kg/s, max|dP_pump|={max_dp_pmp:.4f} kPa, mean dN={mean_dN:+.1f} RPM"
        )
        assert max_dm_sec < 0.05 and max_dp_pmp < 0.5 and mean_dN > 150.0, "PID feedback masking check failed!"

        # 
        # 5. Cross-Model RUL VALIDATION ON ORNL LASSEN FMU (25 MC RUNS / MODE)
        # 
        T_rul = 1200
        N_rul = int(round(T_rul / dt))
        t_rul = np.arange(1, N_rul + 1, dtype=float) * dt
        t_on_rul = 240.0
        q_rul, te_rul = make_workload_profile(T_rul, dt, seed=601)
        ramp_rul = np.clip((t_rul - t_on_rul) / 900.0, 0.0, 1.0)

        # Mode A: Progressive valve fouling (delta_vlv: 0 -> 3.4; EoL at delta_vlv = 2.50 -> t_eol = 902 s)
        vlv_traj = 50000.0 * (1.0 + 3.4 * ramp_rul)
        t_eol_vlv = t_on_rul + (2.50 / 3.4) * 900.0
        clean_rul_vlv = runner.run_scenario(
            q_rul, te_rul, dt=dt, knob_rel_name="cdu[1].valve.dp_nominal", knob_traj=vlv_traj
        )
        noisy_rul_vlv = add_industrial_sensor_layer(clean_rul_vlv, n_mc=25, dt=dt, seed=701)
        ev_rul_vlv = det.evaluate_batch(noisy_rul_vlv)

        # Mode B: Progressive pump efficiency wear (d_eta = 1/eta - 1: 0 -> 0.60; EoL at d_eta = 0.4286 -> eta=0.70)
        d_eta_traj = 0.60 * ramp_rul
        eta_traj = 1.0 / (1.0 + d_eta_traj)
        theta_crit_eta = (1.0 / 0.70) - 1.0
        t_eol_eta = t_on_rul + (theta_crit_eta / 0.60) * 900.0
        clean_rul_eta = runner.run_scenario(
            q_rul, te_rul, dt=dt, knob_rel_name="cdu[1].pump.efficiencyChar.eta_constant", knob_traj=eta_traj
        )
        noisy_rul_eta = add_industrial_sensor_layer(clean_rul_eta, n_mc=25, dt=dt, seed=702)
        ev_rul_eta = det.evaluate_batch(noisy_rul_eta)

        print("\n=== 4. Cross-Model CV-KF RUL Validation on ORNL lassen.fmu (25 MC Runs / Mode) ===")
        lambdas = [0.50, 0.75]
        rul_demos = {}

        for label, ev_r, ch, reg_k, th_crit, t_eol, q_a in [
            ("Valve Fouling (EoL: 3.5x nom dp)", ev_rul_vlv, "r_vlv", "dP_vlv_hat", 2.50, t_eol_vlv, (3.5e-6) ** 2),
            ("Pump Mech Wear (EoL: eta<=0.70)", ev_rul_eta, "r_eta", "W_hat", theta_crit_eta, t_eol_eta, (8.0e-7) ** 2),
        ]:
            print(f"\n{label}  (True EoL = {t_eol:.1f} s):")
            eval_idxs = [int(round((t_on_rul + lam * (t_eol - t_on_rul)) / dt)) - 1 for lam in lambdas]
            metrics = {lam: {"ra": [], "alpha": [], "cov": [], "err": []} for lam in lambdas}

            for b in range(25):
                t_det = float(ev_r["t_detect"][ch][b])
                assert t_det >= t_on_rul, f"{label} run {b} failed detection"
                start_i = max(det.warmup_idx, int(round(t_det / dt)) - 1)
                preds = det.track_linear_state_rul(
                    ev_r["residuals"], ch, reg_k, b, start_i, eval_idxs, th_crit, q_a, n_mc=400, seed=800 + b
                )
                for lam, ev_i in zip(lambdas, eval_idxs):
                    true_rul = t_eol - (ev_i + 1) * dt
                    p = preds[ev_i]
                    metrics[lam]["ra"].append(1.0 - abs(p["p50"] - true_rul) / max(true_rul, 1.0))
                    metrics[lam]["alpha"].append(abs(p["p50"] - true_rul) <= 0.20 * true_rul)
                    metrics[lam]["cov"].append(p["p05"] <= true_rul <= p["p95"])
                    metrics[lam]["err"].append(abs(p["p50"] - true_rul))

                if b == 0:
                    dense_idxs = list(range(start_i + 30, int(round((t_eol - 20.0) / dt)), 20))
                    dense_p = det.track_linear_state_rul(
                        ev_r["residuals"], ch, reg_k, 0, start_i, dense_idxs, th_crit, q_a, n_mc=400, seed=999
                    )
                    rul_demos[label] = (t_eol, [(i + 1) * dt for i in dense_idxs], [dense_p[i] for i in dense_idxs])

            for lam in lambdas:
                med_ra = float(np.median(metrics[lam]["ra"]))
                a_acc = float(np.mean(metrics[lam]["alpha"]))
                cov = float(np.mean(metrics[lam]["cov"]))
                mae = float(np.median(metrics[lam]["err"]))
                print(
                    f"  lambda={lam:.2f} | Med RA={med_ra:.3f} | alpha-lambda(+-20%)={a_acc*100:5.1f}% "
                    f"| 90% CI Cov={cov*100:5.1f}% | Med |Err|={mae:5.1f} s"
                )
                assert med_ra >= 0.85, f"{label} Med RA < 0.85 at lambda={lam}"
                assert a_acc >= 0.80, f"{label} alpha-lambda < 80% at lambda={lam}"
                assert cov >= 0.70, f"{label} 90% CI Cov < 70% at lambda={lam}"

        print(f"\nALL 7 ORNL LASSEN FMU Cross-Model GATES PASSED in {time.perf_counter() - t0_wall:.1f} s.")

        # 
        # FIGURE 1: ORNL LASSEN 4-FAULT ISOLATION & PID MASKING
        # 
        wi = det.warmup_idx
        tp = t_iso[wi:]
        fig1, axes = plt.subplots(4, 1, figsize=(10.5, 10.5), sharex=True)

        axes[0].plot(tp, fault_res_map["valve_fouling"]["r_vlv"][0, wi:], color="tab:orange", label="r_vlv (Valve Fouling)")
        axes[0].plot(tp, fault_res_map["valve_fouling"]["r_prim"][0, wi:], color="tab:blue", alpha=0.8, label="r_prim (0 cross-talk)")
        axes[0].axvline(t_fault, color="k", ls=":", alpha=0.6)
        axes[0].set_ylabel("Primary Res. (kPa)")
        axes[0].set_title("ORNL ExaDigiT lassen.fmu: Cross-Model Fault Isolation & PID Feedback Masking")
        axes[0].legend(loc="upper left", ncol=2, fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(tp, fault_res_map["primary_cdu_fouling"]["r_vlv"][0, wi:], color="tab:orange", label="r_vlv (Primary CDU Fouling)")
        axes[1].plot(tp, fault_res_map["primary_cdu_fouling"]["r_prim"][0, wi:], color="tab:blue", label="r_prim (Primary CDU Fouling)")
        axes[1].axvline(t_fault, color="k", ls=":", alpha=0.6)
        axes[1].set_ylabel("Primary Res. (kPa)")
        axes[1].legend(loc="upper left", ncol=2, fontsize=8)
        axes[1].grid(True, alpha=0.3)

        l1, = axes[2].plot(tp, clean_healthy_base["N_rpm"][wi:], color="gray", ls="--", label="Healthy PID RPM")
        l2, = axes[2].plot(tp, pw_c["N_rpm"][wi:], color="tab:blue", label="Pump-Wear PID RPM (masks flow/dP)")
        axes[2].axvline(t_fault, color="k", ls=":", alpha=0.6)
        axes[2].set_ylabel("Pump RPM")
        ax2r = axes[2].twinx()
        l3, = ax2r.plot(tp, fault_res_map["pump_head_wear"]["r_P"][0, wi:], color="tab:purple", label="r_P (kPa)")
        ax2r.set_ylabel("r_P (kPa)")
        axes[2].legend(handles=[l1, l2, l3], loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, fontsize=8)
        axes[2].grid(True, alpha=0.3)

        axes[3].plot(tp, fault_res_map["pump_mech_wear"]["r_eta"][0, wi:], color="tab:red", label="r_eta (Pump Mech Wear, W)")
        axes[3].plot(tp, fault_res_map["pump_head_wear"]["r_eta"][0, wi:], color="tab:green", alpha=0.7, label="r_eta under Head Wear (0 xtalk)")
        axes[3].axvline(t_fault, color="k", ls=":", alpha=0.6)
        axes[3].set_ylabel("Power Res. (W)")
        axes[3].set_xlabel("Time (s)")
        axes[3].legend(loc="upper left", ncol=2, fontsize=8)
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("figures/ornl_isolation.png", dpi=150)

        # 
        # FIGURE 2: ORNL LASSEN ALPHA-LAMBDA RUL CONES
        # 
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
        for ax, (title, (t_eol, ts_list, p_list)) in zip((ax1, ax2), rul_demos.items()):
            ts_np = np.array(ts_list, dtype=float)
            true_r = t_eol - ts_np
            p05 = np.array([p["p05"] for p in p_list])
            p50 = np.array([p["p50"] for p in p_list])
            p95 = np.array([p["p95"] for p in p_list])

            ax.plot(ts_np, true_r, "k-", lw=2.0, label="True FMU RUL")
            ax.fill_between(ts_np, 0.80 * true_r, 1.20 * true_r, color="gray", alpha=0.22, label="+-20% alpha-lambda Cone")
            ax.plot(ts_np, p50, "o-", color="tab:blue", ms=4, label="CV-KF Median RUL")
            ax.fill_between(ts_np, p05, p95, color="tab:blue", alpha=0.22, label="90% Prediction Interval")
            ax.set_title(f"ORNL lassen.fmu: {title}", fontsize=9.5)
            ax.set_xlabel("Operating Time (s)")
            ax.set_ylabel("Remaining Useful Life (s)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        plt.savefig("figures/ornl_rul.png", dpi=150)
        plt.show()
    finally:
        runner.close()


if __name__ == "__main__":
    main()