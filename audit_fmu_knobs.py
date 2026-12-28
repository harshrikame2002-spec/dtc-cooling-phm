"""
Differential live FMI 2.0 parameter audit for computeBlock[1].cdu[1] in lassen.fmu.
Verifies which tunable parameters affect live dynamics under setReal().
"""

from pathlib import Path
import shutil
import sys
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
    "cdu[1].pump.V_flow",
    "cdu[1].pump.W",
    "cdu[1].heatExchanger.UA",
    "cdu[1].heatExchanger.Q_flow",
    "cdu[1].heatExchanger.resistance_1[1].dp",
    "cdu[1].heatExchanger.resistance_2[1].dp",
    "cdu[1].heatExchanger.heatTransfer[1].R",
]

KNOBS = [
    ("valve.dp_nominal (x3)", "cdu[1].valve.dp_nominal", 150000.0),
    ("pump.N_nominal (1500->1850)", "cdu[1].pump.N_nominal", 1850.0),
    ("pump.nParallel (2->1.5)", "cdu[1].pump.nParallel", 1.5),
    ("pump.eta_constant (1.0->0.70)", "cdu[1].pump.efficiencyChar.eta_constant", 0.70),
    ("pump.diameter_nom (-20%)", "cdu[1].pump.diameter_nominal", 0.12192),
    ("port_a1_nom.m_flow (15->10)", "cdu[1].port_a1_nominal.m_flow", 10.0),
    ("port_a2_nom.m_flow (17->12)", "cdu[1].port_a2_nominal.m_flow", 12.0),
]


def run_case(
    md,
    unzipdir: str,
    in_vrs: list[int],
    in_vals: list[float],
    ch_vrs: list[int],
    knob_vr: int | None = None,
    knob_val: float | None = None,
    t_knob: float = 100.0,
    t_end: float = 180.0,
    dt: float = 2.0,
) -> dict[str, float]:
    fmu = FMU2Slave(
        guid=md.guid,
        unzipDirectory=unzipdir,
        modelIdentifier=md.coSimulation.modelIdentifier,
        instanceName="lassen_diff",
    )
    try:
        fmu.instantiate()
        fmu.setupExperiment(startTime=0.0)
        fmu.enterInitializationMode()
        fmu.setReal(in_vrs, in_vals)
        fmu.exitInitializationMode()

        n_steps = int(round(t_end / dt))
        for step in range(n_steps):
            t_cur = step * dt
            if knob_vr is not None and abs(t_cur - t_knob) < 1e-6:
                fmu.setReal([knob_vr], [knob_val])
            fmu.setReal(in_vrs, in_vals)
            fmu.doStep(currentCommunicationPoint=t_cur, communicationStepSize=dt)

        vals = fmu.getReal(ch_vrs)
        return dict(zip(CHANNELS, vals))
    finally:
        try:
            fmu.terminate()
        except Exception:
            pass
        try:
            fmu.freeInstance()
        except Exception:
            pass


def main():
    fmu_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("POWER9CSM/fmus/lassen.fmu")
    if not fmu_path.exists():
        matches = sorted(Path(".").rglob("lassen.fmu"))
        if not matches:
            print("Could not find lassen.fmu")
            sys.exit(1)
        fmu_path = matches[0]

    md = read_model_description(str(fmu_path))
    by_name = {v.name: v for v in md.modelVariables}

    ch_vrs = [by_name[PREFIX + c].valueReference for c in CHANNELS]
    input_vars = [
        v for v in md.modelVariables
        if getattr(v, "causality", "") == "input" and getattr(v, "type", "") == "Real"
    ]
    in_vrs = [v.valueReference for v in input_vars]
    in_vals = [
        70000.0 if v.name.endswith("_Q_flow_total") else (float(v.start) if v.start is not None else 297.2)
        for v in input_vars
    ]

    unzipdir = extract(str(fmu_path))
    try:
        print("=== 1. HEALTHY BASELINE @ 70 kW/block (t = 180 s) ===")
        base = run_case(md, unzipdir, in_vrs, in_vals, ch_vrs)
        for ch in CHANNELS:
            print(f"  {ch:<46} = {base[ch]:12.5g}")

        print("\n=== 2. LIVE MID-RUN KNOB DIFFERENTIAL AUDIT (Injected @ t=100 s, Read @ t=180 s) ===")
        hdr = (
            f"{'Knob Tested':<30} | {'dm_prim':>8} | {'dVlv_dp':>9} | {'dOpen':>7} | "
            f"{'dm_sec':>8} | {'dPmp_dp':>9} | {'dN_rpm':>8} | {'dW_pump':>9} | {'Verdict'}"
        )
        print(hdr)
        print("-" * len(hdr))

        for label, rel_param, new_val in KNOBS:
            vr = by_name[PREFIX + rel_param].valueReference
            try:
                res = run_case(md, unzipdir, in_vrs, in_vals, ch_vrs, knob_vr=vr, knob_val=new_val)
                dm_p = res["cdu[1].summary.m_flow_prim"] - base["cdu[1].summary.m_flow_prim"]
                dvdp = (res["cdu[1].valve.dp"] - base["cdu[1].valve.dp"]) / 1000.0
                dopn = res["cdu[1].controlBus.opening_valve"] - base["cdu[1].controlBus.opening_valve"]
                dm_s = res["cdu[1].summary.m_flow_sec"] - base["cdu[1].summary.m_flow_sec"]
                dpdp = (res["cdu[1].pump.dp"] - base["cdu[1].pump.dp"]) / 1000.0
                dN = res["cdu[1].pump.N"] - base["cdu[1].pump.N"]
                dW = res["cdu[1].summary.W_flow_CDUP"] - base["cdu[1].summary.W_flow_CDUP"]

                moved = any(abs(x) > 1e-3 for x in (dm_p, dvdp, dopn, dm_s, dpdp, dN, dW))
                verdict = "LIVE FAULT KNOB" if moved else "NO-OP (frozen)"
                print(
                    f"{label:<30} | {dm_p:+8.3f} | {dvdp:+7.2f}kP | {dopn:+7.4f} | "
                    f"{dm_s:+8.3f} | {dpdp:+7.2f}kP | {dN:+8.2f} | {dW:+8.1f}W | {verdict}"
                )
            except Exception as exc:
                print(f"{label:<30} | ERROR: {type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(unzipdir, ignore_errors=True)


if __name__ == "__main__":
    main()