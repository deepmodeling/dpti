"""Nonequilibrium Hamiltonian thermodynamic integration for atomic liquids.

The thermodynamic path and the reference state are those of :mod:`dpti.hti_liq`:
ideal gas -> soft-core LJ (``soft_on``) -> soft-core LJ + target potential
(``deep_on``) -> target potential (``soft_off``). Instead of equilibrium averages
on a lambda grid, each step is traversed by forward (lambda 0 -> 1) and backward
(lambda 1 -> 0) switching trajectories in which lambda changes linearly in time
(adiabatic switching). Each task is one independent cycle of one step: an
equilibration at the start end point, a switch to the other end point, an
equilibration there, and the switch back. The free-energy change of a step is
estimated with the linear-response estimator

    dA = (W_f - W_b) / 2,    Q = (W_f + W_b) / 2,

where W_f and W_b are the works of the forward and backward switches and Q is
the dissipated energy, averaged over independent cycles.
"""

import glob
import json
import os
import shutil

import numpy as np
import scipy.constants as pc

import dpti.lib.lmp as lmp
from dpti import einstein, hti, hti_liq
from dpti.lib.output import tee_stdout
from dpti.lib.utils import (
    create_path,
    get_first_matched_key_from_dict,
    relative_link_file,
)

STEPS = ("soft_on", "deep_on", "soft_off")
STEP_DIRS = {
    "soft_on": "00.soft_on",
    "deep_on": "01.deep_on",
    "soft_off": "02.soft_off",
}
FORWARD_FILE = "switch.forward.out"  # lambda 0 -> 1
BACKWARD_FILE = "switch.backward.out"  # lambda 1 -> 0


def _per_step(value, step, name):
    """Return a per-step setting given either a scalar/list or a dict keyed by step."""
    if isinstance(value, dict):
        if step not in value:
            raise RuntimeError(f"noneq.{name} has no entry for step {step}")
        return value[step]
    return value


def _switching_ff(step, soft_param, model, if_meam=False, meam_model=None):
    """Force field of a dpti liquid HTI step with lambda updated on every MD step."""
    if step == "soft_on":
        ret = hti_liq._ff_soft_on(None, soft_param)
    elif step == "deep_on":
        ret = hti_liq._ff_deep_on(
            None, soft_param, model, if_meam=if_meam, meam_model=meam_model
        )
    elif step == "soft_off":
        ret = hti_liq._ff_soft_off(
            None, soft_param, model, if_meam=if_meam, meam_model=meam_model
        )
    else:
        raise RuntimeError(f"unknown step {step}")
    # The equilibrium input sets lambda once (N = 0) and substitutes it immediately.
    # Switching updates the parameters on every step from the current lambda, and
    # "reset yes" restores the original parameters after each run, so that "scale yes"
    # does not compound across the equilibration and switching runs of one input.
    lines = ret.splitlines(keepends=True)
    adapt = [ii for ii, line in enumerate(lines) if "adapt/fep 0 " in line]
    if len(adapt) != 1:
        raise RuntimeError("expected exactly one fix adapt/fep in the force field")
    ii = adapt[0]
    lines[ii] = (
        lines[ii].replace("adapt/fep 0 ", "adapt/fep 1 ").rstrip("\n") + " reset yes\n"
    )
    ret = "".join(lines)
    return ret.replace("equal 1-${LAMBDA}", "equal 1-v_LAMBDA")


def _gen_lammps_input(
    step,
    conf_file,
    mass_map,
    soft_param,
    model,
    lambda_start,
    equi_steps_start,
    switch_steps,
    equi_steps_end,
    timestep,
    temp,
    tau_t=0.1,
    langevin=True,
    thermo_freq=10,
    seed=1,
    copies=None,
    if_meam=False,
    meam_model=None,
):
    """LAMMPS input for one switching cycle of a liquid HTI step.

    The cycle starts at ``lambda_start`` (0 or 1), equilibrates for
    ``equi_steps_start`` steps, switches linearly to the other end point in
    ``switch_steps`` steps, equilibrates for ``equi_steps_end`` steps, and switches
    back. dU/dlambda is written every ``thermo_freq`` steps of each switch to
    ``switch.forward.out`` (lambda 0 -> 1) and ``switch.backward.out`` (1 -> 0).
    """
    if lambda_start not in (0, 1):
        raise RuntimeError("lambda_start must be 0 or 1")
    for nn in (equi_steps_start, switch_steps, equi_steps_end):
        if nn % thermo_freq != 0:
            raise RuntimeError("step counts must be multiples of thermo_freq")
    lambda_end = 1 - lambda_start
    files = {0: FORWARD_FILE, 1: BACKWARD_FILE}  # keyed by the start of the switch
    rng = np.random.default_rng(seed)
    seeds = rng.integers(1, 2**24, size=2)

    ret = ""
    ret += "clear\n"
    ret += "# --------------------- VARIABLES-------------------------\n"
    ret += f"variable        THERMO_FREQ     equal {thermo_freq:d}\n"
    ret += f"variable        TEMP            equal {temp:f}\n"
    ret += f"variable        TAU_T           equal {tau_t:f}\n"
    ret += f"variable        NSTEPS_EQUI_START equal {equi_steps_start:d}\n"
    ret += f"variable        NSTEPS_SWITCH   equal {switch_steps:d}\n"
    ret += f"variable        NSTEPS_EQUI_END equal {equi_steps_end:d}\n"
    ret += f"variable        LAMBDA          equal {lambda_start:d}\n"
    ret += "variable        ZERO            equal 0\n"
    ret += "variable        STEP            equal step\n"
    ret += "# ---------------------- INITIALIZAITION ------------------\n"
    ret += "units           metal\n"
    ret += "boundary        p p p\n"
    ret += "atom_style      atomic\n"
    ret += "# --------------------- ATOM DEFINITION ------------------\n"
    ret += "box             tilt large\n"
    ret += f"read_data       {conf_file}\n"
    if copies is not None:
        ret += f"replicate       {copies[0]:d} {copies[1]:d} {copies[2]:d}\n"
    ret += "change_box      all triclinic\n"
    for jj in range(len(mass_map)):
        ret += f"mass            {jj + 1:d} {mass_map[jj]:f}\n"
    ret += "# --------------------- FORCE FIELDS ---------------------\n"
    ret += _switching_ff(
        step, soft_param, model, if_meam=if_meam, meam_model=meam_model
    )
    ret += "# --------------------- MD SETTINGS ----------------------\n"
    ret += "neighbor        1.0 bin\n"
    ret += f"timestep        {timestep}\n"
    ret += "thermo          ${THERMO_FREQ}\n"
    ret += "thermo_style    custom step ke pe etotal temp press vol v_LAMBDA v_e_diff\n"
    ret += "thermo_modify   format 8 %.10e format 9 %.16e\n"
    if langevin:
        ret += "fix             1 all nve\n"
        ret += f"fix             2 all langevin ${{TEMP}} ${{TEMP}} ${{TAU_T}} {seeds[0]:d} zero yes\n"
    else:
        ret += "fix             1 all nvt temp ${TEMP} ${TEMP} ${TAU_T}\n"
        ret += "fix             mzero all momentum 10 linear 1 1 1\n"
    ret += "# --------------------- INITIALIZE -----------------------\n"
    ret += f"velocity        all create ${{TEMP}} {seeds[1]:d} dist gaussian\n"
    ret += "velocity        all zero linear\n"
    ret += "# --------------------- EQUILIBRATION AT THE START ------\n"
    ret += "run             ${NSTEPS_EQUI_START}\n"
    for lam_a, lam_b, tag in (
        (lambda_start, lambda_end, "sw1"),
        (lambda_end, lambda_start, "sw2"),
    ):
        ret += f"# --------------------- SWITCH {lam_a:d} -> {lam_b:d} --------------\n"
        ret += f"variable        LAMBDA          equal ramp({lam_a:d},{lam_b:d})\n"
        ret += (
            f'fix             {tag} all print ${{THERMO_FREQ}} "${{STEP}} ${{LAMBDA}} ${{e_diff}}" '
            f'file {files[lam_a]} screen no title "# step lambda dU/dlambda[eV]"\n'
        )
        ret += "run             ${NSTEPS_SWITCH}\n"
        ret += f"unfix           {tag}\n"
        if tag == "sw1":
            ret += "# --------------------- EQUILIBRATION AT THE END --------\n"
            ret += f"variable        LAMBDA          equal {lam_b:d}\n"
            ret += "run             ${NSTEPS_EQUI_END}\n"
    ret += "write_data      out.lmp\n"
    return ret


def _normalize_soft_param(jdata):
    """Prepare soft_param as dpti.hti_liq does: element count from the masses, water aliases."""
    mass_map = get_first_matched_key_from_dict(jdata, ["mass_map", "model_mass_map"])
    sparam = jdata["soft_param"]
    if "sigma_oo" in sparam:
        sparam["sigma_0_0"] = sparam["sigma_oo"]
        sparam["sigma_0_1"] = sparam["sigma_oh"]
        sparam["sigma_1_1"] = sparam["sigma_hh"]
    element_num = len(mass_map)
    sparam["element_num"] = element_num
    if sparam.get("sigma", None) is None:
        for i in range(element_num):
            for j in range(i, element_num):
                if not sparam.get(f"sigma_{i}_{j}", None):
                    raise RuntimeError(
                        f"there must be key-value for sigma or sigma_{i}_{j} in soft_param"
                    )


def _step_inputs(jdata, step, if_meam=False, meam_model=None):
    """LAMMPS inputs and task metadata of all cycles of one step (no file system changes)."""
    noneq = jdata["noneq"]
    mass_map = get_first_matched_key_from_dict(jdata, ["mass_map", "model_mass_map"])
    timestep = get_first_matched_key_from_dict(jdata, ["timestep", "dt"])
    thermo_freq = get_first_matched_key_from_dict(jdata, ["thermo_freq", "stat_freq"])
    switch_list = _per_step(noneq["switch_steps"], step, "switch_steps")
    if isinstance(switch_list, int):
        switch_list = [switch_list]
    ncycles = _per_step(noneq["ncycles"], step, "ncycles")
    equi_start = _per_step(noneq["equi_steps_start"], step, "equi_steps_start")
    equi_end = _per_step(noneq["equi_steps_end"], step, "equi_steps_end")
    lambda_start = _per_step(noneq.get("lambda_start", 0), step, "lambda_start")
    seed = noneq.get("seed", 0)

    tasks = []
    for nsw in switch_list:
        for icycle in range(ncycles):
            task_seed = [seed, STEPS.index(step), int(nsw), icycle]
            lmp_str = _gen_lammps_input(
                step,
                "conf.lmp",
                mass_map,
                jdata["soft_param"],
                "graph.pb",
                lambda_start,
                equi_start,
                nsw,
                equi_end,
                timestep,
                jdata["temp"],
                tau_t=noneq.get("tau_t", jdata.get("tau_t", 0.1)),
                langevin=noneq.get("langevin", True),
                thermo_freq=thermo_freq,
                seed=task_seed,
                copies=jdata.get("copies", None),
                if_meam=if_meam,
                meam_model=meam_model,
            )
            info = {
                "step": step,
                "switch_steps": int(nsw),
                "switch_time_ps": nsw * timestep,
                "cycle": icycle,
                "lambda_start": lambda_start,
                "equi_steps_start": equi_start,
                "equi_steps_end": equi_end,
                "seed": task_seed,
            }
            tasks.append((lmp_str, info))
    return tasks


def _write_step_tasks(step_dir, tasks, meam_model=None):
    create_path(step_dir)
    for name in ("in.json", "conf.lmp", "graph.pb"):
        os.symlink(os.path.join("..", name), os.path.join(step_dir, name))
    if meam_model:
        relative_link_file(
            os.path.abspath(meam_model["library"]), os.path.abspath(step_dir)
        )
        relative_link_file(
            os.path.abspath(meam_model["potential"]), os.path.abspath(step_dir)
        )
    for idx, (lmp_str, info) in enumerate(tasks):
        work_path = os.path.join(step_dir, f"task.{idx:06d}")
        create_path(work_path)
        links = ["conf.lmp", "graph.pb"]
        if meam_model:
            links += [
                os.path.basename(meam_model[key]) for key in ("library", "potential")
            ]
        for name in links:
            os.symlink(os.path.join("..", name), os.path.join(work_path, name))
        with open(os.path.join(work_path, "in.lammps"), "w") as fp:
            fp.write(lmp_str)
        with open(os.path.join(work_path, "task.json"), "w") as fp:
            json.dump(info, fp, indent=4)


def make_tasks(iter_name, jdata, if_meam=None):
    """Generate nonequilibrium switching tasks for the three-step liquid HTI path."""
    if "noneq" not in jdata:
        raise RuntimeError("the parameter file needs a 'noneq' section")
    if not if_meam:
        if_meam = jdata.get("if_meam", False)
    meam_model = jdata.get("meam_model", None)
    steps = jdata["noneq"].get("steps", list(STEPS))
    for step in steps:
        if step not in STEPS:
            raise RuntimeError(f"unknown step {step}")
    _normalize_soft_param(jdata)
    # build every input first, so that invalid settings leave no partial job behind
    inputs = {
        step: _step_inputs(jdata, step, if_meam=if_meam, meam_model=meam_model)
        for step in steps
    }

    create_path(iter_name)
    shutil.copyfile(
        os.path.abspath(jdata["equi_conf"]), os.path.join(iter_name, "conf.lmp")
    )
    jdata["equi_conf"] = "conf.lmp"
    if jdata.get("model", None):
        shutil.copyfile(
            os.path.abspath(jdata["model"]), os.path.join(iter_name, "graph.pb")
        )
        jdata["model"] = "graph.pb"
    else:
        jdata["model"] = None
    with open(os.path.join(iter_name, "in.json"), "w") as fp:
        json.dump(jdata, fp, indent=4)
    for step in steps:
        _write_step_tasks(
            os.path.join(iter_name, STEP_DIRS[step]),
            inputs[step],
            meam_model=meam_model,
        )


def switching_work(path):
    """Work of one switch, int dU/dlambda dlambda along the trajectory (trapezoidal rule)."""
    data = np.loadtxt(path, ndmin=2)
    lam, de = data[:, 1], data[:, 2]
    return float(np.sum(0.5 * (de[1:] + de[:-1]) * np.diff(lam)))


def _post_step(step_dir, natoms, nbins=50):
    """Linear-response estimate for every switching time of one step.

    Returns ``{switch_steps: {...}}`` with the per-atom free-energy change ``dA``, its
    standard error over cycles, the dissipated energy ``Q`` and the number of cycles.
    Cycles without both switch files are skipped.
    """
    tasks = sorted(glob.glob(os.path.join(step_dir, "task.[0-9]*")))
    groups = {}
    for task in tasks:
        info = json.load(open(os.path.join(task, "task.json")))
        fw = os.path.join(task, FORWARD_FILE)
        bw = os.path.join(task, BACKWARD_FILE)
        if not (os.path.isfile(fw) and os.path.isfile(bw)):
            continue
        w_f = switching_work(fw) / natoms
        w_b = switching_work(bw) / natoms
        g = groups.setdefault(
            info["switch_steps"],
            {"time": info["switch_time_ps"], "wf": [], "wb": [], "loops": []},
        )
        g["wf"].append(w_f)
        g["wb"].append(w_b)
        g["loops"].append((np.loadtxt(fw, ndmin=2), np.loadtxt(bw, ndmin=2)))

    result = {}
    edges = np.linspace(0, 1, nbins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    for nsw, g in sorted(groups.items()):
        wf, wb = np.array(g["wf"]), np.array(g["wb"])
        da = 0.5 * (wf - wb)
        q = 0.5 * (wf + wb)
        n = len(da)
        sem = float(np.std(da, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        result[nsw] = {
            "switch_time_ps": g["time"],
            "n_cycles": n,
            "dA": float(da.mean()),
            "dA_err": sem,
            "Q": float(q.mean()),
            "Q_err": float(np.std(q, ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
            "dA_cycles": da.tolist(),
            "Q_cycles": q.tolist(),
        }
        # mean forward and backward integrands in lambda bins (hysteresis loop)
        loop = np.full((nbins, 2), np.nan)
        for col, k in ((0, 0), (1, 1)):
            vals = np.concatenate([lp[k] for lp in g["loops"]])
            idx = np.clip(np.digitize(vals[:, 1], edges) - 1, 0, nbins - 1)
            cnt = np.bincount(idx, minlength=nbins)
            s = np.bincount(idx, weights=vals[:, 2], minlength=nbins)
            loop[:, col] = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan) / natoms
        np.savetxt(
            os.path.join(step_dir, f"loop.{nsw:d}.out"),
            np.column_stack([centers, loop]),
            fmt="%.10e",
            header="lambda dU/dlambda_forward[eV/atom] dU/dlambda_backward[eV/atom]",
        )
    with open(os.path.join(step_dir, "noneq.out"), "w") as fp:
        fp.write(
            "# switch_steps switch_time[ps] n_cycles dA[eV/atom] dA_err Q[eV/atom] Q_err\n"
        )
        for nsw, r in result.items():
            fp.write(
                f"{nsw:d} {r['switch_time_ps']:g} {r['n_cycles']:d} {r['dA']:.10f} "
                f"{r['dA_err']:.3e} {r['Q']:.6e} {r['Q_err']:.3e}\n"
            )
    return result


def compute_task(
    job, free_energy_type="helmholtz", manual_pv=None, manual_pv_err=None, npt=None
):
    """Combine the switching results of all steps into the free energy of the liquid.

    The total is reported for every switching time available in all computed steps;
    steps that were not generated are reported as missing.
    """
    jdata = json.load(open(os.path.join(job, "in.json")))
    with open(os.path.join(job, "conf.lmp")) as fp:
        sys_data = lmp.to_system_data(fp.read().split("\n"))
    natoms = sum(sys_data["atom_numbs"])
    if "copies" in jdata:
        natoms *= np.prod(jdata["copies"])

    fe_ideal = einstein.ideal_gas_fe(job)
    print(f"# fe of ideal gas : {fe_ideal:20.12f}")
    steps = {}
    for step in STEPS:
        step_dir = os.path.join(job, STEP_DIRS[step])
        if not os.path.isdir(step_dir):
            print(f"# {step:9s}: not generated")
            continue
        steps[step] = _post_step(step_dir, natoms)
        for nsw, r in steps[step].items():
            print(
                f"# {step:9s} t_s = {r['switch_time_ps']:8.1f} ps  n = {r['n_cycles']:2d}  "
                f"dA = {r['dA']:16.10f} +- {r['dA_err']:.2e}  Q = {r['Q']:.3e} eV/atom"
            )

    pv, pv_err = 0.0, 0.0
    if free_energy_type == "gibbs":
        unit_cvt = 1e5 * (1e-10**3) / pc.electron_volt
        if npt is not None:
            npt_info = json.load(open(os.path.join(npt, "result.json")))
            anchor = hti.get_npt_anchor_state(npt)
            pv = anchor["p0"] * npt_info["v"] * unit_cvt
            pv_err = anchor["p0"] * npt_info["v_err"] * unit_cvt * np.sqrt(3)
        elif manual_pv is not None:
            pv = manual_pv
            pv_err = manual_pv_err if manual_pv_err is not None else 0.0
        else:
            raise RuntimeError("Gibbs free energy needs --npt or --pv")
        print(f"# pv = {pv:.10f} +- {pv_err:.3e} eV/atom")
    elif free_energy_type != "helmholtz":
        raise RuntimeError("unknown free energy type")

    totals = {}
    if len(steps) == len(STEPS):
        common = set.intersection(*(set(v) for v in steps.values()))
        for nsw in sorted(common):
            fe = fe_ideal + sum(steps[s][nsw]["dA"] for s in STEPS) + pv
            err = np.sqrt(sum(steps[s][nsw]["dA_err"] ** 2 for s in STEPS) + pv_err**2)
            totals[nsw] = {"free_energy": fe, "err": float(err)}
            print(
                f"# {free_energy_type} free energy, t_s = {nsw:d} steps in every step: {fe:20.12f} +- {err:.3e} eV/atom"
            )

    info = {
        "free_energy_type": free_energy_type,
        "ideal_gas": fe_ideal,
        "pv": pv,
        "pv_err": pv_err,
        "steps": {s: {str(k): v for k, v in r.items()} for s, r in steps.items()},
        "totals": {str(k): v for k, v in totals.items()},
    }
    with open(os.path.join(job, "result.json"), "w") as fp:
        json.dump(info, fp, indent=4)
    return info


def add_module_subparsers(main_subparsers):
    module_parser = main_subparsers.add_parser(
        "hti_liq_noneq",
        help="Nonequilibrium (adiabatic switching) Hamiltonian TI for atomic liquid",
    )
    module_subparsers = module_parser.add_subparsers(
        help="commands of nonequilibrium Hamiltonian TI for atomic liquid",
        dest="command",
        required=True,
    )
    parser_gen = module_subparsers.add_parser("gen", help="Generate a job")
    parser_gen.add_argument(
        "PARAM", type=str, help="json parameter file with a 'noneq' section"
    )
    parser_gen.add_argument(
        "-o",
        "--output",
        type=str,
        default="new_job",
        help="the output folder for the job",
    )
    parser_gen.add_argument(
        "-z", "--meam", help="whether use meam instead of dp", action="store_true"
    )
    parser_gen.set_defaults(func=handle_gen)

    parser_compute = module_subparsers.add_parser(
        "compute", help="Compute the result of a job"
    )
    parser_compute.add_argument("JOB", type=str, help="folder of the job")
    parser_compute.add_argument(
        "-t",
        "--type",
        type=str,
        default="helmholtz",
        choices=["helmholtz", "gibbs"],
        help="the type of free energy",
    )
    parser_compute.add_argument(
        "-g",
        "--pv",
        type=float,
        default=None,
        help="press*vol value to calculate Gibbs free energy",
    )
    parser_compute.add_argument(
        "-G", "--pv-err", type=float, default=None, help="press*vol error"
    )
    parser_compute.add_argument(
        "--npt",
        type=str,
        default=None,
        help="directory of the npt task; PV from its result",
    )
    parser_compute.set_defaults(func=handle_compute)


def handle_gen(args):
    jdata = json.load(open(args.PARAM))
    make_tasks(args.output, jdata, if_meam=args.meam)


def handle_compute(args):
    with tee_stdout(os.path.join(args.JOB, "result.out")):
        compute_task(
            job=args.JOB,
            free_energy_type=args.type,
            manual_pv=args.pv,
            manual_pv_err=args.pv_err,
            npt=args.npt,
        )
