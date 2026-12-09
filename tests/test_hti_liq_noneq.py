import glob
import json
import os
import shutil
import unittest

import numpy as np
from context import dpti

import dpti.hti_liq_noneq as noneq

NOOP_SETTINGS = {
    "switch_steps": {"soft_on": [100], "deep_on": [100, 200], "soft_off": [100, 200]},
    "ncycles": 2,
    "equi_steps_start": 50,
    "equi_steps_end": {"soft_on": 50, "deep_on": 100, "soft_off": 100},
    "lambda_start": {"soft_on": 0, "deep_on": 0, "soft_off": 1},
    "langevin": True,
    "tau_t": 0.1,
    "seed": 7,
}


def _load_jdata():
    with open(os.path.join("benchmark_hti_liq", "three_step", "jdata.json")) as f:
        jdata = json.load(f)
    jdata["model"] = os.path.join("benchmark_hti_liq", "graph.pb")
    jdata["noneq"] = json.loads(json.dumps(NOOP_SETTINGS))
    return jdata


def _write_switch(path, lam, de):
    np.savetxt(
        path,
        np.column_stack([np.arange(len(lam)), lam, de]),
        header="step lambda dU/dlambda[eV]",
    )


class TestHtiLiqNoneq(unittest.TestCase):
    def setUp(self):
        self.test_dir = "tmp_hti_liq_noneq"
        if os.path.isdir(self.test_dir):
            shutil.rmtree(self.test_dir)

    def tearDown(self):
        if os.path.isdir(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_make_tasks(self):
        noneq.make_tasks(self.test_dir, _load_jdata())
        ntasks = {
            step: len(
                glob.glob(os.path.join(self.test_dir, noneq.STEP_DIRS[step], "task.*"))
            )
            for step in noneq.STEPS
        }
        self.assertEqual(ntasks, {"soft_on": 2, "deep_on": 4, "soft_off": 4})
        task = os.path.join(self.test_dir, "02.soft_off", "task.000003")
        info = json.load(open(os.path.join(task, "task.json")))
        self.assertEqual(info["switch_steps"], 200)
        self.assertEqual(info["cycle"], 1)
        self.assertEqual(info["lambda_start"], 1)
        lmp_in = open(os.path.join(task, "in.lammps")).read()
        self.assertIn("variable        INV_LAMBDA equal 1-v_LAMBDA\n", lmp_in)
        self.assertNotIn("1-${LAMBDA}", lmp_in)
        self.assertEqual(lmp_in.count("adapt/fep 1 "), 1)
        self.assertIn("v_INV_LAMBDA scale yes reset yes\n", lmp_in)
        # starts at lambda = 1: the first switch is backward, the second forward
        self.assertLess(lmp_in.index("ramp(1,0)"), lmp_in.index("ramp(0,1)"))
        self.assertLess(
            lmp_in.index(noneq.BACKWARD_FILE), lmp_in.index(noneq.FORWARD_FILE)
        )
        self.assertIn("variable        NSTEPS_SWITCH   equal 200\n", lmp_in)
        self.assertIn("variable        NSTEPS_EQUI_END equal 100\n", lmp_in)
        self.assertEqual(lmp_in.count("run             ${NSTEPS_SWITCH}"), 2)
        self.assertIn("fix             2 all langevin", lmp_in)
        deep = open(
            os.path.join(self.test_dir, "01.deep_on", "task.000000", "in.lammps")
        ).read()
        self.assertIn("adapt/fep 1 pair deepmd scale * * v_LAMBDA reset yes\n", deep)
        self.assertLess(deep.index("ramp(0,1)"), deep.index("ramp(1,0)"))
        # independent cycles get different seeds
        seeds = {
            open(
                os.path.join(self.test_dir, "01.deep_on", f"task.{ii:06d}", "in.lammps")
            )
            .read()
            .split("velocity        all create ${TEMP} ")[1]
            .split()[0]
            for ii in range(4)
        }
        self.assertEqual(len(seeds), 4)

    def test_multi_element_soft_lj(self):
        # every pair of a two-element system gets a soft-core LJ term and an FEP perturbation
        jdata = _load_jdata()
        jdata["mass_map"] = [28.08, 15.999]
        jdata["soft_param"] = {
            "sigma_0_0": 3.385,
            "sigma_0_1": 1.402,
            "sigma_1_1": 2.913,
            "epsilon_0_0": 0.061,
            "epsilon_0_1": 3.205,
            "epsilon_1_1": 0.067,
            "activation_0_0": 0.5,
            "activation_0_1": 0.5,
            "activation_1_1": 0.5,
            "n": 1,
            "alpha_lj": 0.5,
            "rcut": 6,
        }
        noneq.make_tasks(self.test_dir, jdata)
        for step in noneq.STEPS:
            lmp_in = open(
                os.path.join(
                    self.test_dir, noneq.STEP_DIRS[step], "task.000000", "in.lammps"
                )
            ).read()
            for pair in ("1 1", "1 2", "2 2"):
                self.assertIn(f"pair_coeff      {pair} ", lmp_in)
            if step != "deep_on":
                self.assertIn("epsilon 1 2 v_EPSILON_1_2", lmp_in)

    def test_step_count_multiple_of_thermo_freq(self):
        jdata = _load_jdata()
        jdata["noneq"]["switch_steps"] = 105
        with self.assertRaises(RuntimeError):
            noneq.make_tasks(self.test_dir, jdata)

    def test_linear_response_estimator(self):
        # integrand a + b*lambda, lagging by +q (forward) and -q (backward):
        # dA = a + b/2 and Q = q per atom
        jdata = _load_jdata()
        noneq.make_tasks(self.test_dir, jdata)
        natoms = 4
        a, b, q = -1.5, 0.8, 0.02
        lam = np.linspace(0, 1, 101)
        for step in noneq.STEPS:
            for task in sorted(
                glob.glob(os.path.join(self.test_dir, noneq.STEP_DIRS[step], "task.*"))
            ):
                cyc = json.load(open(os.path.join(task, "task.json")))["cycle"]
                shift = 0.001 * (2 * cyc - 1)  # cycle-to-cycle scatter
                _write_switch(
                    os.path.join(task, noneq.FORWARD_FILE),
                    lam,
                    natoms * (a + b * lam + q + shift),
                )
                _write_switch(
                    os.path.join(task, noneq.BACKWARD_FILE),
                    lam[::-1],
                    natoms * (a + b * lam[::-1] - q + shift),
                )
        res = noneq._post_step(os.path.join(self.test_dir, "01.deep_on"), natoms)
        self.assertEqual(sorted(res), [100, 200])
        for r in res.values():
            self.assertAlmostEqual(r["dA"], a + b / 2, places=12)
            self.assertAlmostEqual(r["Q"], q + 0.0, places=12)
            self.assertEqual(r["n_cycles"], 2)
        loop = np.loadtxt(os.path.join(self.test_dir, "01.deep_on", "loop.100.out"))
        np.testing.assert_allclose(loop[:, 1] - loop[:, 2], 2 * q, atol=1e-10)

    def test_compute_task(self):
        jdata = _load_jdata()
        noneq.make_tasks(self.test_dir, jdata)
        with open(os.path.join(self.test_dir, "conf.lmp")) as fp:
            from dpti.lib import lmp

            natoms = sum(lmp.to_system_data(fp.read().split("\n"))["atom_numbs"])
        lam = np.linspace(0, 1, 11)
        target = {"soft_on": -0.6, "deep_on": -3.2, "soft_off": 1.8}
        for step, da in target.items():
            for task in glob.glob(
                os.path.join(self.test_dir, noneq.STEP_DIRS[step], "task.*")
            ):
                _write_switch(
                    os.path.join(task, noneq.FORWARD_FILE),
                    lam,
                    np.full_like(lam, natoms * (da + 0.01)),
                )
                _write_switch(
                    os.path.join(task, noneq.BACKWARD_FILE),
                    lam[::-1],
                    np.full_like(lam, natoms * (da - 0.01)),
                )
        info = noneq.compute_task(
            self.test_dir, free_energy_type="gibbs", manual_pv=0.4, manual_pv_err=0.0
        )
        fe_ideal = dpti.einstein.ideal_gas_fe(self.test_dir)
        # only t_s = 100 steps exists for all three steps
        self.assertEqual(list(info["totals"]), ["100"])
        self.assertAlmostEqual(
            info["totals"]["100"]["free_energy"],
            fe_ideal + sum(target.values()) + 0.4,
            places=10,
        )
        self.assertTrue(os.path.isfile(os.path.join(self.test_dir, "result.json")))


if __name__ == "__main__":
    unittest.main()
