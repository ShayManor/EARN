# EARN

Code and run data for the paper "Online RL Must Earn Control of the Robot".

EARN trains a policy on the robot from an existing controller. Each executed action is a blend of the controller's action and the policy's action, weighted by the policy's authority. The authority rises by 1/K after each completed lap and falls by 2/K after each failed lap.

This repository contains the method, the four baselines, the three simulated robots, the Spot hardware runner, every run file behind the paper's results, and the scripts that draw the paper's figures from those files.

## Setup

The code needs Python with NumPy, SciPy, and MuJoCo. Figures also need Matplotlib and PyMuPDF. The commands below use [uv](https://docs.astral.sh/uv/) to supply them, and were tested with Python 3.13, NumPy 2.5.5, SciPy 1.18.1, and MuJoCo 4.1.0.

```bash
py() { uv run --no-project --with numpy --with scipy --with mujoco --with matplotlib --with pymupdf --with pytest env PYTHONPATH=src python "$@"; }
py -m pytest tests -q
```

## Layout

| Path | Contents |
|---|---|
| `src/rl_sim2real/online/methods/ours.py` | EARN |
| `src/rl_sim2real/online/methods/` | Baselines: `cheq.py`, `dflf.py`, `ibrl.py`, `ilc.py`, and the controller alone in `prior.py` |
| `src/rl_sim2real/online/harness.py` | Training loop shared by every method |
| `src/rl_sim2real/online/envs.py`, `drone_env.py`, `arm_env.py` | Simulated Spot, quadrotor, and arm |
| `src/rl_sim2real/online/spot_real_env.py` | Spot hardware environment |
| `configs/` | Method settings for each group of runs |
| `scripts/run_online_sim.py` | Simulation runner |
| `scripts/run_spot_suite.py` | Spot hardware runner |
| `scripts/figures/` | Figure scripts |
| `results/showcase/` | Simulation run files, one JSON per method and seed |
| `results/spot_oval_real/` | Spot hardware runs and the oval track |

In the run files and configs, EARN is `ours_r3` on Spot, `ours_hw` on the drone, and `ours_gs8` on the arm. The controller is `prior`, and the baselines are `cheq_edge`, `dflf_edge`, `ibrl`, and `ilc`.

## Figures from the stored runs

Each script takes an output directory and reads the run files under `results/`.

```bash
mkdir -p out
py scripts/figures/controller_limit_figure.py out   # controller speed sweep on Spot
py scripts/figures/experiments_figures.py out       # Spot hardware training, simulation results
py scripts/figures/analysis_figure.py out           # authority rules, ablations
py scripts/figures/alpha_cadence_figure.py out      # authority raised within a lap
```

`experiments_figures.py` prints each method's evaluation speed relative to the controller and its tracking error, which are the numbers in the paper's Experiments section.

## Rerunning the simulations

Each command below runs one group. A run writes `<out>/<out-name>/<tag>/<condition>_seed<seed>.json` and is skipped if that file exists, so an interrupted command resumes when it is run again. One EARN run takes about 25 minutes on one CPU core, and `--workers` sets the number of runs in parallel.

```bash
SPOT='--env spot --env-kwargs {"spline_path":"results/spot_oval_real/track/figure8_spline.json"} --laps 75 --eval-at 10 20 30 40 50 60 75'
DRONE='--env rl_sim2real.online.drone_env:DroneRaceEnv --env-kwargs {"tube_radius":0.22,"prior_lookahead":0.12,"v_prior":0.6,"v_min":0.45} --laps 300 --eval-at 20 50 100 150 200 300'
ARM='--env rl_sim2real.online.arm_env:ArmWipeEnv --env-kwargs {"sim2real":{"payload_mass_bonus":1.0},"max_speed":1.5}'
RUN='py scripts/run_online_sim.py --out results/rerun --workers 8'

# Main results, 10 seeds
$RUN $SPOT  --conds configs/spot_main.json  --out-name spot  --tag main --seed-start 100 --seeds 10
$RUN $DRONE --conds configs/drone_main.json --out-name drone --tag main --seed-start 110 --seeds 10
$RUN $ARM   --conds configs/arm_main.json   --out-name arm   --tag main --seed-start 110 --seeds 10 --laps 600 --eval-at 100 200 300 400 500 600

# Authority rules and ablations, 5 seeds
$RUN $SPOT  --conds configs/spot_ablations.json  --out-name spot  --tag ablations --seed-start 100 --seeds 5
$RUN $DRONE --conds configs/drone_ablations.json --out-name drone --tag ablations --seed-start 100 --seeds 5
$RUN $ARM   --conds configs/arm_400.json         --out-name arm   --tag base400   --seed-start 100 --seeds 10 --laps 400 --eval-at 50 100 200 300 400
$RUN $ARM   --conds configs/arm_ablations.json   --out-name arm   --tag ablations --seed-start 100 --seeds 5  --laps 400 --eval-at 50 100 200 300 400

# Authority raised within a lap on Spot, 10 seeds
$RUN $SPOT  --conds configs/spot_interval.json --out-name spot --tag interval --seed-start 100 --seeds 10
```

These commands are written for bash. In zsh, run `setopt shwordsplit` first.

The ablation configs name each variant by the setting it changes: `ramp` is K, `warm` is W, `h` is the hidden width, `uncgate` and `uncgate_rel` are the two authority rules based on critic disagreement, and `alpha_5s`, `alpha_1s`, and `alpha_step` raise the authority within a lap.

A run is deterministic for a given seed on one machine. Across machines and library versions, a rerun matches the stored run for the first laps and then departs from it, because floating-point differences grow through training. Compare reruns with the stored runs by their means over seeds.

## Spot hardware

`results/spot_oval_real/raw/runs/` contains the hardware runs: EARN, DFLF, CHEQ, IBRL, and ILC at seed 42, and the controller's speed sweeps. Each run directory has `results.json` with one entry per lap and `telemetry.jsonl` with one entry per control step. The track is in `results/spot_oval_real/track/`.

The hardware runner needs the Boston Dynamics Spot SDK and reads `SPOT_IP`, `SPOT_USERNAME`, and `SPOT_PASSWORD` from the environment. The first command below tries it with a simulated robot, and the second runs the suite on Spot.

```bash
py scripts/run_spot_suite.py --out /tmp/spot_dry --sim --laps 3 --only ours_seed --seeds 42
py scripts/run_spot_suite.py --out <dir> --spline-path results/spot_oval_real/track/figure8_spline.json --frame-path results/spot_oval_real/track/run_frame.json
```

`scripts/spot_o.sh` and `scripts/spot_suite_jetson.sh` wrap the runner for the Jetson on the robot and contain that machine's paths.

## Third-party files

`external/mujoco_playground/mujoco_menagerie/franka_emika_panda/` is the Franka Panda model from MuJoCo Menagerie (Apache 2.0). `external/safe-control-gym/` contains the Crazyflie description from safe-control-gym (MIT). Each directory includes its license.

## License

Apache 2.0.
