"""pin_sim.py -- MuJoCo pull of a press-fitted pin: the data of the robotic-disassembly example.

A three-axis gantry robot (pin/scene_pin.xml) pulls a press-fitted steel pin
(pin/device_pin.xml) out of its housing through a series-elastic puller: a hook at the
robot's tool center point (TCP), connected to the top of the pin by a spring (a MuJoCo
tendon, k = 2000 N/m, c = 2 N s/m) whose deflection the puller measures.  The vertical
axis is a position servo (stiffness 1e4 N/m, damping 160 N s/m) commanded to raise the
hook at 20 mm/s; it springs back when the pin slips and the spring force drops.  The
interference fit presses on the pin (m = 0.05 kg) with N = 40 N over L = 19.5 mm, with
mu_s = 0.45 and mu_k = 0.30: the pin sticks, slips for about 17 ms, sticks again, ...,
and leaves the fit on its fourth slip (modes S K S K S K S K R).

MuJoCo simulates the robot axes, gravity, the friction constraint of the pin's slide
joint and the spring.  pin/sim_utils.py adds what MuJoCo lacks: FrictionLaw switches the
joint friction between mu_s N (stuck) and mu_k N (sliding), with a small velocity
hysteresis (v_slip = 1 mm/s, v_stick = 0.3 mm/s), sets it to 0 once the pin has left the
fit, and logs every switch as an event (breakaway, arrest, exit); engage() switches the
spring on when the hook is on the pin.

The robot program, the FrictionLaw settings and all constants are those of
pin_experiment.py of the earlier paper (dapinn-hybrid-surrogates/pin_extraction), and
pin/scene_pin.xml, pin/device_pin.xml and pin/sim_utils.py are copied from there (only
two comments of scene_pin.xml changed), so the simulated pull is the same, physics step
for physics step.

Recording fix
-------------
mujoco.mj_step(model, data) runs the forward pass at the current state (q_n, v_n) and
then integrates to (q_{n+1}, v_{n+1}).  On return, data.qpos, data.qvel and data.time
belong to step n+1, but every result of the forward pass -- site positions, tendon
length and tendon velocity, hence the spring force -- still belongs to (q_n, v_n).
pin_experiment.py read both right after mj_step, so each of its rows mixed two time
levels: the hook height and the spring length, rate and force were one physics step
(0.25 ms) older than the pin lift, the pin speed and the hook speed (in one step the pin
moves up to 0.135 mm during a slip, the hook 5 um at 20 mm/s).  Here
mujoco.mj_fwdPosition and mujoco.mj_fwdVelocity are called after every mj_step, before
anything is read, so every recorded signal belongs to the same state (q_{n+1}, v_{n+1})
at the recorded time t_{n+1}.  The two calls only recompute quantities derived from qpos
and qvel, which the next mj_step recomputes anyway, so the trajectory does not change:
check_identical() compares qpos and qvel after every physics step of the whole program,
run with and without the two calls.  The robot program keeps testing the TCP position of
the forward pass inside mj_step (one step old), as pin_experiment.py did, so that its
decisions cannot change either.

Time origin and events are those of pin_experiment.py: t = 0 at the first recorded step
of the pull; the events are the switch times of FrictionLaw minus that origin, rounded to
0.1 ms.  An event at t_e means that the switch was decided at the state of time t_e; the
new friction acts from t_e on.

Saved
-----
pin/pin_pull.npz, one entry per physics step (4 kHz) of the pull:
  t       time from the first recorded step of the pull [s]
  U       hook height above its position when the spring is unstretched with the pin
          seated: tcp_z - pin_top0 - rest_length [m]
  Ud      hook vertical speed (qvel of the joint slide_z) [m/s]
  x, v    lift and speed of the pin (qpos, qvel of its slide joint) [m, m/s]
  delta   spring deflection U - x [m]
  F       spring (tendon) force k (l - l0) + c dl/dt [N]
  state   friction state of the physics step that ends at t: 0 stick, 1 slip, 2 free
          (after an event at t_e the first row with the new state is t_e + dt)
  constants  JSON: g, m (from the mass matrix), k, c, N, mu_s, mu_k, L, pull_speed,
             timestep, rest_length, pin_top0, and the servo and FrictionLaw settings
  events     JSON: [[time, name], ...]
results/pin_sim.json: constants, events, itinerary, slip durations, peak force, and the
checks: (identity) the trajectory with and without the two calls; (a) the events against
those of pin_experiment.py; (b) the spring force against k delta + c (Ud - v); (c) U
against U(0) + the integral of Ud; (d) the creep of the pin in the stick phases; (e) the
friction force in the slips; (f) with the old recording at hand, the old file against
the new one.

Usage (from the code directory):
    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_sim.py
    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_sim.py --old PATH     # old data/pin.npz for (f)
"""
import argparse
import json
import os
import platform
import sys

import mujoco
import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
PIN_DIR = os.path.join(CODE, "pin")
sys.path.insert(0, PIN_DIR)

import sim_utils as su  # noqa: E402  (FrictionLaw, engage, motion profiles; copied unchanged)

SCENE = os.path.join(PIN_DIR, "scene_pin.xml")
DATA = os.path.join(PIN_DIR, "pin_pull.npz")
SUMMARY = os.path.join(CODE, "results", "pin_sim.json")
OLD_DATA = os.path.expanduser("~/Dyassembly_robotics/dapinn-hybrid-surrogates/pin_extraction/data/pin.npz")

# ---------------------------------------------------------------------------
# Constants and robot program of pin_experiment.py (units: m, kg, s, N)
# ---------------------------------------------------------------------------
FIT_NORMAL, MU_STATIC, MU_KINETIC, FIT_LENGTH = 40.0, 0.45, 0.30, 0.0195
PULLER_K, PULLER_C = 2000.0, 2.0
PULL_SPEED, PULL_HEIGHT, HOOK_ABOVE_PIN = 0.02, 0.045, 0.03
SAFE_Z, TRAVEL_SPEED, APPROACH_SPEED = 0.52, 0.2, 0.05
V_SLIP, V_STICK = 1e-3, 3e-4      # FrictionLaw: stick -> slip above V_SLIP, slip -> stick below V_STICK
PULL_STEP = "pull the pin out"

# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
WINDOW = 1.48                     # s, the window of the data set of the paper
OLD_EVENTS = [[0.5975, "breakaway"], [0.6145, "arrest"], [0.884, "breakaway"], [0.901, "arrest"],
              [1.1705, "breakaway"], [1.1875, "arrest"], [1.457, "breakaway"], [1.464, "exit"]]
STICK_MARGIN = 2e-3               # s, the interior of a stick phase leaves this much out at both ends
SLIP_MARGIN = 1e-3                # s, the friction of a slip is evaluated this far from its events


# =============================================================================
# The robot program and the recording
# =============================================================================
def plan_of(data):
    """The robot program of pin_experiment.py: (kind, text, target, speed or duration,
    profile) for each step; the hook is placed 30 mm above the top of the pin."""
    pin = data.site("pin_top").xpos.copy()
    hook = pin + [0, 0, HOOK_ABOVE_PIN]
    return [("move", "move above the pin", [hook[0], hook[1], SAFE_Z], TRAVEL_SPEED, "smooth"),
            ("move", "lower the hook to the pin", hook, APPROACH_SPEED, "smooth"),
            ("engage", "hook the pin (spring)", None, 0.3, None),
            ("move", PULL_STEP, hook + [0, 0, PULL_HEIGHT], PULL_SPEED, "linear"),
            ("wait", "hold the pulled pin", None, 0.3, None)]


def run(consistent=True, verbose=True):
    """Run the robot program of pin_experiment.py and record every physics step of the pull.

    consistent  True: mj_fwdPosition and mj_fwdVelocity after every mj_step, so that all
                recorded signals belong to the new state (the fix).  False: data are read
                right after mj_step, as in pin_experiment.py (two time levels).
    Returns a dict with
      rows    dict of arrays, one entry per physics step of the pull: absolute time
              'time', 'tcp_z', hook speed 'Ud', pin lift 'x' and speed 'v', spring force
              'F', friction 'state', tendon length and velocity, x/y of the TCP and of
              the top of the pin
      const   the constants (see the module docstring)
      events  FrictionLaw switches as (absolute time, name)
      steps   'time', 'qpos', 'qvel' after every physics step of the whole program
      free    True if the pin has left the fit
    """
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    law = su.FrictionLaw(model, "pin", MU_STATIC * FIT_NORMAL, MU_KINETIC * FIT_NORMAL, FIT_LENGTH,
                         v_slip=V_SLIP, v_stick=V_STICK)
    model.dof_frictionloss[law.dof] = law.static
    act = [model.actuator(n).id for n in ["motor_x", "motor_y", "motor_z"]]
    ten = model.tendon("puller").id
    tcp, top = model.site("tcp").id, model.site("pin_top").id
    zdof = model.joint("slide_z").dofadr[0]
    plan = plan_of(data)
    target = data.site_xpos[tcp].copy()
    # TCP position tested by the program: that of the last forward pass, i.e. what
    # data.site("tcp").xpos holds in pin_experiment.py (one physics step old after mj_step)
    seen = target.copy()
    rows, rest_length = [], None
    steps = dict(time=[], qpos=[], qvel=[])
    for kind, text, xyz, value, profile in plan:
        if verbose:
            print(f"t = {data.time:6.3f} s  {text}")
        t0, start = data.time, target.copy()
        if kind == "move":
            xyz = np.array(xyz, float)
            dist = float(np.linalg.norm(xyz - start))
            duration = dist / value + 0.5 * su.RAMP if profile == "linear" else max(1.5 * dist / value, 0.3)
        else:
            duration = value
        if kind == "engage":
            rest_length = su.engage(model, data, "puller", PULLER_K, PULLER_C)
            seen = data.site_xpos[tcp].copy()          # engage() runs mj_forward
        measuring = text == PULL_STEP
        while True:
            el = data.time - t0
            if kind == "move":
                u = (su.linear_profile(el, dist, value) / max(dist, 1e-12) if profile == "linear"
                     else su.smooth(el / duration))
                target = start + u * (xyz - start)
                if el >= duration and np.linalg.norm(seen - xyz) < 0.002:
                    break
            elif el >= duration:
                break
            if el > duration + 3.0:
                raise RuntimeError(f"step '{text}' did not finish")
            data.ctrl[act] = target
            law.update(data)
            mujoco.mj_step(model, data)
            seen = data.site_xpos[tcp].copy()
            if consistent:                             # the fix: everything at (q_{n+1}, v_{n+1})
                mujoco.mj_fwdPosition(model, data)
                mujoco.mj_fwdVelocity(model, data)
            steps["time"].append(data.time)
            steps["qpos"].append(data.qpos.copy())
            steps["qvel"].append(data.qvel.copy())
            if measuring:
                rows.append([data.time, data.site_xpos[tcp, 2], data.qvel[zdof], law.position(data),
                             data.qvel[law.dof], su.tendon_force(model, data, "puller"), law.code(),
                             data.ten_length[ten], data.ten_velocity[ten],
                             data.site_xpos[tcp, 0], data.site_xpos[tcp, 1],
                             data.site_xpos[top, 0], data.site_xpos[top, 1]])
    cols = ["time", "tcp_z", "Ud", "x", "v", "F", "state", "ten_length", "ten_velocity",
            "tcp_x", "tcp_y", "top_x", "top_y"]
    w = np.array(rows)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    pin_body = model.body("pin").id
    const = dict(g=float(-model.opt.gravity[2]), m=float(M[law.dof, law.dof]), k=PULLER_K, c=PULLER_C,
                 N=FIT_NORMAL, mu_s=MU_STATIC, mu_k=MU_KINETIC, L=FIT_LENGTH, pull_speed=PULL_SPEED,
                 timestep=float(model.opt.timestep), rest_length=rest_length,
                 pin_top0=float(model.body_pos[pin_body, 2] + model.site("pin_top").pos[2]),
                 servo_stiffness=float(model.actuator_gainprm[act[2], 0]),
                 servo_damping=float(model.dof_damping[zdof]), v_slip=V_SLIP, v_stick=V_STICK)
    return dict(rows={c: w[:, i] for i, c in enumerate(cols)}, const=const, events=list(law.events),
                steps={k: np.array(v) for k, v in steps.items()}, free=law.state == "free")


def dataset(sim):
    """The data set of a run: the arrays of pin_pull.npz (time from the first recorded step
    of the pull), the events relative to that origin (rounded to 0.1 ms, as in
    pin_experiment.py), the itinerary, the slip durations and the peak force."""
    r, c = sim["rows"], sim["const"]
    t_origin = float(r["time"][0])
    U = r["tcp_z"] - c["pin_top0"] - c["rest_length"]
    arrays = dict(t=r["time"] - t_origin, U=U, Ud=r["Ud"].copy(), x=r["x"].copy(), v=r["v"].copy(),
                  delta=U - r["x"], F=r["F"].copy(), state=r["state"].astype(np.int64))
    events = [[round(float(te - t_origin), 4), name] for te, name in sim["events"]]
    itinerary = "S" + "".join({"breakaway": "K", "arrest": "S", "exit": "R"}[e] for _, e in events)
    slips = [round(1e3 * (b[0] - a[0]), 2) for a, b in zip(events[:-1], events[1:]) if a[1] == "breakaway"]
    k = int(np.argmax(arrays["F"]))
    return dict(arrays=arrays, events=events, itinerary=itinerary, slip_durations_ms=slips,
                peak_force=float(arrays["F"][k]), peak_force_time=float(arrays["t"][k]), t_origin=t_origin)


def environment():
    return dict(python=sys.version.split()[0], numpy=np.__version__, mujoco=mujoco.__version__,
                platform=platform.platform(), processor=platform.processor())


def save(ds, sim, checks):
    """Write pin/pin_pull.npz and results/pin_sim.json."""
    np.savez_compressed(DATA, constants=json.dumps(sim["const"]), events=json.dumps(ds["events"]),
                        **ds["arrays"])
    a = ds["arrays"]
    summary = dict(
        description="MuJoCo pull of a press-fitted pin (pin_sim.py); every physics step of the pull, "
                    "all signals at the same state (mj_fwdPosition and mj_fwdVelocity after mj_step)",
        data=os.path.relpath(DATA, CODE), scene=os.path.relpath(SCENE, CODE),
        constants=sim["const"], events=ds["events"], itinerary=ds["itinerary"],
        slip_durations_ms=ds["slip_durations_ms"], peak_force=ds["peak_force"],
        peak_force_time=ds["peak_force_time"], out_of_fit=bool(sim["free"]),
        n_steps=int(len(a["t"])), last_time=float(a["t"][-1]), time_origin=ds["t_origin"],
        settings=dict(window=WINDOW, stick_margin=STICK_MARGIN, slip_margin=SLIP_MARGIN),
        checks=checks, environment=environment())
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    with open(SUMMARY, "w") as fh:
        json.dump(summary, fh, indent=1)
    print("saved", DATA)
    print("saved", SUMMARY)


# =============================================================================
# Checks
# =============================================================================
def check_identical(a, b):
    """Trajectory without (a) and with (b) the two forward calls after mj_step: time, qpos and
    qvel after every physics step of the whole program, compared bit for bit."""
    sa, sb = a["steps"], b["steps"]
    out = dict(steps_without=int(len(sa["time"])), steps_with=int(len(sb["time"])),
               events_identical=a["events"] == b["events"])
    if len(sa["time"]) == len(sb["time"]):
        for k in ("time", "qpos", "qvel"):
            out[f"{k}_identical"] = bool(np.array_equal(sa[k], sb[k]))
            out[f"max_abs_diff_{k}"] = float(np.abs(sa[k] - sb[k]).max())
    out["identical"] = bool(out["events_identical"] and all(out.get(f"{k}_identical", False)
                                                            for k in ("time", "qpos", "qvel")))
    return out


def check_events(ds):
    """(a) The events against those of pin_experiment.py (OLD_EVENTS)."""
    ev = ds["events"]
    same_names = [e[1] for e in ev] == [e[1] for e in OLD_EVENTS]
    diff = max(abs(e[0] - o[0]) for e, o in zip(ev, OLD_EVENTS)) if same_names else None
    return dict(equal=ev == OLD_EVENTS, same_names=same_names, max_abs_time_diff=diff, reference=OLD_EVENTS)


def check_force(ds, sim):
    """(b) Spring force against k delta + c (Ud - v) on [0, WINDOW], split into the spring
    and damper parts of the tendon, and the x/y offsets between the hook and the pin top."""
    a, c, r = ds["arrays"], sim["const"], sim["rows"]
    w = a["t"] <= WINDOW + 1e-9
    res = a["F"] - (c["k"] * a["delta"] + c["c"] * (a["Ud"] - a["v"]))
    spring = c["k"] * (r["ten_length"] - c["rest_length"] - a["delta"])
    damper = c["c"] * (r["ten_velocity"] - (a["Ud"] - a["v"]))
    return dict(max_abs_residual=float(np.abs(res[w]).max()),
                max_abs_spring_part=float(np.abs(spring[w]).max()),
                max_abs_damper_part=float(np.abs(damper[w]).max()),
                max_abs_dx=float(np.abs(r["tcp_x"] - r["top_x"])[w].max()),
                max_abs_dy=float(np.abs(r["tcp_y"] - r["top_y"])[w].max()))


def check_hook(ds, const):
    """(c) U against U(0) + the integral of Ud on [0, WINDOW]: trapezoidal rule, and the
    right-endpoint rule U_{n+1} = U_n + dt Ud_{n+1} of MuJoCo's semi-implicit Euler step."""
    a, dt = ds["arrays"], const["timestep"]
    w = a["t"] <= WINDOW + 1e-9
    U, Ud = a["U"], a["Ud"]
    trap = U[0] + np.concatenate([[0.0], np.cumsum(0.5 * dt * (Ud[1:] + Ud[:-1]))])
    right = U[0] + np.concatenate([[0.0], np.cumsum(dt * Ud[1:])])
    return dict(max_abs_trapezoid=float(np.abs(U - trap)[w].max()),
                max_abs_right_endpoint=float(np.abs(U - right)[w].max()))


def phases(ds, const):
    """Stick and slip phases of the pull from the events: (kind, i0, i1, end event), with
    i0, i1 the rows of the events that start and end the phase."""
    t, dt = ds["arrays"]["t"], const["timestep"]
    out, i0, kind = [], 0, "stick"
    for te, name in ds["events"]:
        i1 = int(round(te / dt))
        assert abs(t[i1] - te) < 0.5 * dt
        out.append((kind, i0, i1, name))
        i0, kind = i1, {"breakaway": "slip", "arrest": "stick", "exit": "free"}[name]
    out.append((kind, i0, len(t) - 1, None))
    return out


def check_creep(ds, const):
    """(d) Creep of the pin in each stick phase: lift change and max |v| from the start of
    the phase (t = 0 or the arrest) to the breakaway, and in the interior (STICK_MARGIN
    away from both events)."""
    a, dt = ds["arrays"], const["timestep"]
    t, x, v = a["t"], a["x"], a["v"]
    n = int(round(STICK_MARGIN / dt))
    out = []
    for kind, i0, i1, end in phases(ds, const):
        if kind != "stick":
            continue
        j0, j1 = (i0 + n if i0 > 0 else 0), i1 - n
        out.append(dict(start=float(t[i0]), end=float(t[i1]), lift_at_start=float(x[i0]),
                        lift_change=float(x[i1] - x[i0]), max_abs_v=float(np.abs(v[i0:i1 + 1]).max()),
                        interior=[float(t[j0]), float(t[j1])], interior_lift_change=float(x[j1] - x[j0]),
                        interior_max_abs_v=float(np.abs(v[j0:j1 + 1]).max())))
    return out


def check_friction(ds, const):
    """(e) Friction force in each slip, F - m g - m a, with a_n = (v_{n+1} - v_n)/dt (MuJoCo's
    step: v_{n+1} = v_n + dt qacc_n, with qacc_n from the state n of row n), on the rows at
    least SLIP_MARGIN away from the events of the slip.

    MuJoCo's implicitfast step treats the tendon damping implicitly: the row of the pin is
    (m + dt c) a_n = F_n - m g - f_n, with f_n the friction force.  (Only the diagonal term
    enters; the coupling to the hook, a dof on another branch of the kinematic tree, does
    not.)  So F - m g - m a = f + dt c a, and 'corrected' subtracts dt c a."""
    a, dt = ds["arrays"], const["timestep"]
    m, g, c = const["m"], const["g"], const["c"]
    acc = np.diff(a["v"]) / dt
    fric = a["F"][:-1] - m * g - m * acc
    corrected = fric - dt * c * acc
    n = int(round(SLIP_MARGIN / dt))
    out = []
    for kind, i0, i1, end in phases(ds, const):
        if kind != "slip":
            continue
        s = slice(i0 + n, i1 - n + 1)
        f, fc = fric[s], corrected[s]
        out.append(dict(start=float(a["t"][i0]), end=float(a["t"][i1]), end_event=end,
                        rows=[float(a["t"][i0 + n]), float(a["t"][i1 - n])],
                        mean=float(f.mean()), min=float(f.min()), max=float(f.max()),
                        corrected_mean=float(fc.mean()), corrected_min=float(fc.min()),
                        corrected_max=float(fc.max()), acc=[float(acc[s].min()), float(acc[s].max())],
                        max_abs_v=float(np.abs(a["v"][i0:i1 + 1]).max()),
                        lift_change=float(a["x"][i1] - a["x"][i0])))
    return out


def check_old(ds, sim, sim_old, path):
    """(f) The old recording (data/pin.npz of pin_experiment.py) against this one.

    port        sim_old (this program without the fix) against the old file, column by
                column: zero if the port reproduces pin_experiment.py exactly.
    same_row    pin lift, pin speed, hook speed, state, time: the same rows in both files.
    shifted     hook height and spring length, rate, force of old row r+1 against new row r
                (the old file read them one physics step late).
    delta       new delta - old delta, old delta = (tcp_z - pin_top0 - rest_length) - lift.
    """
    d = np.load(path)
    co = json.loads(str(d["constants"]))
    names = {"pin_t": "time", "pin_tcp_z": "tcp_z", "pin_tcp_vz": "Ud", "pin_spring_length": "ten_length",
             "pin_spring_rate": "ten_velocity", "pin_spring_force": "F", "pin_lift": "x",
             "pin_speed": "v", "pin_friction_state": "state"}
    ro, rn, a, c = sim_old["rows"], sim["rows"], ds["arrays"], sim["const"]
    out = dict(path=path.replace(os.path.expanduser("~"), "~"), rows_old=int(len(d["pin_t"])), rows_new=int(len(a["t"])),
               old_constants=co, same_constants=dict(pin_top0=co["pin_top0"] == c["pin_top0"],
                                                     rest_length=co["puller_rest_length"] == c["rest_length"],
                                                     m=co["pin_mass"] == c["m"]))
    if len(d["pin_t"]) != len(a["t"]):
        return out
    out["port_max_abs_diff"] = {k: float(np.abs(d[k] - ro[v]).max()) for k, v in names.items()}
    out["same_row_max_abs_diff"] = {k: float(np.abs(d[k] - rn[names[k]]).max())
                                    for k in ("pin_t", "pin_tcp_vz", "pin_lift", "pin_speed", "pin_friction_state")}
    out["shifted_max_abs_diff"] = {k: float(np.abs(d[k][1:] - rn[names[k]][:-1]).max())
                                   for k in ("pin_tcp_z", "pin_spring_length", "pin_spring_rate", "pin_spring_force")}
    old_delta = (d["pin_tcp_z"] - co["pin_top0"] - co["puller_rest_length"]) - d["pin_lift"]
    diff = a["delta"] - old_delta
    w = a["t"] <= WINDOW + 1e-9
    st = a["state"]
    hook_step = np.diff(a["U"])          # U(t_r) - U(t_{r-1}), r >= 1
    pin_step = np.diff(a["x"])           # x(t_r) - x(t_{r-1})
    w1 = w[1:]
    out["delta"] = dict(
        max_abs_window=float(np.abs(diff[w]).max()),
        stick=[float(diff[w & (st == 0)].min()), float(diff[w & (st == 0)].max())],
        slip=[float(diff[w & (st == 1)].min()), float(diff[w & (st == 1)].max())],
        free=[float(diff[w & (st == 2)].min()), float(diff[w & (st == 2)].max())],
        max_abs_minus_hook_step=float(np.abs(diff[1:] - hook_step)[w1].max()),
        hook_step_stick=[float(hook_step[w1 & (st[1:] == 0)].min()), float(hook_step[w1 & (st[1:] == 0)].max())],
        hook_step_slip=[float(hook_step[w1 & (st[1:] == 1)].min()), float(hook_step[w1 & (st[1:] == 1)].max())],
        max_abs_pin_step_stick=float(np.abs(pin_step[w1 & (st[1:] == 0)]).max()),
        max_abs_pin_step_slip=float(np.abs(pin_step[w1 & (st[1:] == 1)]).max()),
        # the old spring length (time level r) against the old delta (U at level r, x at r+1)
        max_abs_old_spring_minus_old_delta_slip=float(np.abs(d["pin_spring_length"] - co["puller_rest_length"]
                                                             - old_delta)[w & (st == 1)].max()),
        max_abs_old_spring_minus_old_delta_stick=float(np.abs(d["pin_spring_length"] - co["puller_rest_length"]
                                                              - old_delta)[w & (st == 0)].max()))
    return out


def report(ds, checks):
    """Print the main numbers."""
    print(f"itinerary {ds['itinerary']}, events {ds['events']}")
    print(f"slips (ms) {ds['slip_durations_ms']}, peak force {ds['peak_force']:.6f} N at t = {ds['peak_force_time']:.5f} s")
    print(json.dumps(checks, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--old", default=OLD_DATA,
                        help="old recording (data/pin.npz of pin_experiment.py) for check (f); skipped if missing")
    args = parser.parse_args()
    sim_old = run(consistent=False, verbose=False)     # as pin_experiment.py recorded it
    sim = run(consistent=True)                         # with the fix
    ds = dataset(sim)
    checks = dict(trajectory_unchanged=check_identical(sim_old, sim), a_events=check_events(ds),
                  b_spring_force=check_force(ds, sim), c_hook_height=check_hook(ds, sim["const"]),
                  d_stick_creep=check_creep(ds, sim["const"]), e_slip_friction=check_friction(ds, sim["const"]))
    if args.old and os.path.exists(args.old):
        checks["f_old_recording"] = check_old(ds, sim, sim_old, args.old)
    else:
        print("old recording not found: check (f) skipped")
    save(ds, sim, checks)
    report(ds, checks)
    if not sim["free"]:
        sys.exit("the pin did not leave the fit")


if __name__ == "__main__":
    main()
