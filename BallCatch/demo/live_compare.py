"""Live side-by-side demo: arm B (epsilon-greedy) vs arm C (Probly + UCB), seed 630001, final 150k models.

From the repository root, with the BallCatch environment set up (see README.md):

    python BallCatch/demo/live_compare.py [--speed 0.5] [--throw 3]

This coordinator opens no window itself; it starts the two viewer workers with the venv's mjpython
(required for MuJoCo viewers on macOS), fixing mjpython's libpython lookup for uv-managed Pythons.

Two MuJoCo viewer windows open side by side (left: "Random exploring (B)", right: "Probly + UCB (C)").
mjpython allows one viewer per process, so each robot runs in its own worker process with its own,
separate simulation; this process steps both in lockstep (one decision = 20 physics frames = 0.04 s
each tick) and both pace their frames to the same wall clock. Both act greedily on the mean Q,
exactly as in testing (see demo_sim.py; verify_headless.py checks the outcomes without rendering).

Options:
    --speed S    playback speed; 1 = real time, 0.5 = slow motion (default 1).
    --throw N    replay only throw N (1-6), repeatedly, until a window is closed or Ctrl+C.
    --times K    with --throw: stop after K replays (default: keep repeating).
    --pause P    seconds between throws (default 2).

Do not drag or Ctrl+click inside the windows while a throw runs: MuJoCo's mouse perturbation would
push the arm or ball and change that run.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SLOTS = {"B": "left", "C": "right"}
MARK = "@@ "


# ============================================================================ worker (one robot)


def arrange_window(slot: str, label: str) -> str:
    """Put this process's viewer window in the left or right half of the main screen (macOS only).

    The viewer has no window-position API, so this runs a small AppKit call on the main (UI) thread
    through libdispatch. Returns a short description of the result for the log.
    """
    if sys.platform != "darwin":
        return "not macOS: windows left where the OS put them"
    import ctypes
    from ctypes import c_bool, c_char_p, c_double, c_long, c_ulong, c_void_p
    import threading

    class NSRect(ctypes.Structure):
        _fields_ = [("x", c_double), ("y", c_double), ("w", c_double), ("h", c_double)]

    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    objc.objc_getClass.restype = objc.sel_registerName.restype = c_void_p
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [c_char_p]
    msg_addr = ctypes.cast(objc.objc_msgSend, c_void_p).value

    def send(restype, obj, selector, *args):
        argtypes = [
            type(a) if not isinstance(a, int | bool) else (c_bool if isinstance(a, bool) else c_long) for a in args
        ]
        fn = ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes)(msg_addr)
        return fn(obj, objc.sel_registerName(selector.encode()), *args)

    outcome: dict = {}
    finished = threading.Event()

    def on_main_thread(_ctx) -> None:
        try:
            app = send(c_void_p, objc.objc_getClass(b"NSApplication"), "sharedApplication")
            windows = send(c_void_p, app, "windows")
            n = send(c_ulong, windows, "count")
            window = None
            for i in range(n):
                w = send(c_void_p, windows, "objectAtIndex:", i)
                if send(c_bool, w, "isVisible"):
                    window = w
                    break
            if window is None:
                outcome["error"] = f"no visible window among {n}"
                return
            screen = send(c_void_p, objc.objc_getClass(b"NSScreen"), "mainScreen")
            send_rect = ctypes.CFUNCTYPE(NSRect, c_void_p, c_void_p)(msg_addr)
            vf = send_rect(screen, objc.sel_registerName(b"visibleFrame"))
            w = vf.w / 2
            h = min(vf.h, w * 0.9)
            x = vf.x + (0 if slot == "left" else w)
            y = vf.y + vf.h - h
            set_frame = ctypes.CFUNCTYPE(None, c_void_p, c_void_p, NSRect, c_bool)(msg_addr)
            set_frame(window, objc.sel_registerName(b"setFrame:display:"), NSRect(x, y, w, h), True)
            title = send(c_void_p, window, "title")
            outcome["title"] = ctypes.string_at(send(c_void_p, title, "UTF8String")).decode() if title else ""
            outcome["frame"] = (round(x), round(y), round(w), round(h))
        except Exception as exc:  # never let window cosmetics break the demo
            outcome["error"] = repr(exc)
        finally:
            finished.set()

    callback = ctypes.CFUNCTYPE(None, c_void_p)(on_main_thread)
    arrange_window.keepalive = callback  # the block may run late; keep the callback alive
    system.dispatch_async_f.argtypes = [c_void_p, c_void_p, c_void_p]
    main_queue = ctypes.addressof(c_void_p.in_dll(system, "_dispatch_main_q"))
    system.dispatch_async_f(main_queue, None, ctypes.cast(callback, c_void_p))
    if not finished.wait(3.0):
        return "timed out: arrange the windows by hand"
    if "error" in outcome:
        return f"could not place window ({outcome['error']}): arrange by hand"
    return f"window {outcome['title']!r} placed {slot}, frame {outcome['frame']}"


def worker(arm: str, speed: float) -> None:
    from demo_paths import ARMS
    from demo_sim import Robot, load_throws
    import mujoco
    import mujoco.viewer

    def reply(**msg) -> None:
        print(MARK + json.dumps(msg), flush=True)

    label = ARMS[arm]["label"]
    clock = {"t0": 0.0, "frames": 0, "last_sync": 0.0}
    viewer = None

    def on_frame() -> None:  # read-only: paces to the shared wall clock and refreshes the window
        clock["frames"] += 1
        target = clock["t0"] + clock["frames"] * robot.env.dt / speed
        now = time.time()
        if target - now > 0.0005:
            time.sleep(target - now)
            now = target
        if now - clock["last_sync"] >= 1 / 60:
            viewer.sync()
            clock["last_sync"] = now

    robot = Robot(arm, title=label, on_frame=on_frame)
    throws = load_throws()
    viewer = mujoco.viewer.launch_passive(robot.env.model, robot.env.data, show_left_ui=False, show_right_ui=False)
    with viewer.lock():
        viewer.cam.lookat[:] = (0.0, 0.0, 0.55)
        viewer.cam.distance = 2.1
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -22.0
    viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, label, ""))
    viewer.sync()
    print(f"[{arm}] {arrange_window(SLOTS[arm], label)}", file=sys.stderr, flush=True)
    reply(event="ready")

    big = mujoco.mjtFontScale.mjFONTSCALE_200
    for line in sys.stdin:
        if not viewer.is_running():
            break
        cmd = json.loads(line)
        if cmd["cmd"] == "reset":
            t = throws[cmd["throw"] - 1]
            robot.reset(t)
            clock.update(t0=cmd["t0"], frames=0, last_sync=0.0)
            viewer.set_texts(
                [
                    (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, label, ""),
                    (
                        None,
                        mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                        f"Throw {cmd['throw']}/6",
                        f"{t['physics_type']} physics",
                    ),
                ]
            )
            viewer.sync()
            reply(event="reset")
        elif cmd["cmd"] == "step":
            robot.step()
            viewer.sync()
            out = {"done": robot.done}
            if robot.done:
                out.update(robot.result())
                viewer.set_texts(
                    [
                        (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, label, ""),
                        (
                            None,
                            mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                            f"Throw {cmd['throw']}/6",
                            f"{throws[cmd['throw'] - 1]['physics_type']} physics",
                        ),
                        (big, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "CAUGHT" if out["caught"] else "MISSED", ""),
                    ]
                )
                viewer.sync()
            reply(event="stepped", **out)
        elif cmd["cmd"] == "quit":
            break
    viewer.close()


# ============================================================================ coordinator


class Worker:
    def __init__(self, exe: str, arm: str, speed: float) -> None:
        self.arm = arm
        self.proc = subprocess.Popen(
            [exe, str(Path(__file__).resolve()), "--worker", arm, "--speed", str(speed)],
            cwd=HERE,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=worker_env(),
        )

    def send(self, **cmd) -> None:
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()

    def receive(self) -> dict:
        for line in self.proc.stdout:
            if line.startswith(MARK):
                return json.loads(line[len(MARK) :])
        raise WindowClosed(self.arm)

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send(cmd="quit")
                self.proc.wait(3)
            except Exception:
                self.proc.kill()


class WindowClosed(Exception):
    pass


def worker_env() -> dict:
    """Environment for the mjpython workers.

    With a uv-managed Python the venv's ``python`` is a symlink, so mjpython resolves libpython's
    ``@executable_path/../lib`` against ``.venv/bin`` and fails. Add the real library directory to
    ``DYLD_FALLBACK_LIBRARY_PATH`` (keeping dyld's defaults, which an explicit value would drop).
    """
    env = os.environ.copy()
    libdir = sysconfig.get_config_var("LIBDIR")
    if sys.platform == "darwin" and libdir:
        old = env.get("DYLD_FALLBACK_LIBRARY_PATH") or "/usr/local/lib:/usr/lib"
        env["DYLD_FALLBACK_LIBRARY_PATH"] = f"{libdir}:{old}"
    return env


def find_mjpython() -> str:
    if sys.platform != "darwin":
        return sys.executable
    for candidate in (Path(sys.executable).with_name("mjpython"), shutil.which("mjpython")):
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise SystemExit("mjpython not found next to this Python; run this script with the BallCatch venv's python")


def coordinate(args: argparse.Namespace) -> None:
    from demo_sim import expected_outcomes, load_throws

    throws = load_throws()
    expected = {arm: expected_outcomes(arm) for arm in SLOTS}
    if args.throw:
        order = itertools.repeat(args.throw, args.times) if args.times else itertools.repeat(args.throw)
    else:
        order = range(1, 7)

    exe = find_mjpython()
    workers = {arm: Worker(exe, arm, args.speed) for arm in SLOTS}
    word = {True: "caught", False: "missed"}
    try:
        for w in workers.values():
            if w.receive()["event"] != "ready":
                raise RuntimeError("worker did not start")
        print(
            f"Speed {args.speed}x. Left: Random exploring (B). Right: Probly + UCB (C). Close a window or Ctrl+C to stop.\n"
        )
        first = True
        for n in order:
            if not first:
                time.sleep(args.pause)
            first = False
            t = throws[n - 1]
            t0 = time.time() + 0.5  # common wall-clock start for both simulations
            for w in workers.values():
                w.send(cmd="reset", throw=n, t0=t0)
            for w in workers.values():
                w.receive()
            results: dict[str, dict] = {}
            while len(results) < len(workers):  # lockstep: one decision per robot per tick
                live = [w for w in workers.values() if w.arm not in results]
                for w in live:
                    w.send(cmd="step", throw=n)
                for w in live:
                    msg = w.receive()
                    if msg["done"]:
                        results[w.arm] = msg
            phys = t["physics_type"] + (f" ({t['physics_group']})" if t["physics_group"] != t["physics_type"] else "")
            cells = []
            for arm in SLOTS:
                r, ref = results[arm], expected[arm][t["scenario"]]
                same = r["caught"] == ref["caught"] and r["steps"] == ref["steps"]
                cells.append(
                    f"{arm}: {word[r['caught']]:<6}"
                    + ("" if same else f" (!= expected: {word[ref['caught']]}, {ref['steps']} steps)")
                )
            print(f"Throw {n}  [{phys} physics, {t['kind']}]   " + "   ".join(cells), flush=True)
        time.sleep(args.pause)
    except (WindowClosed, BrokenPipeError):
        print("A viewer window was closed; stopping.")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        for w in workers.values():
            w.stop()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--throw", type=int, choices=range(1, 7), metavar="N")
    p.add_argument("--times", type=int, default=0)
    p.add_argument("--pause", type=float, default=2.0)
    p.add_argument("--worker", choices=tuple(SLOTS), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.speed <= 0:
        p.error("--speed must be positive")
    if a.worker:
        worker(a.worker, a.speed)
    else:
        coordinate(a)


if __name__ == "__main__":
    main()
