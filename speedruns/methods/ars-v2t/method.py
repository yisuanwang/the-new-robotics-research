"""General Augmented Random Search (ARS V2-t, Mania et al. 2018) with:
  - Universal Box / GoalEnv-Dict / String-Goal observation encoding
  - Online Welford observation normalization
  - Automatic survival-bonus shift and sparse-reward detection from zero-action probes
  - Fixed random nonlinear feature augmentation when obs_dim < 24 (expressive for
    low-dimensional kinematic tasks without bloating high-dimensional control)

Zero LLM calls, pure CPU NumPy, completely task-agnostic: runs unchanged on any
Gymnasium / Gymnasium-Robotics continuous-control task (including hidden tasks).
"""
import json
import multiprocessing as mp
import os
import time

import numpy as np

from speedruns.common import episode_success

META = {"tags": ["train", "human-written"], "llms": []}


# ---------------------------------------------------------------------------
# Universal observation encoder (Box arrays, GoalEnv dicts, string-tuple goals)
# ---------------------------------------------------------------------------

def infer_obs_spec(task, env):
    """Inspect design resets to build a deterministic, general observation spec."""
    obs, _ = env.reset(seed=task.DESIGN_SEEDS[0])
    if not isinstance(obs, dict):
        arr = np.asarray(obs, dtype=np.float64).ravel()
        return {"kind": "array", "dim": int(arr.size)}

    num_keys = []
    str_keys = {}
    has_goal_delta = False

    for k in sorted(obs.keys()):
        v = obs[k]
        if isinstance(v, (tuple, list)) and len(v) > 0 and isinstance(v[0], str):
            if hasattr(task, "CHORES"):
                vocab = sorted(str(c) for c in task.CHORES)
            else:
                seen = set(str(x) for x in v)
                for s in task.DESIGN_SEEDS[1:15]:
                    o2, _ = env.reset(seed=s)
                    seen.update(str(x) for x in o2[k])
                vocab = sorted(seen)
            str_keys[k] = vocab
        else:
            arr = np.asarray(v, dtype=np.float64).ravel()
            num_keys.append((k, int(arr.size)))

    key_dims = dict(num_keys)
    if (
        "achieved_goal" in key_dims
        and "desired_goal" in key_dims
        and key_dims["achieved_goal"] == key_dims["desired_goal"]
    ):
        has_goal_delta = True

    dim = (
        sum(d for _, d in num_keys)
        + (key_dims["achieved_goal"] if has_goal_delta else 0)
        + sum(len(v) for v in str_keys.values())
    )
    return {
        "kind": "dict",
        "num_keys": [k for k, _ in num_keys],
        "has_goal_delta": has_goal_delta,
        "str_keys": str_keys,
        "dim": int(dim),
    }


def encode_obs(obs, spec):
    """Deterministically flatten any supported observation to a 1D float64 vector."""
    if spec["kind"] == "array":
        return np.asarray(obs, dtype=np.float64).ravel()
    parts = [np.asarray(obs[k], dtype=np.float64).ravel() for k in spec["num_keys"]]
    if spec["has_goal_delta"]:
        ag = np.asarray(obs["achieved_goal"], dtype=np.float64).ravel()
        dg = np.asarray(obs["desired_goal"], dtype=np.float64).ravel()
        parts.append(dg - ag)
    for k, vocab in spec["str_keys"].items():
        active = set(obs[k])
        parts.append(np.array([1.0 if tok in active else 0.0 for tok in vocab], dtype=np.float64))
    return np.concatenate(parts)


# ---------------------------------------------------------------------------
# Worker rollout helpers (fork workers over Pipe — never pickles functions)
# ---------------------------------------------------------------------------

_WORKER = {}


def _init_worker(task_name, spec, lo, hi, has_progress, has_goal_delta, r_shift, is_sparse, rf_w, rf_b):
    from speedruns.common import load_task

    task = load_task(task_name)
    env = task.make_env()
    _WORKER["task"] = task
    _WORKER["env"] = env
    _WORKER["spec"] = spec
    _WORKER["lo"] = lo
    _WORKER["hi"] = hi
    _WORKER["mid"] = 0.5 * (lo + hi)
    _WORKER["half"] = 0.5 * (hi - lo)
    _WORKER["has_progress"] = has_progress
    _WORKER["has_goal_delta"] = has_goal_delta
    _WORKER["r_shift"] = r_shift
    _WORKER["is_sparse"] = is_sparse
    _WORKER["rf_w"] = rf_w
    _WORKER["rf_b"] = rf_b


def _featurize(xn, rf_w, rf_b):
    if rf_w.shape[0] == 0:
        return xn
    return np.concatenate([xn, np.tanh(rf_w @ xn + rf_b)])


def _eval_theta_on_seeds(theta, mean, inv_std, seeds, collect_stats=False, use_shift=True):
    task = _WORKER["task"]
    env = _WORKER["env"]
    spec = _WORKER["spec"]
    lo = _WORKER["lo"]
    hi = _WORKER["hi"]
    mid = _WORKER["mid"]
    half = _WORKER["half"]
    has_progress = _WORKER["has_progress"]
    has_goal_delta = _WORKER["has_goal_delta"]
    r_shift = _WORKER["r_shift"] if use_shift else 0.0
    is_sparse = _WORKER["is_sparse"]
    rf_w = _WORKER["rf_w"]
    rf_b = _WORKER["rf_b"]

    W = theta[:, :-1]
    b = theta[:, -1]

    fit_sum = 0.0
    succ_sum = 0.0
    prog_sum = 0.0
    ret_sum = 0.0

    obs_count = 0
    obs_sum = np.zeros_like(mean) if collect_stats else None
    obs_sq = np.zeros_like(mean) if collect_stats else None

    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        ep_r = 0.0
        ep_r_shifted = 0.0
        done = False
        while not done:
            x = encode_obs(obs, spec)
            if collect_stats:
                obs_count += 1
                obs_sum += x
                obs_sq += x * x
            xn = np.clip((x - mean) * inv_std, -10.0, 10.0)
            feat = _featurize(xn, rf_w, rf_b)
            a = np.clip(mid + half * (W @ feat + b), lo, hi)
            obs, r, term, trunc, _ = env.step(a)
            rf = float(r)
            ep_r += rf
            ep_r_shifted += rf - r_shift
            done = bool(term or trunc)

        succ = 1.0 if episode_success(task, env, obs) else 0.0
        prog = float(task.episode_progress(env, obs)) if has_progress else 0.0

        if is_sparse:
            # Sparse-reward environments (e.g. GoalEnvs with -1/0 step rewards):
            # use task progress + continuous goal-distance shaping + success bonus
            goal_term = 0.0
            if has_goal_delta and isinstance(obs, dict):
                ag = np.asarray(obs["achieved_goal"], dtype=np.float64).ravel()
                dg = np.asarray(obs["desired_goal"], dtype=np.float64).ravel()
                goal_term = -float(np.linalg.norm(dg - ag))
            fit = 10.0 * prog + 5.0 * succ + goal_term + 0.05 * ep_r
        else:
            # Dense-reward environments: exact Mania et al. (2018) shifted return
            fit = ep_r_shifted + 2.0 * succ

        fit_sum += fit
        succ_sum += succ
        prog_sum += prog
        ret_sum += ep_r

    n = max(len(seeds), 1)
    stats = (obs_count, obs_sum, obs_sq) if collect_stats else None
    return fit_sum / n, succ_sum / n, prog_sum / n, ret_sum / n, stats


def _eval_pair_job(args):
    idx, theta, delta, mean, inv_std, seeds = args
    f_pos, _, _, _, st_pos = _eval_theta_on_seeds(
        theta + delta, mean, inv_std, seeds, collect_stats=True, use_shift=True
    )
    f_neg, _, _, _, st_neg = _eval_theta_on_seeds(
        theta - delta, mean, inv_std, seeds, collect_stats=True, use_shift=True
    )
    cnt = st_pos[0] + st_neg[0]
    s1 = st_pos[1] + st_neg[1]
    s2 = st_pos[2] + st_neg[2]
    return idx, f_pos, f_neg, (cnt, s1, s2)


def _eval_val_job(args):
    theta, mean, inv_std, seeds = args
    f, s, p, r, _ = _eval_theta_on_seeds(
        theta, mean, inv_std, seeds, collect_stats=False, use_shift=False
    )
    return f, s, p, r


def _worker_loop(conn, initargs):
    _init_worker(*initargs)
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                break
            kind, payload = msg
            if kind == "pair":
                conn.send(_eval_pair_job(payload))
            elif kind == "val":
                conn.send(_eval_val_job(payload))
    finally:
        env = _WORKER.get("env")
        if env is not None:
            env.close()
        conn.close()


class _ForkWorkerPool:
    """Minimal fork-based worker pool that never pickles function objects
    (rerun.py loads method.py via importlib without inserting it into sys.modules)."""

    def __init__(self, n_workers, initargs):
        self._procs = []
        self._conns = []
        if n_workers > 1 and "fork" in mp.get_all_start_methods():
            ctx = mp.get_context("fork")
            for _ in range(n_workers):
                parent_conn, child_conn = ctx.Pipe()
                p = ctx.Process(target=_worker_loop, args=(child_conn, initargs), daemon=True)
                p.start()
                child_conn.close()
                self._procs.append(p)
                self._conns.append(parent_conn)
        else:
            _init_worker(*initargs)

    def map_jobs(self, kind, jobs):
        if not self._conns:
            fn = _eval_pair_job if kind == "pair" else _eval_val_job
            return [fn(j) for j in jobs]
        results = [None] * len(jobs)
        n = len(self._conns)
        for start in range(0, len(jobs), n):
            batch = jobs[start : start + n]
            for j, job in enumerate(batch):
                self._conns[j].send((kind, job))
            for j in range(len(batch)):
                results[start + j] = self._conns[j].recv()
        return results

    def close(self):
        for c in self._conns:
            try:
                c.send(None)
                c.close()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
        if not self._conns and "env" in _WORKER:
            _WORKER["env"].close()
            _WORKER.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# Policy writer (pure NumPy, <0.02 ms/action, zero external dependencies)
# ---------------------------------------------------------------------------

POLICY_TEMPLATE = '''"""Policy trained with Augmented Random Search (ARS V2-t)."""
import json
import os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = np.load(os.path.join(_HERE, "weights.npz"))
_W = _DATA["W"]
_B = _DATA["b"]
_MEAN = _DATA["mean"]
_INV_STD = _DATA["inv_std"]
_LO = _DATA["lo"]
_HI = _DATA["hi"]
_MID = 0.5 * (_LO + _HI)
_HALF = 0.5 * (_HI - _LO)
_RF_W = _DATA["rf_w"]
_RF_B = _DATA["rf_b"]
_SPEC = json.loads(str(_DATA["spec_json"]))


def _encode(obs):
    if _SPEC["kind"] == "array":
        return np.asarray(obs, dtype=np.float64).ravel()
    parts = [np.asarray(obs[k], dtype=np.float64).ravel() for k in _SPEC["num_keys"]]
    if _SPEC["has_goal_delta"]:
        ag = np.asarray(obs["achieved_goal"], dtype=np.float64).ravel()
        dg = np.asarray(obs["desired_goal"], dtype=np.float64).ravel()
        parts.append(dg - ag)
    for k, vocab in _SPEC["str_keys"].items():
        active = set(obs[k])
        parts.append(np.array([1.0 if tok in active else 0.0 for tok in vocab], dtype=np.float64))
    return np.concatenate(parts)


def act(obs):
    x = _encode(obs)
    xn = np.clip((x - _MEAN) * _INV_STD, -10.0, 10.0)
    feat = np.concatenate([xn, np.tanh(_RF_W @ xn + _RF_B)]) if _RF_W.shape[0] > 0 else xn
    return np.clip(_MID + _HALF * (_W @ feat + _B), _LO, _HI)
'''


def _save_policy(workdir, theta, mean, inv_std, lo, hi, rf_w, rf_b, spec):
    W = theta[:, :-1].astype(np.float64)
    b = theta[:, -1].astype(np.float64)
    np.savez(
        os.path.join(workdir, "weights.npz"),
        W=W,
        b=b,
        mean=mean.astype(np.float64),
        inv_std=inv_std.astype(np.float64),
        lo=lo.astype(np.float64),
        hi=hi.astype(np.float64),
        rf_w=rf_w.astype(np.float64),
        rf_b=rf_b.astype(np.float64),
        spec_json=np.array(json.dumps(spec)),
    )
    with open(os.path.join(workdir, "policy.py"), "w") as f:
        f.write(POLICY_TEMPLATE)


# ---------------------------------------------------------------------------
# Main method entry point
# ---------------------------------------------------------------------------

def run(task, workdir, llm, time_budget_s=110.0):
    t_start = time.perf_counter()
    env = task.make_env()
    spec = infer_obs_spec(task, env)
    obs_dim = spec["dim"]
    act_dim = int(env.action_space.shape[0])
    lo = np.asarray(env.action_space.low, dtype=np.float64).ravel()
    hi = np.asarray(env.action_space.high, dtype=np.float64).ravel()
    has_progress = hasattr(task, "episode_progress")
    has_goal_delta = bool(spec.get("has_goal_delta", False))

    # Probe 3 zero-action episodes on design seeds to measure:
    #   (1) episode wall time (sizes batch),
    #   (2) median step reward (automatic survival-bonus shift),
    #   (3) step-reward variance (automatic sparse-reward detection).
    probe_rewards = []
    t0 = time.perf_counter()
    zero_a = np.zeros(act_dim, dtype=np.float64)
    for ps in task.DESIGN_SEEDS[:3]:
        env.reset(seed=int(ps))
        for _ in range(250):
            _, r, term, trunc, _ = env.step(zero_a)
            probe_rewards.append(float(r))
            if term or trunc:
                break
    probe_s = max((time.perf_counter() - t0) / 3.0, 1e-4)
    env.close()

    r_arr = np.asarray(probe_rewards, dtype=np.float64)
    r_med = float(np.median(r_arr)) if r_arr.size else 0.0
    r_std = float(np.std(r_arr)) if r_arr.size else 0.0
    # Sparse reward iff step rewards are nearly constant and non-positive (e.g. -1/0 GoalEnvs)
    is_sparse = (r_std < 1e-5) and (r_med <= 0.0) and (has_progress or has_goal_delta)
    # Survival-bonus shift: Mania et al. (2018) subtracts constant positive alive bonus
    r_shift = float(round(r_med, 2)) if (not is_sparse and r_med > 0.5) else 0.0

    # Fixed random nonlinear features ONLY for compact low-dim tasks (obs_dim <= 10)
    # where linear policies cannot represent bilinear kinematics (e.g. cos(q)*dx).
    rng = np.random.default_rng(0)
    rf_dim = 20 if obs_dim <= 10 else 0
    if rf_dim > 0:
        rf_w = rng.standard_normal((rf_dim, obs_dim)) * (0.8 / np.sqrt(obs_dim))
        rf_b = rng.uniform(-0.5, 0.5, size=(rf_dim,))
    else:
        rf_w = np.zeros((0, obs_dim), dtype=np.float64)
        rf_b = np.zeros((0,), dtype=np.float64)
    feat_dim = obs_dim + rf_dim

    # Strictly use DESIGN_SEEDS only (never EVAL_SEEDS)
    train_seeds = list(task.DESIGN_SEEDS[:850])
    val_seeds = list(task.DESIGN_SEEDS[850:882])  # 32 held-out design seeds

    n_params = act_dim * (feat_dim + 1)
    if n_params <= 100:
        n_dirs, top_b = 16, 8
        noise_std, step_size = 0.03, 0.025
    elif n_params <= 300:
        n_dirs, top_b = 32, 16
        noise_std, step_size = 0.025, 0.02
    else:
        n_dirs, top_b = 32, 16
        noise_std, step_size = 0.03, 0.02

    seeds_per_dir = 2 if probe_s < 0.02 else 1

    theta = np.zeros((act_dim, feat_dim + 1), dtype=np.float64)

    obs_n = 0
    obs_mean = np.zeros(obs_dim, dtype=np.float64)
    obs_m2 = np.zeros(obs_dim, dtype=np.float64)

    def current_inv_std():
        if obs_n < 2:
            return np.ones(obs_dim, dtype=np.float64)
        std = np.sqrt(np.maximum(obs_m2 / obs_n, 1e-4))
        return np.where(std > 1e-2, 1.0 / std, 1.0)

    def merge_stats(cnt, s1, s2):
        nonlocal obs_n, obs_mean, obs_m2
        if cnt <= 0:
            return
        b_mean = s1 / cnt
        b_m2 = np.maximum(s2 - cnt * (b_mean ** 2), 0.0)
        if obs_n == 0:
            obs_n = cnt
            obs_mean = b_mean
            obs_m2 = b_m2
        else:
            tot = obs_n + cnt
            diff = b_mean - obs_mean
            obs_mean = obs_mean + diff * (cnt / tot)
            obs_m2 = obs_m2 + b_m2 + (diff ** 2) * (obs_n * cnt / tot)
            obs_n = tot

    n_workers = min(8, os.cpu_count() or 1, n_dirs)
    initargs = (task.NAME, spec, lo, hi, has_progress, has_goal_delta, r_shift, is_sparse, rf_w, rf_b)

    with _ForkWorkerPool(n_workers, initargs) as pool:
        val_chunks = [val_seeds[i::n_workers] for i in range(n_workers)]
        sizes = [len(ch) for ch in val_chunks if ch]
        tot_v = sum(sizes)

        def run_val(cur_theta, cur_mean, cur_inv_std):
            vres = pool.map_jobs(
                "val", [(cur_theta, cur_mean, cur_inv_std, ch) for ch in val_chunks if ch]
            )
            vf = sum(r[0] * n for r, n in zip(vres, sizes)) / tot_v
            vs = sum(r[1] * n for r, n in zip(vres, sizes)) / tot_v
            vp = sum(r[2] * n for r, n in zip(vres, sizes)) / tot_v
            vr = sum(r[3] * n for r, n in zip(vres, sizes)) / tot_v
            return (vs, vp, vr, vf)

        inv_std = current_inv_std()
        best_key = run_val(theta, obs_mean, inv_std)
        best_snapshot = (theta.copy(), obs_mean.copy(), inv_std.copy())

        it = 0
        seed_cursor = 0
        val_every = 5
        while time.perf_counter() - t_start < time_budget_s:
            it += 1
            inv_std = current_inv_std()
            deltas = rng.standard_normal((n_dirs, act_dim, feat_dim + 1))

            jobs = []
            for i in range(n_dirs):
                s_batch = [
                    int(train_seeds[(seed_cursor + j) % len(train_seeds)])
                    for j in range(seeds_per_dir)
                ]
                seed_cursor += seeds_per_dir
                jobs.append((i, theta, noise_std * deltas[i], obs_mean, inv_std, s_batch))

            results = pool.map_jobs("pair", jobs)

            f_pos = np.empty(n_dirs, dtype=np.float64)
            f_neg = np.empty(n_dirs, dtype=np.float64)
            for idx, fp, fn, st in results:
                f_pos[idx] = fp
                f_neg[idx] = fn
                merge_stats(*st)

            # ARS V2-t update (Mania et al. 2018): select top_b directions by max(f+, f-)
            scores = np.maximum(f_pos, f_neg)
            order = np.argsort(scores)[::-1][:top_b]
            top_rewards = np.concatenate([f_pos[order], f_neg[order]])
            sigma_r = float(np.std(top_rewards))
            if sigma_r > 1e-8:
                diffs = f_pos[order] - f_neg[order]
                grad = np.tensordot(diffs, deltas[order], axes=(0, 0))
                theta = theta + (step_size / (top_b * sigma_r)) * grad

            if it % val_every == 0 or (time.perf_counter() - t_start >= time_budget_s):
                inv_std = current_inv_std()
                key = run_val(theta, obs_mean, inv_std)
                if key > best_key:
                    best_key = key
                    best_snapshot = (theta.copy(), obs_mean.copy(), inv_std.copy())
                if key[0] >= 1.0 and it >= 10:
                    break

    best_theta, best_mean, best_inv_std = best_snapshot
    _save_policy(workdir, best_theta, best_mean, best_inv_std, lo, hi, rf_w, rf_b, spec)
