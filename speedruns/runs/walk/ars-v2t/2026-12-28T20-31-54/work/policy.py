"""Policy trained with Augmented Random Search (ARS V2-t)."""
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
