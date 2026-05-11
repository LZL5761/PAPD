from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from nasim_envs.mdp_env import NasimPAPDEnv


class _FakeActionSpace:
    n = 4

    def get_action(self, idx: int):
        targets = [(0, 0), (1, 0), (2, 0), None]
        return SimpleNamespace(target=targets[idx])


class _FakeState:
    def host_discovered(self, target):
        return tuple(target) in {(0, 0), (2, 0)}

    def host_has_access(self, target, level):
        return False


class _BrokenNativeMaskBaseEnv:
    action_space = _FakeActionSpace()
    current_state = _FakeState()

    def get_action_mask(self):
        raise AttributeError("'Network' object has no attribute 'host_discovered'")


def test_mdp_action_mask_rebuilds_from_discovered_hosts_when_native_mask_breaks():
    env = object.__new__(NasimPAPDEnv)
    env.base_env = _BrokenNativeMaskBaseEnv()
    env.action_space = env.base_env.action_space

    mask = env.get_action_mask()

    assert mask.dtype == np.int64
    assert mask.tolist() == [1, 0, 1, 1]
