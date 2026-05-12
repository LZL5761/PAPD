import numpy as np

from nasim_envs.pomdp_env import (
    build_semantic_host_knowledge,
    format_semantic_observation,
)


class DummyState:
    def host_discovered(self, addr):
        return addr in {(1, 0), (3, 1)}

    def host_reachable(self, addr):
        return addr in {(1, 0), (3, 1)}

    def host_compromised(self, addr):
        return addr == (3, 1)

    def host_has_access(self, addr, level):
        return addr == (3, 1) and level == 2


def test_build_semantic_host_knowledge_uses_only_discovered_hosts():
    address_space = [(1, 0), (2, 0), (3, 1)]

    knowledge = build_semantic_host_knowledge(
        address_space=address_space,
        state=DummyState(),
    )

    assert knowledge["host_count"] == 3
    assert knowledge["discovered_hosts"] == {(1, 0), (3, 1)}
    assert knowledge["host_records"][(2, 0)]["discovered"] == 0.0
    assert knowledge["host_records"][(3, 1)]["compromised"] == 1.0
    assert knowledge["host_records"][(3, 1)]["root_access"] == 1.0


def test_format_semantic_observation_preserves_target_dim_and_global_summary():
    knowledge = {
        "host_count": 3,
        "host_records": {
            (1, 0): {
                "discovered": 1.0,
                "reachable": 1.0,
                "compromised": 0.0,
                "root_access": 0.0,
            },
            (2, 0): {
                "discovered": 0.0,
                "reachable": 0.0,
                "compromised": 0.0,
                "root_access": 0.0,
            },
            (3, 1): {
                "discovered": 1.0,
                "reachable": 1.0,
                "compromised": 1.0,
                "root_access": 1.0,
            },
        },
        "discovered_ratio": 2.0 / 3.0,
        "reachable_ratio": 2.0 / 3.0,
        "compromised_ratio": 1.0 / 3.0,
        "root_ratio": 1.0 / 3.0,
    }

    obs = format_semantic_observation(
        knowledge=knowledge,
        rows=4,
        feat_dim=4,
        target_obs_dim=16,
        mask_version="state_hidden_v3",
        ordered_addresses=[(1, 0), (2, 0), (3, 1)],
    )

    assert obs.shape == (16,)
    matrix = obs.reshape(4, 4)
    assert matrix[0, 0] == 1.0
    assert matrix[1, 0] == 0.0
    assert matrix[2, 2] == 1.0
    assert matrix[3, 0] == knowledge["discovered_ratio"]


def test_semantic_observation_marks_undiscovered_hosts_as_zeroed():
    class SingleDiscoveredState:
        def host_discovered(self, addr):
            return addr == (1, 0)

        def host_reachable(self, addr):
            return addr == (1, 0)

        def host_compromised(self, addr):
            return False

        def host_has_access(self, addr, level):
            return False

    addresses = [(1, 0), (2, 0)]
    knowledge = build_semantic_host_knowledge(
        address_space=addresses,
        state=SingleDiscoveredState(),
    )
    obs = format_semantic_observation(
        knowledge=knowledge,
        rows=3,
        feat_dim=4,
        target_obs_dim=12,
        mask_version="state_hidden_v3",
        ordered_addresses=addresses,
    )

    matrix = obs.reshape(3, 4)
    assert np.allclose(matrix[1], 0.0)


def test_state_hidden_v4_uses_coarse_access_and_unknown_summary():
    knowledge = {
        "host_count": 3,
        "host_records": {
            (1, 0): {
                "discovered": 1.0,
                "reachable": 1.0,
                "compromised": 0.0,
                "root_access": 0.0,
            },
            (2, 0): {
                "discovered": 0.0,
                "reachable": 0.0,
                "compromised": 0.0,
                "root_access": 0.0,
            },
            (3, 1): {
                "discovered": 1.0,
                "reachable": 1.0,
                "compromised": 1.0,
                "root_access": 1.0,
            },
        },
        "discovered_ratio": 2.0 / 3.0,
        "reachable_ratio": 2.0 / 3.0,
        "compromised_ratio": 1.0 / 3.0,
        "root_ratio": 1.0 / 3.0,
    }

    obs = format_semantic_observation(
        knowledge=knowledge,
        rows=4,
        feat_dim=4,
        target_obs_dim=16,
        mask_version="state_hidden_v4",
        ordered_addresses=[(1, 0), (2, 0), (3, 1)],
    )

    matrix = obs.reshape(4, 4)
    assert np.allclose(matrix[1], 0.0)
    assert matrix[2, 2] == 1.0
    assert matrix[2, 3] < 1.0
    assert matrix[3, 3] == 1.0 / 3.0
