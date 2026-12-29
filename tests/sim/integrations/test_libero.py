# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LIBERO integration observations."""

from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.utils import preprocess_observation
from lerobot.processor.env_processor import LiberoProcessorStep
from lerobot.sim import SimSettings
from tests.utils import import_without_simulator, resolve_without_simulator


def test_libero_numpy_adapter_parity(monkeypatch):
    canonical_observation = import_without_simulator("libero", monkeypatch).canonical_observation

    native = {
        "pixels": {"camera1": np.arange(6 * 7 * 3, dtype=np.uint8).reshape(6, 7, 3)},
        "robot_state": {
            "eef": {"pos": np.array([1, 2, 3], np.float32), "quat": np.array([0, 0, 0.6, 0.8], np.float32)},
            "gripper": {"qpos": np.array([0.1, 0.2], np.float32)},
        },
    }

    def batch(value):
        return {k: batch(v) for k, v in value.items()} if isinstance(value, dict) else value[None]

    expected = LiberoProcessorStep().observation(preprocess_observation(batch(native)))
    actual = canonical_observation(native)
    np.testing.assert_allclose(
        actual["observation.state"], expected["observation.state"][0].numpy(), atol=1e-6
    )
    np.testing.assert_array_equal(
        actual["observation.images.camera1"],
        (expected["observation.images.camera1"][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8),
    )


def test_libero_declares_the_control_mode_it_runs(monkeypatch):
    relative = resolve_without_simulator(
        SimSettings(**LiberoEnvConfig(task="libero_spatial").sim_settings()), monkeypatch, "libero_spatial"
    )
    assert (relative.control_mode, relative.semantics) == ("delta", "libero-delta-v1")
    assert relative.action_names[0] == "eef.delta.x"
    # LIBERO's absolute mode commands end-effector poses, not deltas.
    absolute = resolve_without_simulator(
        SimSettings(**LiberoEnvConfig(task="libero_spatial", control_mode="absolute").sim_settings()),
        monkeypatch,
        "libero_spatial",
    )
    assert (absolute.control_mode, absolute.semantics) == ("eef_pose", "libero-eef-pose-v1")
    assert absolute.action_names[0] == "eef.x"


@pytest.mark.parametrize(
    ("config", "expected"), [({}, 10), ({"num_steps_wait": 50}, 50), ({"num_steps_wait": 0}, 0)]
)
def test_libero_reset_waits_the_configured_number_of_steps(monkeypatch, config, expected):
    libero = import_without_simulator("libero", monkeypatch)
    monkeypatch.setattr(libero, "get_libero_path", lambda name: name)
    monkeypatch.setattr(libero.LiberoEnv, "_format_raw_obs", lambda self, raw_obs: raw_obs)
    settings = LiberoEnvConfig(init_states=False, **config).sim_settings()["kwargs"]
    task = SimpleNamespace(name="task", language="do it", problem_folder="folder", bddl_file="task.bddl")
    (make_env,) = libero._make_env_fns(
        suite=SimpleNamespace(get_task=lambda task_id: task),
        suite_name="libero_10",
        task_id=0,
        n_envs=1,
        camera_names=["agentview_image"],
        episode_length=None,
        init_states=settings["init_states"],
        gym_kwargs=settings["gym_kwargs"],
        control_mode=settings["control_mode"],
    )
    actions = []

    def step(action):
        actions.append(action)
        return {"steps": len(actions)}, 0.0, False, {}

    env = make_env()
    env._env = SimpleNamespace(
        seed=lambda seed: None, reset=lambda: {"steps": 0}, step=step, robots=[], close=lambda: None
    )
    observation, _ = env.reset(seed=0)

    assert observation == {"steps": expected}
    assert actions == [libero.get_libero_dummy_action()] * expected
