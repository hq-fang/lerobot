# Copyright 2026 The Allen Institute for Artificial Intelligence and The HuggingFace Inc. team. All rights reserved.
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

"""Train, save and run MolmoAct2 end to end on CPU with a small, randomly initialized model.

The checkpoint has every module of the released models (vision tower, connector, text model, action expert)
and is loaded through the policy's own checkpoint code, so no part of the network is replaced by a stub.
"""

# ruff: noqa: E402

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("scipy")
pytest.importorskip("peft")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
from lerobot.policies.molmoact2.molmoact2_hf_model import (
    configuration_molmoact2 as hf_configuration,
    modeling_molmoact2 as hf_modeling,
)
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

IMAGE_START, IMAGE_END, IMAGE_PATCH, ACTION_START, ACTION_END, EOS = range(50, 56)
FIRST_ACTION_TOKEN, NUM_ACTION_TOKENS = 40, 8
ACTION_DIM, MAX_ACTION_DIM, HORIZON = 3, 32, 4


@pytest.fixture(scope="module")
def checkpoint_path(tmp_path_factory):
    heads = {"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8}
    config = hf_configuration.MolmoAct2Config(
        vit_config=hf_configuration.MolmoAct2VitConfig(
            hidden_size=16,
            intermediate_size=16,
            num_hidden_layers=3,
            image_default_input_size=(28, 28),
            image_num_pos=4,
            attn_implementation="sdpa",
            **heads,
        ),
        adapter_config=hf_configuration.MolmoAct2AdapterConfig(
            vit_layers=(-1, -2),
            hidden_size=16,
            intermediate_size=16,
            text_hidden_size=32,
            attn_implementation="sdpa",
            **heads,
        ),
        text_config=hf_configuration.MolmoAct2TextConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            additional_vocab_size=8,
            qkv_bias=False,
            num_hidden_layers=2,
            intermediate_size=32,
            use_qk_norm=True,
            qk_norm_type="qwen3",
            max_position_embeddings=64,
            attn_implementation="sdpa",
        ),
        action_expert_config=hf_configuration.MolmoAct2ActionExpertConfig(
            hidden_size=16, num_layers=2, num_heads=2, ffn_multiple_of=8, timestep_embed_dim=8
        ),
        max_action_dim=MAX_ACTION_DIM,
        max_action_horizon=HORIZON,
        action_mode="both",
        image_start_token_id=IMAGE_START,
        image_end_token_id=IMAGE_END,
        image_patch_id=IMAGE_PATCH,
        action_start_token_id=ACTION_START,
        action_end_token_id=ACTION_END,
        action_token_start_id=FIRST_ACTION_TOKEN,
        num_action_tokens=NUM_ACTION_TOKENS,
        eos_token_id=EOS,
    )
    model = hf_modeling.MolmoAct2ForConditionalGeneration(config)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * parameter.shape[-1] ** -0.5)
    path = tmp_path_factory.mktemp("molmoact2")
    model.save_pretrained(path)
    return str(path)


def make_policy(checkpoint_path: str, **overrides) -> MolmoAct2Policy:
    kwargs = {
        "checkpoint_path": checkpoint_path,
        "device": "cpu",
        "dtype": torch.float32,
        "chunk_size": HORIZON,
        "n_action_steps": HORIZON,
        "num_flow_timesteps": 2,
        "train_mode_vlm": "fft",
        "llm_residual_dropout": 0.0,
        "lora_dropout": 0.0,
        "input_features": {
            f"{OBS_IMAGES}.top": PolicyFeature(FeatureType.VISUAL, (3, 28, 28)),
            OBS_STATE: PolicyFeature(FeatureType.STATE, (ACTION_DIM,)),
        },
        "output_features": {ACTION: PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))},
    }
    if overrides.get("action_mode") == "discrete":
        kwargs["inference_action_mode"] = "discrete"
    return MolmoAct2Policy(MolmoAct2Config(**(kwargs | overrides)))


def make_batch(prompt_lengths: tuple[int, ...] = (12, 9)) -> dict[str, torch.Tensor]:
    """Left-padded prompts with one 28x28 image (one pooled patch) and a discrete action span each."""
    generator = torch.Generator().manual_seed(1)
    batch_size, length = len(prompt_lengths), max(prompt_lengths)
    span = [ACTION_START, FIRST_ACTION_TOKEN + 1, FIRST_ACTION_TOKEN + 3, ACTION_END, EOS]
    input_ids = torch.zeros(batch_size, length, dtype=torch.long)
    for row, prompt_length in enumerate(prompt_lengths):
        text = torch.randint(1, 30, (prompt_length - 3 - len(span),), generator=generator).tolist()
        tokens = [IMAGE_START, IMAGE_PATCH, IMAGE_END, *text, *span]
        input_ids[row, length - prompt_length :] = torch.tensor(tokens)
    attention_mask = (input_ids != 0).long()
    labels = torch.full_like(input_ids, -100)
    labels[:, -len(span) :] = input_ids[:, -len(span) :]
    action_dim_is_pad = torch.arange(MAX_ACTION_DIM).expand(batch_size, -1) >= ACTION_DIM
    actions = torch.randn(batch_size, HORIZON, MAX_ACTION_DIM, generator=generator).clamp(-1, 1)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": (attention_mask.cumsum(-1) - 1).clamp(min=0),
        "token_type_ids": (input_ids == IMAGE_PATCH).long(),
        "pixel_values": torch.rand(batch_size, 4, 14 * 14 * 3, generator=generator) * 2 - 1,
        "image_token_pooling": torch.arange(4).expand(batch_size, -1).clone(),
        "image_grids": torch.tensor([[1, 1, 0, 0]]).expand(batch_size, -1).clone(),
        "image_num_crops": torch.ones(batch_size, dtype=torch.long),
        "labels": labels,
        ACTION: actions.masked_fill(action_dim_is_pad[:, None], 0.0),
        "action_dim_is_pad": action_dim_is_pad,
        "action_horizon_is_pad": torch.zeros(batch_size, HORIZON, dtype=torch.bool),
    }


def loss_and_gradients(policy: MolmoAct2Policy) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    policy.train()
    torch.manual_seed(2)  # flow noise and timesteps
    loss, _ = policy.forward(make_batch())
    loss.backward()
    return loss.detach(), {
        name: parameter.grad for name, parameter in policy.named_parameters() if parameter.grad is not None
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("action_mode", "train_mode_vlm"),
    [
        ("continuous", "fft"),
        ("continuous", "lora"),
        ("continuous", "freeze"),
        ("discrete", "fft"),
        ("discrete", "lora"),
        ("both", "fft"),
        ("both", "lora"),
    ],
)
def test_training_step_updates_the_trainable_parameters(checkpoint_path, action_mode, train_mode_vlm, dtype):
    policy = make_policy(checkpoint_path, action_mode=action_mode, train_mode_vlm=train_mode_vlm, dtype=dtype)
    loss, gradients = loss_and_gradients(policy)

    assert torch.isfinite(loss)
    assert all(torch.isfinite(gradient).all() for gradient in gradients.values())
    trained_groups = {
        "action_expert" if "action_expert" in name else "lora" if "lora_" in name else "vlm"
        for name in gradients
    }
    expected_groups = set() if action_mode == "discrete" else {"action_expert"}
    expected_groups |= {"fft": {"vlm"}, "lora": {"lora"}, "freeze": set()}[train_mode_vlm]
    assert trained_groups == expected_groups

    before = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
    policy.config.get_optimizer_preset().build(policy.get_optim_params()).step()
    changed = {
        name for name, parameter in policy.named_parameters() if not torch.equal(parameter, before[name])
    }
    assert changed
    assert changed <= set(gradients)


@pytest.mark.parametrize("action_mode", ["continuous", "both"])
def test_gradient_checkpointing_does_not_change_the_loss_or_gradients(checkpoint_path, action_mode):
    loss, gradients = loss_and_gradients(make_policy(checkpoint_path, action_mode=action_mode))
    checkpointed_loss, checkpointed_gradients = loss_and_gradients(
        make_policy(checkpoint_path, action_mode=action_mode, gradient_checkpointing=True)
    )

    torch.testing.assert_close(checkpointed_loss, loss)
    assert checkpointed_gradients.keys() == gradients.keys()
    for name, gradient in gradients.items():
        torch.testing.assert_close(
            checkpointed_gradients[name], gradient, msg=lambda m, name=name: f"{name}: {m}"
        )


def test_knowledge_insulation_keeps_the_flow_loss_out_of_the_vlm(checkpoint_path):
    _, gradients = loss_and_gradients(make_policy(checkpoint_path, enable_knowledge_insulation=True))

    trained = {name for name, gradient in gradients.items() if gradient.any()}
    assert trained
    assert all("action_expert" in name for name in trained)
    # The context projections see the VLM only through the detached keys and values, and still learn.
    assert any("context_k_proj" in name for name in trained)
    assert any("context_v_proj" in name for name in trained)


def test_action_chunk_does_not_depend_on_left_padding(checkpoint_path):
    policy = make_policy(checkpoint_path).eval()
    noise = torch.randn(2, HORIZON, MAX_ACTION_DIM, generator=torch.Generator().manual_seed(3))
    batch = make_batch((12, 9))
    padding = 3
    text_keys = {"input_ids", "attention_mask", "position_ids", "token_type_ids", "labels"}
    alone = {key: value[1:, padding:] if key in text_keys else value[1:] for key, value in batch.items()}

    batched_actions = policy.predict_action_chunk(batch, noise=noise)
    actions_alone = policy.predict_action_chunk(alone, noise=noise[1:])

    assert batched_actions.shape == (2, HORIZON, ACTION_DIM)
    assert not torch.allclose(batched_actions[0], batched_actions[1])
    torch.testing.assert_close(batched_actions[1:], actions_alone)


@pytest.mark.parametrize("train_mode_vlm", ["fft", "lora"])
def test_saved_policy_predicts_the_same_actions(checkpoint_path, tmp_path, train_mode_vlm):
    policy = make_policy(checkpoint_path, train_mode_vlm=train_mode_vlm)
    generator = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for parameter in policy.parameters():
            if parameter.requires_grad:
                parameter.add_(torch.randn(parameter.shape, generator=generator), alpha=0.1)
    policy.save_pretrained(tmp_path)

    # A restored policy knows its training mode and then hides discrete action tokens from the action expert;
    # use a prompt without them to compare it with the policy that was saved.
    batch = make_batch()
    batch["input_ids"][:, -5:] = 7
    noise = torch.randn(2, HORIZON, MAX_ACTION_DIM, generator=torch.Generator().manual_seed(3))
    expected, restored, base = (
        candidate.eval().predict_action_chunk(batch, noise=noise)
        for candidate in (
            policy,
            MolmoAct2Policy.from_pretrained(tmp_path),
            make_policy(checkpoint_path, train_mode_vlm=train_mode_vlm),
        )
    )
    torch.testing.assert_close(restored, expected)
    assert not torch.allclose(base, expected, atol=1e-2)
