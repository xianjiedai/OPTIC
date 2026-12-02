"""Focused tests for controlled object/location mode conditioning."""

from types import MethodType
from unittest.mock import patch

import pytest
import torch
from torch import nn

from icrt.models.policy.icrt import ICRT
from icrt.util.args import PolicyConfig, SharedConfig
from icrt.util.model_constructor import policy_constructor


class _StopAfterPreprocessing(RuntimeError):
    """Sentinel used to inspect the arguments passed by public forwards."""


def _minimal_icrt(mode_conditioning: str, latent_dim: int = 3) -> ICRT:
    """Create only the part of ICRT needed to test mode conditioning."""
    model = ICRT.__new__(ICRT)
    nn.Module.__init__(model)
    model.latent_dim = latent_dim
    model._configure_mode_conditioning(mode_conditioning, num_modes=2)
    return model


class _ZeroVisionEncoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length, num_cameras = observation.shape[:3]
        return observation.new_zeros(
            batch_size, seq_length, num_cameras, 1, self.latent_dim
        )


class _ZeroAttentionPool(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim

    def forward_visual(self, observation: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length = observation.shape[:2]
        return observation.new_zeros(batch_size, seq_length, 1, self.latent_dim)


class _ZeroActionEncoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return action.new_zeros(*action.shape[:2], self.latent_dim)


class _DeterministicVisionEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoded_image_counts: list[int] = []

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        leading_shape = observation.shape[:-3]
        flattened = observation.reshape(-1, *observation.shape[-3:])
        self.encoded_image_counts.append(int(flattened.shape[0]))
        mean_token = flattened.mean(dim=(-2, -1))
        corner_token = flattened[:, :, 0, 0]
        features = torch.stack([mean_token, corner_token], dim=1)
        return features.view(*leading_shape, 2, 3)


class _TrainableMeanAttentionPool(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.75))

    def forward_visual(self, observation: torch.Tensor) -> torch.Tensor:
        return observation.mean(dim=-2, keepdim=True) * self.scale


class _TrainableActionEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(8, 3, bias=False)

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return self.projection(action)


def _minimal_preprocessing_icrt(latent_dim: int = 3) -> ICRT:
    model = _minimal_icrt("learned", latent_dim)
    model.remove_proprio = True
    model.vision_encoder = _ZeroVisionEncoder(latent_dim)
    model.icrt_vision_norm = nn.Identity()
    model.camera_pos_emb = False
    model.separate_camera_adapter = False
    model.icrt_attn_pooling = _ZeroAttentionPool(latent_dim)
    model.icrt_action_encoder = _ZeroActionEncoder(latent_dim)
    model.modality_pos_emb = False
    return model


def _deduplication_preprocessing_icrt() -> ICRT:
    model = _minimal_icrt("learned", latent_dim=3)
    model.remove_proprio = True
    model.vision_encoder = _DeterministicVisionEncoder()
    model.vision_encoder.eval()
    model.vision_finetune = False
    model.icrt_vision_norm = nn.LayerNorm(3)
    model.camera_pos_emb = False
    model.separate_camera_adapter = False
    model.icrt_attn_pooling = _TrainableMeanAttentionPool()
    model.icrt_action_encoder = _TrainableActionEncoder()
    model.modality_pos_emb = False
    return model


def test_none_mode_is_an_exact_noop_without_checkpoint_parameters() -> None:
    model = _minimal_icrt("none")
    state = torch.randn(2, 4, 1, 3)

    # Disabled conditioning deliberately ignores the mode metadata, preserving the
    # upstream ICRT forward and state-dict contracts.
    result = model._apply_mode_conditioning(
        state,
        mode_id=torch.tensor([[99.0]]),
        mode_mask="unused-without-conditioning",
        require_mode_id=True,
    )

    assert result is state
    assert not hasattr(model, "icrt_mode_embedding")
    assert "icrt_mode_embedding.weight" not in dict(model.named_parameters())


def test_learned_embedding_is_included_in_pretrain_parameters() -> None:
    model = _minimal_icrt("learned", latent_dim=5)

    assert model.icrt_mode_embedding.num_embeddings == 2
    assert model.icrt_mode_embedding.embedding_dim == 5
    assert torch.max(torch.abs(model.icrt_mode_embedding.weight)).item() < 0.2
    assert (
        model.get_trainable_params("pretrain")["icrt_mode_embedding.weight"]
        is model.icrt_mode_embedding.weight
    )

    model.icrt_mode_embedding.weight.data = model.icrt_mode_embedding.weight.data.half()
    model.set_default_trainability("pretrain")
    assert model.icrt_mode_embedding.weight.requires_grad
    assert model.icrt_mode_embedding.weight.dtype == torch.float32


def test_preprocessing_adds_mode_only_to_masked_state_tokens_without_changing_length() -> (
    None
):
    model = _minimal_preprocessing_icrt(latent_dim=3)
    with torch.no_grad():
        model.icrt_mode_embedding.weight.copy_(
            torch.tensor(
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                ]
            )
        )

    batch_size, seq_length = 2, 4
    observation = torch.zeros(batch_size, seq_length, 2, 3, 2, 2)
    proprio = torch.zeros(batch_size, seq_length, 8)
    action = torch.zeros(batch_size, seq_length, 8)
    mode_id = torch.tensor([0, 1])
    prompt_mask = torch.tensor(
        [
            [0, 0, 1, 1],
            [0, 1, 0, 1],
        ]
    )

    result = model.preprocessing(
        observation,
        proprio,
        action,
        mode_id=mode_id,
        mode_mask=prompt_mask,
        require_mode_id=True,
    )

    expected_states = torch.zeros(batch_size, seq_length, 3)
    expected_states[0, 2:] = torch.tensor([1.0, 2.0, 3.0])
    expected_states[1, (1, 3)] = torch.tensor([4.0, 5.0, 6.0])

    # One state token and one action token remain interleaved per timestep:
    # conditioning does not prepend a token or alter KV-cache parity.
    assert result.shape == (batch_size, seq_length * 2, 3)
    torch.testing.assert_close(result[:, 0::2], expected_states)
    torch.testing.assert_close(result[:, 1::2], torch.zeros_like(expected_states))


def test_vision_dedup_preserves_outputs_and_trainable_gradients() -> None:
    torch.manual_seed(7)
    model = _deduplication_preprocessing_icrt()
    observation = torch.randn(4, 6, 2, 3, 2, 2)
    sequence_lengths = torch.tensor([5, 4, 6, 5])
    support_num_steps = torch.tensor([2, 2, 3, 3])
    within_twin_index = torch.tensor([0, 1, 0, 1])
    padding_observation = torch.full((2, 3, 2, 2), -1.25)
    observation[1, :2] = observation[0, :2]
    observation[3, :3] = observation[2, :3]
    for row, real_length in enumerate(sequence_lengths.tolist()):
        observation[row, real_length:] = padding_observation

    proprio = torch.zeros(4, 6, 8)
    action = torch.randn(4, 6, 8)
    mode_id = torch.tensor([0, 1, 0, 1])
    mode_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 0, 0, 1, 1, 1],
            [0, 0, 0, 1, 1, 0],
        ],
        dtype=torch.float32,
    )

    def run(*, deduplicate: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad(set_to_none=True)
        output = model.preprocessing(
            observation,
            proprio,
            action,
            mode_id=mode_id,
            mode_mask=mode_mask,
            require_mode_id=True,
            deduplicate_controlled_vision=deduplicate,
            sequence_lengths=sequence_lengths,
            support_num_steps=support_num_steps,
            within_twin_index=within_twin_index,
            vision_padding_observation=padding_observation,
        )
        output.square().mean().backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        return output.detach(), gradients

    dense_output, dense_gradients = run(deduplicate=False)
    deduplicated_output, deduplicated_gradients = run(deduplicate=True)

    torch.testing.assert_close(deduplicated_output, dense_output, rtol=0, atol=0)
    assert deduplicated_gradients.keys() == dense_gradients.keys()
    for name in dense_gradients:
        torch.testing.assert_close(
            deduplicated_gradients[name], dense_gradients[name], rtol=0, atol=0
        )
    assert model.vision_encoder.encoded_image_counts == [48, 32]


def test_inference_without_mask_conditions_every_online_state() -> None:
    model = _minimal_icrt("learned", latent_dim=2)
    with torch.no_grad():
        model.icrt_mode_embedding.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

    state = torch.zeros(2, 3, 1, 2)
    result = model._apply_mode_conditioning(
        state,
        mode_id=torch.tensor([1, 0]),
        mode_mask=None,
        require_mode_id=False,
    )

    expected = torch.tensor([[[[3.0, 4.0]]] * 3, [[[1.0, 2.0]]] * 3])
    torch.testing.assert_close(result, expected)


def test_prompt_without_mode_is_left_unconditioned() -> None:
    model = _minimal_icrt("learned")
    state = torch.randn(1, 2, 1, 3)

    result = model._apply_mode_conditioning(
        state,
        mode_id=None,
        mode_mask=None,
        require_mode_id=False,
    )

    assert result is state


@pytest.mark.parametrize(
    ("mode_id", "error_type", "match"),
    [
        (None, ValueError, "mode_id is required"),
        ([0, 1], TypeError, "torch.Tensor"),
        (torch.tensor([[0], [1]]), ValueError, "shape \\[2\\]"),
        (torch.tensor([0.0, 1.0]), TypeError, "integer dtype"),
        (torch.tensor([-1, 0]), ValueError, "0 or 1"),
        (torch.tensor([0, 2]), ValueError, "0 or 1"),
    ],
)
def test_mode_id_is_strictly_validated(mode_id, error_type, match) -> None:
    model = _minimal_icrt("learned")
    state = torch.zeros(2, 2, 1, 3)

    with pytest.raises(error_type, match=match):
        model._apply_mode_conditioning(
            state,
            mode_id=mode_id,
            mode_mask=None,
            require_mode_id=True,
        )


@pytest.mark.parametrize(
    ("mode_mask", "error_type"),
    [
        ([[0, 1], [1, 0]], TypeError),
        (torch.zeros(2, 2, 1), ValueError),
        (torch.zeros(2, 3), ValueError),
    ],
)
def test_mode_mask_is_strictly_shape_checked(mode_mask, error_type) -> None:
    model = _minimal_icrt("learned")
    state = torch.zeros(2, 2, 1, 3)

    with pytest.raises(error_type, match="mode mask"):
        model._apply_mode_conditioning(
            state,
            mode_id=torch.tensor([0, 1]),
            mode_mask=mode_mask,
            require_mode_id=True,
        )


@pytest.mark.parametrize("mode_conditioning", ["token", "special", ""])
def test_unknown_mode_conditioning_is_rejected(mode_conditioning: str) -> None:
    model = ICRT.__new__(ICRT)
    nn.Module.__init__(model)
    model.latent_dim = 3

    with pytest.raises(ValueError, match="mode_conditioning"):
        model._configure_mode_conditioning(mode_conditioning, num_modes=2)


def test_non_binary_num_modes_is_rejected() -> None:
    model = ICRT.__new__(ICRT)
    nn.Module.__init__(model)
    model.latent_dim = 3

    with pytest.raises(ValueError, match="num_modes must be 2"):
        model._configure_mode_conditioning("learned", num_modes=3)


def test_training_forward_routes_mode_and_prompt_mask_to_preprocessing() -> None:
    model = _minimal_icrt("learned")
    model.pred_action_only = True
    model.action_dim = 7
    captured = {}

    def capture_preprocessing(self, observation, proprio, action, **kwargs):
        captured.update(kwargs)
        raise _StopAfterPreprocessing

    model.preprocessing = MethodType(capture_preprocessing, model)
    sequences = {
        "observation": torch.zeros(2, 3, 2, 3, 2, 2),
        "proprio": torch.zeros(2, 3, 1, 8),
        "action": torch.zeros(2, 3, 1, 8),
        "prompt_mask": torch.tensor([[0, 1, 1], [0, 0, 1]]),
        "weight_mask": torch.ones(2, 3),
        "mode_id": torch.tensor([0, 1]),
    }

    with pytest.raises(_StopAfterPreprocessing):
        model.forward(sequences)

    assert captured["mode_id"] is sequences["mode_id"]
    assert captured["mode_mask"] is sequences["prompt_mask"]
    assert captured["require_mode_id"] is True


def test_inference_forward_routes_mode_to_all_online_states() -> None:
    model = _minimal_icrt("learned")
    model.pred_action_only = True
    model.action_dim = 7
    captured = {}

    def capture_preprocessing(self, observation, proprio, action, **kwargs):
        captured.update(kwargs)
        raise _StopAfterPreprocessing

    model.preprocessing = MethodType(capture_preprocessing, model)
    sequences = {
        "observation": torch.zeros(2, 1, 2, 3, 2, 2),
        "proprio": torch.zeros(2, 1, 8),
        "mode_id": torch.tensor([0, 1]),
    }

    with pytest.raises(_StopAfterPreprocessing):
        model.forward_inference(sequences, start_pos=0)

    assert captured["mode_id"] is sequences["mode_id"]
    assert captured["mode_mask"] is None
    assert captured["require_mode_id"] is False


def test_policy_config_defaults_and_constructor_propagation() -> None:
    policy_config = PolicyConfig()
    shared_config = SharedConfig()

    assert policy_config.mode_conditioning == "none"
    assert policy_config.num_modes == 2

    with patch("icrt.util.model_constructor.ICRT") as constructor:
        policy_constructor(policy_config, shared_config, vision_encoder=object())

    assert constructor.call_args.kwargs["mode_conditioning"] == "none"
    assert constructor.call_args.kwargs["num_modes"] == 2
