"""Exact inference functions copied from this checkpoint's training implementation.

Source: openpi-main/rtc_bench/openpi_rtc/rtc_train.py
Source SHA256: e4947b7dc327390d2d9c240b0f25f203c16ce97226255dbfa0d3efee34bac642
Only these three inference functions are vendored; function bodies are unchanged.
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
from flax import nnx


def _posemb_sincos_batch(
    pos: jax.Array,
    embedding_dim: int,
    min_period: float,
    max_period: float,
) -> jax.Array:
    """pi0 ``posemb_sincos`` generalized to leading batch dims."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")
    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "...i,j->...ij",
        pos,
        2 * jnp.pi / period,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


def rtc_embed_suffix(model, observation, x_t: jax.Array, timestep: jax.Array):
    if not getattr(model, "pi05", True):
        raise NotImplementedError("train-RTC currently requires pi05 models")

    action_tokens = model.action_in_proj(x_t)
    time_emb = _posemb_sincos_batch(
        timestep,
        model.action_in_proj.out_features,
        min_period=4e-3,
        max_period=4.0,
    )
    time_emb = model.time_mlp_in(time_emb)
    time_emb = nnx.swish(time_emb)
    time_emb = model.time_mlp_out(time_emb)
    time_emb = nnx.swish(time_emb)
    adarms_cond = time_emb

    input_mask = jnp.ones(action_tokens.shape[:2], dtype=jnp.bool_)
    ar_mask = jnp.concatenate(
        [
            jnp.ones(1, dtype=jnp.bool_),
            jnp.zeros(model.action_horizon - 1, dtype=jnp.bool_),
        ]
    )
    return action_tokens, input_mask, ar_mask, adarms_cond


def train_rtc_sample_actions(
    self,
    rng,
    observation,
    *,
    num_steps: int = 10,
    noise=None,
    prev_chunk_left_over=None,
    inference_delay: int | None = None,
    execution_horizon: int | None = None,
):
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask
    import einops

    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

    delay = int(inference_delay) if inference_delay is not None else 0
    prefix = None
    if prev_chunk_left_over is not None and delay > 0:
        prev = jnp.asarray(prev_chunk_left_over)
        if prev.ndim == 2:
            prev = prev[None, ...]
        if prev.shape[1] < delay:
            raise ValueError(
                f"prev_chunk_left_over length {prev.shape[1]} < inference_delay {delay}"
            )
        padded = jnp.zeros(
            (batch_size, self.action_horizon, self.action_dim), dtype=prev.dtype
        )
        padded = padded.at[:, : prev.shape[1], : prev.shape[2]].set(prev)
        prefix = padded
        noise = noise.at[:, :delay, :].set(padded[:, :delay, :])

    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm(
        [prefix_tokens, None], mask=prefix_attn_mask, positions=positions
    )

    def step(carry):
        x_t, time = carry
        if prefix is not None:
            mask = jnp.arange(self.action_horizon)[None, :] < delay
            x_t = jnp.where(mask[..., None], prefix, x_t)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = rtc_embed_suffix(
            self, observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask_2 = einops.repeat(
            prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1]
        )
        full_attn_mask = jnp.concatenate([prefix_attn_mask_2, suffix_attn_mask], axis=-1)
        suffix_positions = (
            jnp.sum(prefix_mask, axis=-1)[:, None]
            + jnp.cumsum(suffix_mask, axis=-1)
            - 1
        )
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=suffix_positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        assert prefix_out is None
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    if prefix is not None:
        x_0 = x_0.at[:, :delay, :].set(prefix[:, :delay, :])
    return x_0
