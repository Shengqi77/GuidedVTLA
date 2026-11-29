"""Config for the Flexiv single-tactile Stage2 monotone-gate model."""

import dataclasses

import flax.nnx as nnx
from typing_extensions import override

from openpi.models.pi0_tac_pcae_config import Pi0TacPCAEConfig
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAEFlexivMonoTacConfig(Pi0TacPCAEConfig):
    # gate = sigmoid(softplus(gate_k_init) * (diff_strength - gate_tau_init)); both learnable.
    gate_k_init: float = 2.0
    gate_tau_init: float = 0.5

    @override
    def create(self, rng: at.KeyArrayLike):
        from openpi.models.pi0_tac_pcae_flexiv_monotac import Pi0TacPCAEFlexivMonoTac

        return Pi0TacPCAEFlexivMonoTac(self, rngs=nnx.Rngs(rng))
