"""Config for the flow-representation Stage2 models (432-grid-sum tactile scalar)."""
import dataclasses

import flax.nnx as nnx
from typing_extensions import override

from openpi.models.pi0_tac_pcae_flexiv_monotac_config import Pi0TacPCAEFlexivMonoTacConfig
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAEFlexivMonoTacFlowConfig(Pi0TacPCAEFlexivMonoTacConfig):
    # 432-grid flow-scalar knobs (calibrated on the flow dataset).
    flow_grid_nx: int = 24
    flow_grid_ny: int = 18
    flow_margin: float = 0.06
    flow_min_rad: float = 0.125   # 32/255 in [0,1]
    flow_norm: float = 2.0       # p99 of the 432-grid sum

    @override
    def create(self, rng: at.KeyArrayLike):
        from openpi.models.pi0_tac_pcae_flexiv_monotac_flow_xsq import Pi0TacPCAEFlexivMonoTacFlow
        return Pi0TacPCAEFlexivMonoTacFlow(self, rngs=nnx.Rngs(rng))


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAEFlexivMonoTacFlowNoVisFilmConfig(Pi0TacPCAEFlexivMonoTacFlowConfig):
    @override
    def create(self, rng: at.KeyArrayLike):
        from openpi.models.pi0_tac_pcae_flexiv_monotac_flow_xsq import Pi0TacPCAEFlexivMonoTacFlowNoVisFilm
        return Pi0TacPCAEFlexivMonoTacFlowNoVisFilm(self, rngs=nnx.Rngs(rng))
