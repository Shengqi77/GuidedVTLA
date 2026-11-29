import dataclasses
import os
from pathlib import Path
import flax.nnx as nnx
import jax.numpy as jnp
from openpi.models.guided_policy import Pi0Tac11Final1SimRGB, Pi0Tac11Final1SimRGBConfig
from openpi.training import task_configs as factory
from openpi.training import tactile_image_config as rgb

ROOT = Path(__file__).resolve().parents[1]
TACTILE_DATA_ROOT = Path(os.environ.get('GUIDED_DATA_ROOT', str(ROOT/'data')))

class GuidedVTLA(Pi0Tac11Final1SimRGB):
    def compute_tactile_scalars(self, obs):
        state = obs.state
        if state.shape[-1] >= self.action_dim + 2:
            feat = state[..., self.action_dim:self.action_dim + 2].astype(jnp.float32)
            return (jnp.clip(feat[..., 0] / self._tran_norm, -1.0, 1.0),
                    jnp.clip(feat[..., 1] / self._cumu_norm, 0.0, 1.0))
        z = jnp.zeros(state.shape[:-1], dtype=jnp.float32)
        return z, z

@dataclasses.dataclass(frozen=True)
class GuidedVTLAConfig(Pi0Tac11Final1SimRGBConfig):
    def create(self, rng):
        return GuidedVTLA(self, rngs=nnx.Rngs(rng))

def make_config(task, num_train_steps=20000, batch_size=64):
    base = (rgb.make_config(num_train_steps, batch_size) if task == 'insert_tube'
            else factory.make_config(task, num_train_steps, batch_size))
    model = GuidedVTLAConfig(**{f.name: getattr(base.model, f.name) for f in dataclasses.fields(base.model)})
    data = dataclasses.replace(base.data, marker_seq_dir=str(TACTILE_DATA_ROOT/task/'marker_scalar_seq'))
    if os.environ.get('GUIDED_NORM_ROOT'):
        candidate=Path(os.environ['GUIDED_NORM_ROOT'])/base.data.repo_id
        if candidate.exists():
            data=dataclasses.replace(data,assets=dataclasses.replace(data.assets,assets_dir=str(candidate)))
    name = 'guidedvtla_' + task
    return dataclasses.replace(base, name=name, exp_name='default', model=model, data=data,
                               checkpoint_base_dir=str(ROOT/'checkpoints'), overwrite=False)
