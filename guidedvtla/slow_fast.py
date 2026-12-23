"""Step-synchronous slow planning and fast refinement for one UniVTAC client."""

from types import MethodType

import numpy as np


def _refine(model, base, obs):
    guidance = model.compute_shared_guidance(obs)
    touch = model._tac_rgb_sequence(obs)
    return model.fast_corrector(base, touch, obs.state[..., :model.action_dim], guidance)


def _plan(model, key, obs, *, num_steps):
    from openpi.models.simulation_routing_policy import Pi0Tac11Final1SimStage

    base = Pi0Tac11Final1SimStage.sample_actions(model, key, obs, num_steps=num_steps, noise=None)
    return base, _refine(model, base, obs)


class ChunkSampler:
    def __init__(self, policy):
        from openpi.shared.nnx_utils import module_jit

        self.policy = policy
        self.plan = module_jit(MethodType(_plan, policy._model))
        self.refine = module_jit(MethodType(_refine, policy._model))
        self.checked = False

    def __call__(self, data, replan):
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation

        p = self.policy
        expected = data["flow_scalar_seq"][:2].copy()
        x = p._input_transform(jax.tree.map(lambda v: v, data))
        x = jax.tree.map(lambda v: jnp.asarray(v)[None, ...], x)
        obs = Observation.from_dict(x)
        if not all(f"tac_{side}_{i}" in obs.images for side in "lr" for i in range(5)):
            raise ValueError("Missing tactile frames after input transforms")
        np.testing.assert_allclose(np.asarray(obs.state[0, 8:10]), expected, atol=1e-5)

        if replan:
            p._rng, key = jax.random.split(p._rng)
            self.base, pred = self.plan(key, obs, **p._sample_kwargs)
            self.anchor = np.array(x["state"][0], copy=True)
            if not self.checked:
                reference = p._sample_actions(key, obs, **p._sample_kwargs)
                np.testing.assert_allclose(pred, reference, atol=1e-3, rtol=1e-3)
                np.testing.assert_allclose(self.refine(self.base, obs), pred, atol=1e-3, rtol=1e-3)
                self.checked = True
        else:
            pred = self.refine(self.base, obs)

        # Decode deltas relative to the state at the slow update, not the latest wrist pose.
        output = p._output_transform(dict(state=self.anchor.copy(), actions=np.array(pred[0], copy=True)))
        return output["actions"]


class SlowFastPolicy:
    def __init__(self, task, prepare, sample):
        self.task = task
        self.prepare = prepare
        self.sample = sample
        self.last = None

    def infer(self, request):
        session, task, seed, step, stride, period = request["schedule"]
        if task != self.task or stride not in (16, 40) or period != 4 or step < 0 or step % period:
            raise ValueError("Invalid task or update schedule")
        tag = (session, task, seed, stride, step)
        if tag == self.last:
            return self.response
        if (step == 0) != bool(request.get("reset")):
            raise ValueError("Expected reset only at step zero")
        if step and self.last != (*tag[:-1], step - period):
            raise ValueError("Out-of-order update or lost session. Restart the episode.")
        for name in ("tac_win_l", "tac_win_r"):
            if np.shape(request[name]) != (5, 128, 128, 3):
                raise ValueError(f"Expected five tactile images in {name}")
        if np.shape(request["tactile"]) != (2,) or np.shape(request["proprio_hist_raw"]) != (8, 8):
            raise ValueError("Missing tactile guidance or joint history")

        replan = step % stride == 0
        if replan:
            self.images = request["images"]
        data = self.prepare(dict(request, images=self.images))
        actions = np.asarray(self.sample(data, replan), dtype=np.float32)
        if actions.shape != (50, 8) or not np.isfinite(actions).all():
            raise ValueError("Invalid action chunk")
        self.response = dict(actions=actions, step=step, replan=replan, session=session)
        self.last = tag
        return self.response
