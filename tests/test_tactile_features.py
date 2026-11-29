"""CPU tests of signed direction, reset, and offline/online precision parity."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'guidedvtla'))
from tactile_features import MarkerScalarFeaturizer

def markers(shift):
    x,y=np.meshgrid(np.arange(9,dtype=float)*10,np.arange(7,dtype=float)*10)
    init=np.stack([x,y],axis=-1).reshape(63,2)
    init=np.concatenate([init,init[-1:]],axis=0)
    pair=np.stack([init,init+np.array([shift,0.])]).astype(np.float32)
    return {'left':pair.copy(),'right':pair.copy()}

def test_signed_and_reset():
    f=MarkerScalarFeaturizer(bias_npz=None,k_trans=.2,k_cum=.5)
    values=np.stack([f.step(markers(x)) for x in [0,2,4,1,0]])
    assert values[0,0]==0 and values[1,0]>0 and values[3,0]<0
    expected=np.diff(values[:,1].astype(np.float64),prepend=float(values[0,1]))*(.5/.2)
    np.testing.assert_array_equal(values[:,0],expected.astype(np.float32))
    f.reset()
    assert f.step(markers(4))[0]==0

def test_evaluation_contract():
    import json,yaml
    root=Path(__file__).resolve().parents[1]
    tasks=json.loads((root/'configs/tasks.json').read_text())
    assert len(tasks)==8
    for task,v in tasks.items():
        c=yaml.safe_load((root/'deployment/univtac'/f'{task}.yml').read_text())
        t=yaml.safe_load((root/'deployment/univtac'/f'task_config_{task}.yml').read_text())
        assert c['execute_steps']==v['execute_steps']
        assert t['step_lim']==v['step_limit']
        assert (v['bias_npz'] is None)==v['anchor_free']
    assert tasks['lift_can']['step_limit']==500
    assert tasks['lift_bottle']['execute_steps']==40

if __name__=='__main__':
    test_signed_and_reset();test_evaluation_contract();print('PASS: signed features and evaluation contracts')
