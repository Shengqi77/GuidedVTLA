"""Rebuild signed scalars from unchanged, unclipped cumulative caches; audit all episodes."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np
ROOT=Path(os.environ.get('GUIDED_SIGNED_DATA_ROOT', str(Path(__file__).resolve().parents[1]/'data')))
DATA=Path(os.environ['HF_LEROBOT_HOME'])
reports={}
for task in sys.argv[1:]:
    repo=DATA/('univtac_'+task+'_sim')
    source=repo/'marker_scalar_seq'
    stats=json.loads((source/'_stats.json').read_text())['aggregate']
    kt,kc=stats['K_TRANS'],stats['K_CUM']
    dest=ROOT/task/'marker_scalar_seq';dest.mkdir(parents=True,exist_ok=True)
    lengths={r['episode_index']:r['length'] for r in map(json.loads,(repo/'meta/episodes.jsonl').read_text().splitlines())}
    records=[]
    for ep,length in sorted(lengths.items()):
        path=source/f'episode_{ep:06d}.npy';old=np.load(path)
        assert old.shape==(length,2) and np.isfinite(old).all(),path
        new=old.copy();new[:,0]=np.diff(old[:,1].astype(np.float64),prepend=float(old[0,1]))*(kc/kt)
        assert np.array_equal(new[:,1],old[:,1]) and new[0,0]==0 and np.isfinite(new).all()
        out=dest/path.name
        if out.exists():assert np.array_equal(np.load(out),new),out
        else:np.save(out,new)
        assert (repo/'simtac_seq/tac_left'/path.name).exists() and (repo/'simtac_seq/tac_right'/path.name).exists()
        records.append(dict(episode=ep,frames=length,negative=int((new[:,0]<0).sum()),positive=int((new[:,0]>0).sum()),
                            minimum=float(new[:,0].min()),maximum=float(new[:,0].max()),
                            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert sum(r['negative'] for r in records)>0 and sum(r['positive'] for r in records)>0
    report=dict(task=task,source=str(source),K_TRANS=kt,K_CUM=kc,bias_npz=stats.get('bias_npz'),
                episodes=len(records),frames=sum(r['frames'] for r in records),
                negative=sum(r['negative'] for r in records),positive=sum(r['positive'] for r in records),
                formula='tran[t]=(cumu_normalized[t]-cumu_normalized[t-1])*K_CUM/K_TRANS; first=0',
                cumulative_unchanged=True,per_episode=records)
    (dest/'manifest.json').write_text(json.dumps(report,indent=2));reports[task]={k:v for k,v in report.items() if k!='per_episode'}
ROOT.mkdir(parents=True,exist_ok=True)
(ROOT/'data_audit.json').write_text(json.dumps(reports,indent=2))
print(json.dumps(reports,indent=2))
