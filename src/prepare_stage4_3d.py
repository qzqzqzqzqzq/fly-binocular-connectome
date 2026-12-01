from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'data/processed/stage4_3d'
def prepare():
 CACHE.mkdir(parents=True,exist_ok=True)
 n=pq.read_table(ROOT/'data/processed/nodes.parquet'); rows=n.to_pylist(); count=len(rows)
 p=np.full((count,3),np.nan); source=np.zeros(count,dtype=int)
 for i,r in enumerate(rows):
  for k,key in enumerate(['somaLocation','tosomaLocation']):
   if r[key] is not None and len(r[key])==3: p[i]=r[key]; source[i]=k+1; break
 m=sparse.load_npz(ROOT/'data/processed/right_optic_lobe.npz'); a=abs(m)+abs(m.T); known=np.isfinite(p).all(1)
 sums=a@np.nan_to_num(p); denom=a@known.astype(float); fill=~known&(denom>0); p[fill]=sums[fill]/denom[fill,None]; source[fill]=3
 for i in np.flatnonzero(~np.isfinite(p).all(1)):
  q,r=rows[i]['assignedOlHex1'],rows[i]['assignedOlHex2']; q=0 if q is None or not np.isfinite(q) else q; r=0 if r is None or not np.isfinite(r) else r
  p[i]=np.nanmean(p,axis=0)+np.array([q*100,r*100,0]); source[i]=4
 types=np.array(n['type'].to_pylist()); group=np.array(n['superclass'].to_pylist()); tags=np.where(group=='visual_projection',2,np.where(np.isin(types,['L1','L2']),1,0))
 p-=p.mean(0); x=p[tags==2].mean(0)-p[tags==1].mean(0); x/=np.linalg.norm(x); y=np.array([0.,1,0]); y-=x*np.dot(x,y); y/=np.linalg.norm(y); z=np.cross(x,y); p=p@np.stack([x,y,z],axis=1); p*=6/np.ptp(p,axis=0).max(); p[:,0]+=1.4
 co=m.tocoo(); idx=np.argpartition(abs(co.data),-1800)[-1800:]; pathway=np.flatnonzero((tags[co.col]==1)|(tags[co.row]==2)); extra=pathway[np.argpartition(abs(co.data[pathway]),-600)[-600:]]; idx=np.unique(np.r_[idx,extra]); edges=np.stack([co.col[idx],co.row[idx]],axis=1)
 mapping=pq.read_table(ROOT/'data/processed/input_mapping.parquet').to_pydict()
 out={'positions':p.astype('float32').tolist(),'tags':tags.tolist(),'edges':edges.tolist(),'mapping':mapping,'counts':{'neurons':count,'edges':m.nnz,'projection':int(sum(tags==2))},'coordinate_sources':{str(i):int(sum(source==i)) for i in range(1,5)}}
 (CACHE/'geometry.json').write_text(json.dumps(out,separators=(',',':')),encoding='utf8'); print(out['coordinate_sources'])
 return out
if __name__=='__main__': prepare()
