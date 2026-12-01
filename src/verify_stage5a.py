"""Read-only audit of stage 5A deliverables; writes only its audit JSON."""
from pathlib import Path
import json,sys
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import joblib
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'data/processed'; out=ROOT/'results/stage5a'
def main():
    n=pq.read_table(p/'binocular_nodes.parquet'); m=pq.read_table(p/'binocular_input_mapping.parquet'); a=sparse.load_npz(p/'binocular_optic_lobe.npz')
    side=np.array(n['somaSide'].to_pylist()); right=np.flatnonzero(side=='R')
    assert a.shape==(99188,99188) and len(m)==3534
    assert (a[right][:,right]!=sparse.load_npz(p/'right_optic_lobe.npz')).nnz==0
    outputs=np.flatnonzero(np.array(n['superclass'].to_pylist())=='visual_projection'); assert len(outputs)==9201
    assert np.all(np.sign(a.data)==n['nt_sign'].to_numpy()[a.indices])
    rm=pq.read_table(p/'input_mapping.parquet'); ix=np.flatnonzero(np.array(m['somaSide'].to_pylist())=='R')
    for key in ['bodyId','image_row','image_col']: np.testing.assert_array_equal(m[key].to_numpy()[ix],rm[key].to_numpy())
    stats=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    assert len(stats['ridge'])==6 and len(stats['damage'])==6
    for row in stats['ridge']:
        name=row['name']; model=joblib.load(out/(name+'_ridge.joblib'))
        saved=np.load(out/(name+'_ridge_predictions.npz'))
        assert len(saved['labels'])==10000
        assert float(np.mean(saved['prediction']==saved['labels']))==row['test_accuracy']
        if name!='binocular_pixels':
            features=np.load(p/'stage5a_features'/(name+'.npy'),mmap_mode='r')
            pred=model['classifier'].predict(model['scaler'].transform(features[60000:]))
            np.testing.assert_array_equal(pred,saved['prediction'])
    for row in stats['damage']:
        saved=np.load(out/(row['name']+'_'+row['condition']+'_predictions.npz'))
        assert len(saved['labels'])==10000
        assert float(np.mean(saved['prediction']==saved['labels']))==row['test_accuracy']
    for row in stats['spectra'].values(): assert row['relative_difference']<1e-6
    result={'passed':True,'nodes':len(n),'inputs':len(m),'outputs':len(outputs),'clean_models':6,'damage_conditions':6,'right_subgraph_exact':True,'presynaptic_signs':True,'right_mapping_exact':True}
    (out/'artifact_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
if __name__=='__main__': main()
