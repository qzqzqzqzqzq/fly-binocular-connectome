"""Stage 5A: full binocular MNIST benchmark, isolated artifacts."""
import run_stage3 as s
from visual_dynamics import estimate_spectral_radius
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse.linalg import eigs
import time

s.OUT=s.ROOT/'results'/'stage5a'
s.CACHE=s.ROOT/'data'/'processed'/'stage5a_features'

def main():
    started=time.perf_counter()
    s.OUT.mkdir(exist_ok=True,parents=True); s.CACHE.mkdir(exist_ok=True,parents=True)
    s.torch.set_num_threads(4)
    images,labels,provenance=s.mnist()
    p=s.ROOT/'data'/'processed'
    matrix=sparse.load_npz(p/'binocular_optic_lobe.npz').astype(np.float64)
    nodes=pq.read_table(p/'binocular_nodes.parquet')
    mapping=pq.read_table(p/'binocular_input_mapping.parquet')
    side=np.array(nodes['somaSide'].to_pylist())
    outputs=np.flatnonzero(np.array(nodes['superclass'].to_pylist())=='visual_projection')
    train,val=s.train_test_split(np.arange(60000),test_size=10000,stratify=labels[:60000],random_state=42)
    np.savez(s.OUT/'indices.npz',train_indices=train,validation_indices=val,output_indices=outputs)
    split=matrix.copy(); rows=np.repeat(np.arange(len(nodes)),np.diff(split.indptr))
    split.data[side[rows]!=side[split.indices]]=0; split.eliminate_zeros()
    right=sparse.load_npz(p/'right_optic_lobe.npz').astype(np.float64)
    rm=pq.read_table(p/'input_mapping.parquet'); rn=pq.read_table(p/'nodes.parquet')
    ro=np.flatnonzero(np.array(rn['superclass'].to_pylist())=='visual_projection')
    stats={'spectra':{},'features':{},'ridge':[],'damage':[],'mnist':provenance}
    for kind,mat,mp,op,rhos in [('binocular_signed',matrix,mapping,outputs,[.95,1.5]),('split_brain',split,mapping,outputs,[1.5]),('monocular_right',right,rm,ro,[1.5]),('binocular_excitatory',abs(matrix),mapping,outputs,[1.5])]:
        sp=s.OUT/(kind+'_spectrum.json')
        if sp.exists():
            info=s.json.loads(sp.read_text()); radius=info['radius']
        else:
            print('Spectrum',kind,flush=True)
            radius,detail=estimate_spectral_radius(mat)
            ar=float(abs(eigs(mat,k=6,which='LM',return_eigenvectors=False,v0=np.random.default_rng(43).normal(size=mat.shape[0]),tol=1e-9)).max())
            assert abs(ar-radius)/ar<1e-6
            info={'radius':radius,'arpack_radius':ar,'relative_difference':abs(ar-radius)/ar,'power_iteration':detail}
            s.write_json(sp,info)
        stats['spectra'][kind]=info
        fingerprint={'matrix':s.digest(p/('right_optic_lobe.npz' if kind=='monocular_right' else 'binocular_optic_lobe.npz')),'kind':kind,'mapping':mp.to_pydict(),'mnist':provenance}
        for rho in rhos:
            name=f'{kind}_rho{rho:g}'
            features,meta=s.extract(name,mat,radius,rho,images,mp,op,fingerprint)
            stats['features'][name]=meta
            stats['ridge'].append(s.ridge_experiment(name,features,labels,train,val))
            s.write_json(s.OUT/'progress.json',stats)
    pixels=images[:,mapping['image_row'].to_numpy(),mapping['image_col'].to_numpy()].astype(np.float32)/255
    stats['ridge'].append(s.ridge_experiment('binocular_pixels',pixels,labels,train,val))
    for kind,mat,mp,op in [('binocular_signed',matrix,mapping,outputs),('split_brain',split,mapping,outputs),('monocular_right',right,rm,ro)]:
        name=kind+'_rho1.5'
        model=s.joblib.load(s.OUT/(name+'_ridge.joblib'))
        for damage in ['right_half_occlusion','right_noise_sigma0.4']:
            damaged,activity=damage_features(mat,mp,op,stats['spectra'][kind]['radius'],images[60000:],damage,kind=='monocular_right')
            prediction=model['classifier'].predict(model['scaler'].transform(damaged))
            np.savez_compressed(s.OUT/(name+'_'+damage+'_predictions.npz'),prediction=prediction,labels=labels[60000:])
            stats['damage'].append({'name':name,'condition':damage,'test_accuracy':float(np.mean(prediction==labels[60000:])),'max_abs_state':activity})
            s.write_json(s.OUT/'progress.json',stats)
    stats['elapsed_seconds']=time.perf_counter()-started
    s.write_json(s.OUT/'progress.json',stats)
    s.write_json(s.OUT/'summary.json',stats)
    report(stats)
    print('COMPLETE',flush=True)

def damage_features(mat,mapping,outputs,radius,images,condition,monocular):
    rows=mapping['image_row'].to_numpy(); cols=mapping['image_col'].to_numpy()
    indices=mapping['node_index'].to_numpy().copy()
    right=np.ones(len(mapping),dtype=bool) if monocular else np.array(mapping['somaSide'].to_pylist())=='R'
    rng=np.random.default_rng(2026)
    weights=s.gpu_matrix(mat)
    features=np.empty((len(images),len(outputs)),dtype=np.float32)
    maximum=0.
    for start in range(0,len(images),256):
        clean=images[start:start+256].astype(np.float32)/255
        impaired=clean.copy()
        if condition=='right_half_occlusion': impaired[:,:,14:]=0
        elif condition=='right_noise_sigma0.4': impaired=np.clip(impaired+rng.normal(0,.4,impaired.shape),0,1).astype(np.float32)
        elif condition!='clean': raise ValueError(condition)
        batch=clean[:,rows,cols].copy(); batch[:,right]=impaired[:,rows[right],cols[right]]
        current=s.torch.zeros((mat.shape[0],len(clean)),device=s.DEVICE)
        current[indices]=s.torch.tensor(batch.T,device=s.DEVICE)
        state=s.torch.zeros_like(current)
        for step in range(10):
            state=.5*state+.5*(1.5/radius*s.torch.sparse.mm(weights,state.relu())+current)
            maximum=max(maximum,float(state.abs().max()))
        features[start:start+len(clean)]=state[outputs].T.cpu().numpy()
    assert np.isfinite(features).all() and np.isfinite(maximum)
    return features,maximum

def report(stats):
    build=s.json.loads((s.ROOT/'data/processed/binocular_stats.json').read_text(encoding='utf-8'))
    lines=['# 阶段 5A：双目连接组与静态 MNIST 基准','',
        '使用完整 60,000 训练与 10,000 测试样本，seed=42 分层划分 50,000/10,000。标准化仅拟合训练部分，验证选择 Ridge alpha 后在 60,000 样本重训。',
        '传播沿用阶段 3：α=0.5、T=10、零初态，读取全部 visual_projection 的带符号状态。纯兴奋保留突触数量，仅将递质符号改为正。','',
        '## 建图与坐标','',f"节点 {build['nodes']}，输出 {build['output_candidates']}。矩阵 M[post,pre]，递质符号规则与阶段 1 相同。",'',
        '| 方向 | 有向边 | 突触数 |','|---|---:|---:|']
    for k,v in build['hemisphere_edges'].items(): lines.append(f"| {k} | {v['edges']} | {v['synapses']} |")
    lines+=['',build['mapping_orientation'],'','![左右映射](../results/stage5a/binocular_mapping_check.png)','','## 谱半径','','| 图 | 分块幂迭代 | ARPACK | 相对差 |','|---|---:|---:|---:|']
    for k,v in stats['spectra'].items(): lines.append(f"| {k} | {v['radius']:.8f} | {v['arpack_radius']:.8f} | {v['relative_difference']:.2e} |")
    lines+=['','各图独立使用 g=ρ/λ 缩放。','','## 干净测试集','','| 配置 | alpha | 验证 | 测试 |','|---|---:|---:|---:|']
    for v in stats['ridge']: lines.append(f"| {v['name']} | {v['alpha']} | {v['validation_accuracy']:.2%} | {v['test_accuracy']:.2%} |")
    lines+=['','## 单侧受损，无需重训','','右半遮挡将右眼列 14–27 置零；强噪声为像素空间 σ=0.4 高斯噪声，截断到 [0,1]，seed=2026。三种结构使用同一噪声样本，左眼保持干净。','','| 配置 | 条件 | 测试 | 最大绝对活动 |','|---|---|---:|---:|']
    for v in stats['damage']: lines.append(f"| {v['name']} | {v['condition']} | {v['test_accuracy']:.2%} | {v['max_abs_state']:.5g} |")
    lines+=['','## 数值与耗时','',f"本次运行 {stats['elapsed_seconds']/60:.2f} 分钟。干净特征包含 float64 逐节点参照核验、有限性检查及 SHA-256。模型保存后回读核验预测。所有原始与阶段 3/4 文件只读。",'',
        '复现：先运行 `src/build_binocular_optic_lobe.py`，再运行 `src/run_stage5a_binocular_static.py`，使用 `.venv-stage3/Scripts/python.exe`。','']
    (s.ROOT/'docs/stage5a_binocular_static.md').write_text('\n'.join(lines),encoding='utf-8')
    fig,ax=s.plt.subplots(figsize=(11,5),layout='constrained')
    ax.bar([v['name'] for v in stats['ridge']],[100*v['test_accuracy'] for v in stats['ridge']]); ax.tick_params(axis='x',rotation=25); ax.set_ylabel('Test accuracy (%)')
    fig.savefig(s.OUT/'static_comparison.png',dpi=180); s.plt.close(fig)

if __name__=='__main__':
    with s.threadpool_limits(limits=4): main()
