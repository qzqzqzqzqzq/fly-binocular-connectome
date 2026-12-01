"""Stage 3B: reproducible moving-clutter MNIST, shared temporal features, dual linear heads."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import time,json,csv,hashlib,inspect
from pathlib import Path
import numpy as np
from scipy import sparse,ndimage
import pyarrow.parquet as pq
import torch
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,log_loss
from threadpoolctl import threadpool_limits
from run_stage3 import mnist,digest,gpu_matrix
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/stage3b'; DATA=ROOT/'data/moving_cluttered'; CACHE=ROOT/'data/processed/stage3b_features'
MOTIONS=['left','right','up','down','looming']; DEVICE='cuda'; SEED=42

def write(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8'); tmp.replace(path)

def dataset():
    images,labels,provenance=mnist()
    path=DATA/'clips.npy'; meta=DATA/'manifest.json'
    if path.exists() and meta.exists():
        info=json.loads(meta.read_text(encoding='utf8'))
        assert digest(path)==info['sha256']
        return np.load(path,mmap_mode='r'),np.load(DATA/'labels.npz'),info
    rng=np.random.default_rng(SEED); ids=[]; motion=[]
    for offset,count,per in [(0,60000,2000),(60000,10000,400)]:
        selected=[]; movements=[]
        for digit in range(10):
            pool=np.flatnonzero(labels[offset:offset+count]==digit)+offset
            selected.extend(rng.choice(pool,per,replace=False)); movements.extend(np.tile(np.arange(5),per//5))
        order=rng.permutation(len(selected)); ids.extend(np.asarray(selected)[order]); motion.extend(np.asarray(movements)[order])
    ids=np.asarray(ids); motion=np.asarray(motion); y=labels[ids].astype(np.int64)
    train,val=train_test_split(np.arange(20000),test_size=4000,random_state=SEED,stratify=y[:20000]*5+motion[:20000])
    assert not set(ids[train])&set(ids[val]); assert ids[:20000].max()<60000 and ids[20000:].min()>=60000
    arr=np.lib.format.open_memmap(DATA/'clips.partial.npy',mode='w+',dtype='float32',shape=(24000,10,28,28))
    yy,xx=np.mgrid[:28,:28]; directions=[(-1,0),(1,0),(0,-1),(0,1)]
    for i,(idx,m) in enumerate(zip(ids,motion)):
        base=images[idx].astype(np.float32)/255
        noise=ndimage.gaussian_filter(rng.normal(size=(28,28)).astype(np.float32),1.5)
        noise/=max(noise.std(),1e-6)
        drift=rng.uniform(-1,1,2); phase=rng.uniform(0,2*np.pi); jitter=rng.uniform(-.8,.8,2)
        speed=rng.uniform(1,1.4)
        for t in range(10):
            size=10+14*t/9 if m==4 else 14
            cx,cy=13.5+jitter
            if m<4:
                dx,dy=directions[m]; cx+=dx*speed*(t-9); cy+=dy*speed*(t-9)
            fg=ndimage.map_coordinates(base,[(yy-cy)*28/size+13.5,(xx-cx)*28/size+13.5],order=1,mode='constant')
            bg=ndimage.shift(noise,drift*t,order=1,mode='wrap')
            bg=np.clip(.23+.085*bg+.035*np.sin(phase+.9*t),0,.48)
            arr[i,t]=np.clip(bg+.77*fg,0,1)
        if i%4000==0: print('clips',i,flush=True)
    arr.flush(); del arr; (DATA/'clips.partial.npy').replace(path)
    np.savez_compressed(DATA/'labels.npz',digit=y,motion=motion,source_indices=ids,train=train,validation=val,test=np.arange(20000,24000))
    info={'seed':42,'shape':[24000,10,28,28],'sha256':digest(path),'mnist':provenance,'unique_source_images':len(set(ids)),'joint_counts_train':np.bincount(y[:20000]*5+motion[:20000],minlength=50).tolist(),'joint_counts_test':np.bincount(y[20000:]*5+motion[20000:],minlength=50).tolist(),'generator_source_sha256':digest(Path(__file__))}
    write(meta,info)
    return np.load(path,mmap_mode='r'),np.load(DATA/'labels.npz'),info

def extract(name,matrix,radius,rho,clips,mapping,outputs,fingerprint):
    path=CACHE/(name+'.npy'); meta=CACHE/(name+'.json')
    if path.exists() and meta.exists():
        info=json.loads(meta.read_text(encoding='utf8'))
        assert info['fingerprint']==fingerprint and info['sha256']==digest(path)
        return np.load(path,mmap_mode='r'),info
    start=time.perf_counter(); inp=mapping['node_index'].to_numpy(); rows=mapping['image_row'].to_numpy(); cols=mapping['image_col'].to_numpy()
    w=gpu_matrix(matrix); gain=rho/radius
    def forward(batch):
        state=torch.zeros((matrix.shape[0],len(batch)),device=DEVICE)
        for t in range(10):
            current=torch.zeros_like(state); current[inp]=torch.as_tensor(batch[:,t,rows,cols].T.copy(),device=DEVICE)
            state=.5*state+.5*(gain*torch.sparse.mm(w,state.relu())+current)
        return state[outputs].T.cpu().numpy()
    probe=np.asarray(clips[:3]); ref=np.zeros((matrix.shape[0],3))
    for t in range(10):
        current=np.zeros_like(ref); current[inp]=probe[:,t,rows,cols].T
        ref=.5*ref+.5*(gain*(matrix@np.maximum(ref,0))+current)
    actual=forward(probe); np.testing.assert_allclose(actual,ref[outputs].T,rtol=3e-4,atol=3e-7)
    features=np.lib.format.open_memmap(path.with_suffix('.partial.npy'),mode='w+',dtype='float32',shape=(24000,len(outputs)))
    for i in range(0,24000,256):
        values=forward(np.asarray(clips[i:i+256])); assert np.isfinite(values).all(); features[i:i+len(values)]=values
        if i%4096==0: print(name,i,round(time.perf_counter()-start,1),flush=True)
    features.flush(); del features,w; torch.cuda.empty_cache(); path.with_suffix('.partial.npy').replace(path)
    info={'fingerprint':fingerprint,'sha256':digest(path),'radius':radius,'rho':rho,'gain':gain,'elapsed_seconds':time.perf_counter()-start,'float64_max_error':float(abs(actual-ref[outputs].T).max()),'batch_size':256}
    write(meta,info); return np.load(path,mmap_mode='r'),info

def cmplot(cm,title,path,classes):
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained'); ax.imshow(cm,cmap='Blues')
    for i in range(len(cm)):
        for j in range(len(cm)): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set(xticks=range(len(cm)),yticks=range(len(cm)),xticklabels=classes,yticklabels=classes,xlabel='Predicted',ylabel='True',title=title)
    fig.savefig(path,dpi=160); plt.close(fig)

def ridge(name,features,labels,outputs):
    result=OUT/(name+'_result.json')
    if result.exists(): return json.loads(result.read_text(encoding='utf8'))
    start=time.perf_counter(); tr=labels['train']; va=labels['validation']; scaler=StandardScaler().fit(features[tr]); x=scaler.transform(features[tr]).astype('float64'); v=scaler.transform(features[va]).astype('float64')
    # Both tasks share the Gram matrix but have independent OVR targets and regularization.
    gx=torch.as_tensor(x,device=DEVICE); mean=gx.mean(0); gx=gx-mean; gram=gx.T@gx; eye=torch.eye(gram.shape[0],device=DEVICE,dtype=torch.float64)
    tasks={}; targets=[]
    for task,k in [('digit',10),('motion',5)]:
        y=labels[task]; target=torch.as_tensor(2*np.eye(k)[y[tr]]-1,device=DEVICE); ym=target.mean(0); targets.append((task,k,ym,gx.T@(target-ym)))
    gv=torch.as_tensor(v,device=DEVICE)-mean; candidates={t:[] for t in ['digit','motion']}
    for a in [.1,1.,10.,100.,1000.]:
        chol=torch.linalg.cholesky(gram+a*eye)
        for task,k,ym,target in targets:
            coef=torch.cholesky_solve(target,chol); pred=(gv@coef+ym).argmax(1).cpu().numpy(); candidates[task].append({'alpha':a,'accuracy':float(accuracy_score(labels[task][va],pred))})
    del gx,gram,eye,gv; torch.cuda.empty_cache()
    scaler=StandardScaler().fit(features[:20000]); full=scaler.transform(features[:20000]).astype('float64'); test=scaler.transform(features[20000:]).astype('float64')
    for task,k in [('digit',10),('motion',5)]:
        best=max(candidates[task],key=lambda z:z['accuracy']); model=RidgeClassifier(alpha=best['alpha'],solver='cholesky').fit(full,labels[task][:20000]); pred=model.predict(test); cm=confusion_matrix(labels[task][20000:],pred,labels=np.arange(k))
        p=OUT/f'{name}_{task}_ridge.joblib'; joblib.dump({'scaler':scaler,'classifier':model,'feature_name':name,'output_indices':outputs},p)
        restored=joblib.load(p); np.testing.assert_array_equal(pred,restored['classifier'].predict(restored['scaler'].transform(features[20000:])))
        np.savez_compressed(OUT/f'{name}_{task}_ridge.npz',weight=model.coef_,bias=model.intercept_,mean=scaler.mean_,scale=scaler.scale_,classes=model.classes_,output_indices=outputs)
        np.savez_compressed(OUT/f'{name}_{task}_predictions.npz',prediction=pred,labels=labels[task][20000:],confusion_matrix=cm)
        acc=float(accuracy_score(labels[task][20000:],pred)); tasks[task]={'alpha':best['alpha'],'validation_accuracy':best['accuracy'],'test_accuracy':acc,'tuning':candidates[task]}
        cmplot(cm,f'{name} / {task} / {acc:.2%}',OUT/f'{name}_{task}_confusion.png',list(range(k)) if task=='digit' else MOTIONS)
    obj={'name':name,'tasks':tasks,'elapsed_seconds':time.perf_counter()-start}; write(result,obj); print('RIDGE',obj,flush=True); return obj

def probability(name,features,labels,outputs):
    results={}; start=time.perf_counter()
    for task,k in [('digit',10),('motion',5)]:
        def fit(indices,penalty,iterations):
            scaler=StandardScaler().fit(features[indices]); x=torch.tensor(scaler.transform(features[indices]),device=DEVICE,dtype=torch.float32); y=torch.tensor(labels[task][indices],device=DEVICE,dtype=torch.int64)
            torch.manual_seed(42); model=torch.nn.Linear(x.shape[1],k,device=DEVICE); torch.nn.init.zeros_(model.weight); torch.nn.init.zeros_(model.bias)
            optimizer=torch.optim.LBFGS(model.parameters(),max_iter=iterations,line_search_fn='strong_wolfe',tolerance_grad=1e-6)
            def closure():
                optimizer.zero_grad(); loss=torch.nn.functional.cross_entropy(model(x),y)+penalty*.5*model.weight.square().sum(); loss.backward(); return loss
            optimizer.step(closure); loss=float(closure().detach()); grad=max(float(p.grad.abs().max()) for p in model.parameters()); n=optimizer.state[model.weight]['n_iter']
            return scaler,model,{'iterations':n,'objective':loss,'max_gradient':grad,'iteration_limit':iterations,'hit_iteration_limit':n>=iterations}
        tuning=[]
        for penalty in [1e-4,1e-3]:
            scaler,model,details=fit(labels['train'],penalty,300)
            with torch.no_grad(): p=model(torch.tensor(scaler.transform(features[labels['validation']]),device=DEVICE,dtype=torch.float32)).softmax(1).cpu().numpy()
            tuning.append({'l2':penalty,'accuracy':float(accuracy_score(labels[task][labels['validation']],p.argmax(1))),'log_loss':float(log_loss(labels[task][labels['validation']],p)),'optimization':details})
        best=max(tuning,key=lambda z:(z['accuracy'],-z['log_loss'])); scaler,model,details=fit(np.arange(20000),best['l2'],500)
        path=OUT/f'best_{task}_linear.npz'; np.savez_compressed(path,weight=model.weight.detach().cpu().numpy(),bias=model.bias.detach().cpu().numpy(),mean=scaler.mean_,scale=scaler.scale_,classes=np.arange(k),output_indices=outputs)
        saved=np.load(path); logits=(features[20000:]-saved['mean'])/saved['scale']@saved['weight'].T+saved['bias']; logits-=logits.max(1,keepdims=True); p=np.exp(logits); p/=p.sum(1,keepdims=True)
        with torch.no_grad(): gpu=model(torch.tensor(scaler.transform(features[20000:]),device=DEVICE,dtype=torch.float32)).softmax(1).cpu().numpy()
        np.testing.assert_allclose(p,gpu,atol=3e-4,rtol=3e-3)
        cm=confusion_matrix(labels[task][20000:],p.argmax(1)); acc=float(accuracy_score(labels[task][20000:],p.argmax(1)))
        np.savez_compressed(OUT/f'best_{task}_linear_predictions.npz',probabilities=p,prediction=p.argmax(1),labels=labels[task][20000:],confusion_matrix=cm)
        cmplot(cm,f'{name} / {task} softmax / {acc:.2%}',OUT/f'best_{task}_linear_confusion.png',list(range(k)) if task=='digit' else MOTIONS)
        results[task]={'validation_accuracy':best['accuracy'],'test_accuracy':acc,'test_log_loss':float(log_loss(labels[task][20000:],p)),'l2':best['l2'],'tuning':tuning,'refit':details,'export_max_error':float(abs(p-gpu).max()),'weights':path.name}
        print('SOFTMAX',task,results[task],flush=True)
    return {'tasks':results,'elapsed_seconds':time.perf_counter()-start}

def main():
    start=time.perf_counter(); torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
    for d in [OUT,DATA,CACHE]: d.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available()
    protected=[ROOT/'src/visual_dynamics.py',ROOT/'src/run_stage3.py',ROOT/'data/processed/right_optic_lobe.npz']+list((ROOT/'results/stage3').glob('*'))
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in protected if p.is_file()}
    clips,labels,info=dataset(); mapping=pq.read_table(ROOT/'data/processed/input_mapping.parquet'); nodes=pq.read_table(ROOT/'data/processed/nodes.parquet'); outputs=np.flatnonzero(np.asarray(nodes['superclass'].to_pylist())=='visual_projection')
    assert len(outputs)==4612 and len(mapping)==1785
    fig,axes=plt.subplots(4,10,figsize=(16,7),layout='constrained')
    for row,m in enumerate([0,1,2,4]):
        idx=np.flatnonzero(labels['motion']==m)[0]
        for t in range(10): axes[row,t].imshow(clips[idx,t],cmap='gray',vmin=0,vmax=1); axes[row,t].axis('off'); axes[row,t].set_title(f'{MOTIONS[m]} t={t+1}',fontsize=8)
    fig.savefig(OUT/'sample_clips.png',dpi=160); plt.close(fig)
    original=sparse.load_npz(ROOT/'data/processed/right_optic_lobe.npz').astype('float64'); previous=json.loads((ROOT/'results/stage3/summary.json').read_text(encoding='utf8'))
    stats={'seed':42,'device':torch.cuda.get_device_name(),'train_count':20000,'fit_count':16000,'validation_count':4000,'test_count':4000,'alpha':.5,'steps':10,'data':info,'features':{},'ridge':[],'selection':'maximum mean digit/motion validation accuracy among four connectome configurations','source_sha256':digest(Path(__file__))}
    fingerprint={'data':info['sha256'],'mapping':digest(ROOT/'data/processed/input_mapping.parquet'),'extract_source':hashlib.sha256(inspect.getsource(extract).encode()).hexdigest()}
    for name,kind,rho in [('real_signed_rho0.95','real_signed',.95),('real_signed_rho1.5','real_signed',1.5),('random_signed_rho0.95','random_signed',.95),('real_excitatory_rho1.5','real_excitatory',1.5)]:
        matrix=sparse.load_npz(ROOT/'results/stage3/random_signed_matrix.npz') if kind=='random_signed' else abs(original) if kind=='real_excitatory' else original
        fp={**fingerprint,'matrix':digest(ROOT/'results/stage3/random_signed_matrix.npz') if kind=='random_signed' else hashes['data/processed/right_optic_lobe.npz'],'kind':kind,'rho':rho}
        features,meta=extract(name,matrix,previous['spectra'][kind]['radius'],rho,clips,mapping,outputs,fp); stats['features'][name]=meta; stats['ridge'].append(ridge(name,features,labels,outputs)); write(OUT/'progress.json',stats)
    pixels=np.asarray(clips[:,-1,mapping['image_row'].to_numpy(),mapping['image_col'].to_numpy()]); np.save(CACHE/'last_frame_pixels.npy',pixels); stats['ridge'].append(ridge('last_frame_pixels',pixels,labels,outputs))
    best=max(stats['ridge'][:4],key=lambda r:sum(r['tasks'][t]['validation_accuracy'] for t in ['digit','motion']))['name']; stats['best_configuration']=best
    features=np.load(CACHE/(best+'.npy'),mmap_mode='r'); stats['probability']=probability(best,features,labels,outputs)
    types=np.asarray(nodes['type'].to_pylist(),dtype=str)[outputs]; analysis={}; fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,task in zip(axes,['digit','motion']):
        weights=np.load(OUT/f'best_{task}_linear.npz')['weight']; importance=np.abs(weights).mean(0); rows=[]
        for typ in np.unique(types):
            v=importance[types==typ]; rows.append({'type':typ,'count':len(v),'sum_abs_weight':float(v.sum()),'mean_abs_weight':float(v.mean())})
        rows.sort(key=lambda r:r['sum_abs_weight'],reverse=True); analysis[task]=rows; top=rows[:10]; ax.barh([r['type'] for r in top][::-1],[r['sum_abs_weight'] for r in top][::-1]); ax.set(title=task,xlabel='Sum of mean absolute standardized-feature weights')
    fig.savefig(OUT/'decoder_celltype_weights.png',dpi=160); plt.close(fig); write(OUT/'celltype_weights.json',analysis)
    stats['protected_files_unchanged']=all(digest(ROOT/p)==h for p,h in hashes.items()); assert stats['protected_files_unchanged']
    stats['elapsed_seconds']=time.perf_counter()-start; stats['celltype_analysis']=analysis; stats['versions']={'torch':torch.__version__,'numpy':np.__version__}
    write(OUT/'best_decoder.json',{'feature_name':best,'steps':10,'alpha':.5,**stats['features'][best],'motion_classes':MOTIONS,'digit_model':'best_digit_linear.npz','motion_model':'best_motion_linear.npz','inference':'z=(feature-mean)/scale; logits=z@weight.T+bias; softmax independently per task','input_mapping':'data/processed/input_mapping.parquet','readout':'signed V(10), visual_projection in node_index order'})
    with (OUT/'accuracies.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['configuration','digit_validation','digit_test','motion_validation','motion_test'])
        for r in stats['ridge']: writer.writerow([r['name']]+[r['tasks'][t][s+'_accuracy'] for t in ['digit','motion'] for s in ['validation','test']])
    write(OUT/'summary.json',stats); report(stats)
    print('COMPLETE',best,stats['elapsed_seconds'],flush=True)

def report(s):
    lines=['# 阶段 3B：动态背景移动数字与双解码器多任务视觉','','## 数据与方法','','固定种子 42，20,000 条训练视频（16,000 拟合、4,000 验证），4,000 条测试视频。每条 10 帧、28×28、float32 [0,1]。训练只来自 MNIST 训练集，测试只来自 MNIST 测试集；24,000 张源数字互不重复，拟合与验证也无源图像交叉。数字×运动 50 个组合严格均衡，训练每组合 400 条、测试每组合 80 条。按组合分层划分验证集。','','平移数字尺寸 14×14，速度每帧均匀采样 1–1.4 像素；左右上下运动采用相同的末帧中心分布（13.5±0.8），避免末帧位置泄露方向；早期帧可能出现数字部分超出画布。逼近从 10×10 连续增至 24×24。背景为空间 Gaussian σ=1.5 平滑噪声，随时间独立于前景漂移，叠加正弦亮度闪烁，背景灰度裁剪为 [0,0.48]，前景最大增加 0.77。','','![样本](../results/stage3b/sample_clips.png)','','V(0)=0；V(t)=0.5V(t−1)+0.5[g M ReLU(V(t−1))+I(t)]。每步注入该帧 L1/L2 采样值，CUDA float32 CSR，batch=256，g=ρ/原始谱半径。矩阵方向与阶段 3 一致。四个网络均只传播一次获得共享的 4,612 维 V(10)，两个独立解码器分别预测数字与运动。随机图直接复用阶段 3 文件。每组传播前三条序列均与 CPU float64 十步逐帧传播交叉核验。','','RidgeClassifier 对每个任务独立从 [0.1,1,10,100,1000] 选择 alpha。StandardScaler 仅在拟合集拟合；验证确定参数后，用全部 20,000 条训练样本重新拟合。调参共享 float64 GPU Gram 矩阵；最终分类器由 sklearn 原生 Cholesky 拟合，保存后回读逐样本核对预测。测试集仅用于最终评价。','','## 五组双任务对照','','| 配置 | 数字验证 | 数字测试 | 运动验证 | 运动测试 |','|---|---:|---:|---:|---:|']
    for r in s['ridge']: lines.append('| '+r['name']+' | '+' | '.join(f"{r['tasks'][t][split+'_accuracy']:.2%}" for t in ['digit','motion'] for split in ['validation','test'])+' |')
    base=s['ridge'][-1]; chosen=next(r for r in s['ridge'] if r['name']==s['best_configuration'])
    lines+=['',f"按四个连接组配置的双任务验证准确率均值选定 `{s['best_configuration']}`。数字测试比末帧像素差 {(chosen['tasks']['digit']['test_accuracy']-base['tasks']['digit']['test_accuracy'])*100:+.2f} 个百分点，运动测试差 {(chosen['tasks']['motion']['test_accuracy']-base['tasks']['motion']['test_accuracy'])*100:+.2f} 个百分点。",'',f"静态末帧运动准确率 {base['tasks']['motion']['test_accuracy']:.2%}，五类均衡机会水平 20%。本生成器四种平移的末帧位置分布相同，末帧不含方向信息；逼近的末帧大小仍包含类别线索，因此五类总体可超过 20%；是否获得时序收益必须以本表实测差异判断。数字与运动特征同时含空间和时序信息，本对照不单独证明网络的生物运动选择性。",'','## 概率解码与细胞类型分析','','最优组的两个 nn.Linear 头独立优化交叉熵加 L2，验证选择 1e-4/1e-3，L-BFGS 强 Wolfe 线搜索，调参最多 300 次、全训练重拟合最多 500 次。导出后使用 NumPy float64 softmax 计算最终指标，并核验 GPU 概率。','']
    for task in ['digit','motion']:
        r=s['probability']['tasks'][task]; lines += [f"- {task}：验证 {r['validation_accuracy']:.2%}，测试 {r['test_accuracy']:.2%}，交叉熵 {r['test_log_loss']:.4f}，L2={r['l2']}；最终迭代 {r['refit']['iterations']}，最大梯度 {r['refit']['max_gradient']:.3g}，触及上限={r['refit']['hit_iteration_limit']}。",'',f'![{task} 混淆矩阵](../results/stage3b/best_{task}_linear_confusion.png)','']
    lines+=['权重以标准化神经元特征为坐标，先跨类别取绝对权重均值，再按细胞类型求和排名。总和受到细胞数量影响，完整 JSON 同时提供数量及每神经元均值；该分析描述线性解码器关联，不等价于因果分工。','', '![细胞类型](../results/stage3b/decoder_celltype_weights.png)','']
    for task in ['digit','motion']:
        lines += [f'### {task} 权重前十细胞类型','','| 类型 | 神经元数 | 绝对权重总和 | 每神经元均值 |','|---|---:|---:|---:|']
        for r in s['celltype_analysis'][task][:10]: lines.append(f"| {r['type']} | {r['count']} | {r['sum_abs_weight']:.4f} | {r['mean_abs_weight']:.4f} |")
    a={r['type'] for r in s['celltype_analysis']['digit'][:10]}; b={r['type'] for r in s['celltype_analysis']['motion'][:10]}
    lines+=['',f"两任务前十类型共有 {len(a&b)} 种；数字独有：{', '.join(sorted(a-b)) or '无'}；运动独有：{', '.join(sorted(b-a)) or '无'}。",'','## 耗时与复现','',f"本次端到端耗时 {s['elapsed_seconds']/60:.2f} 分钟，GPU：{s['device']}。各特征提取耗时："]
    for name,r in s['features'].items(): lines.append(f"- {name}：{r['elapsed_seconds']:.1f} 秒，CPU float64 核验最大误差 {r['float64_max_error']:.3e}。")
    lines+=['',f"五组 Ridge 共 {sum(r['elapsed_seconds'] for r in s['ridge']):.1f} 秒；双概率头 {s['probability']['elapsed_seconds']:.1f} 秒。保护文件哈希核验通过：{s['protected_files_unchanged']}。",'', '在项目目录运行：','','```powershell',"& './.venv-stage3/Scripts/python.exe' './src/run_stage3b_dynamic.py'",'```','','数据和特征缓存按 SHA-256 核验；更改生成/传播实现时需移除对应专用缓存后重跑。原阶段 3 脚本、矩阵和结果未修改。','','## 阶段 4 交付入口','','`results/stage3b/best_decoder.json` 定义特征与两个模型；`best_digit_linear.npz`、`best_motion_linear.npz` 各含 weight、bias、mean、scale、classes、output_indices。相同 V(10) 分别标准化后送入两头，计算 logits=z@weight.T+bias，再分别 softmax。motion classes 顺序 left/right/up/down/looming。所有五组 Ridge 的 joblib 和 NumPy 权重亦已保存。`summary.json` 包含全部指标与调参，`accuracies.csv` 提供五组表格，`*_predictions.npz` 提供测试预测及混淆矩阵。数据源索引、联合均衡计数、训练验证测试索引存于 `data/moving_cluttered/`。']
    (ROOT/'docs/stage3b_dynamic.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':
    with threadpool_limits(limits=4): main()



