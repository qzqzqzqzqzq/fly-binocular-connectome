"""Stage 3C: perspective 3D motion MNIST, shared temporal features, dual linear heads."""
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
OUT=ROOT/'results/stage3c'; DATA=ROOT/'data/moving_3d'; CACHE=ROOT/'data/processed/stage3c_features'
MOTIONS=['approach_3d','recede_3d','orbit_cw','orbit_ccw','flicker_static']; DEVICE='cuda'; SEED=42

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
    yy,xx=np.mgrid[:28,:28]; trajectories=[]; drifts=[]; diagnostics=[]
    for i,(idx,m) in enumerate(zip(ids,motion)):
        base=images[idx].astype(np.float32)/255
        noise=ndimage.gaussian_filter(rng.normal(size=(28,28)),1.5,mode='wrap')
        noise=(noise-noise.min())/(noise.max()-noise.min())*.45
        angle=rng.uniform(0,2*np.pi); speed=rng.uniform(.25,1.0)
        drift=speed*np.array([np.sin(angle),np.cos(angle)])
        phase=rng.uniform(0,2*np.pi); center=rng.uniform(-.22,.22,2)
        z0=rng.uniform(2.3,2.8); depth=rng.uniform(.65,.9)
        tau=np.linspace(0,1,10); xyz=np.zeros((10,3)); xyz[:,2]=z0
        if m in [0,1]:
            xyz[:,2]+= (1 if m==1 else -1)*depth*(tau-.5)
            direction=rng.uniform(0,2*np.pi); travel=rng.uniform(.32,.52)
            xyz[:,:2]=center+(tau[:,None]-.5)*travel*np.array([np.cos(direction),np.sin(direction)])
        elif m in [2,3]:
            theta=phase+(1 if m==2 else -1)*rng.uniform(1.3,1.8)*np.pi*tau
            radius=rng.uniform(.27,.4)
            xyz[:,0]=center[0]+radius*np.cos(theta); xyz[:,1]=center[1]+radius*np.sin(theta)
            xyz[:,2]+= .16*np.sin(theta+phase)
        else:
            xyz[:,:2]=center
        # f=18 pixels; physical digit width=1.8 world units; image y points down.
        uv=13.5+18*xyz[:,:2]/xyz[:,2,None]; sizes=18*1.8/xyz[:,2]
        amplitudes=.78*np.ones(10) if m!=4 else .5+.28*np.sin(phase+2*np.pi*1.5*tau)
        for t in range(10):
            cx,cy=uv[t]; size=sizes[t]
            fg=ndimage.map_coordinates(base,[(yy-cy)*28/size+13.5,(xx-cx)*28/size+13.5],order=1,mode='constant')
            bg=ndimage.map_coordinates(noise,[yy-drift[0]*t,xx-drift[1]*t],order=1,mode='grid-wrap')
            arr[i,t]=np.clip(bg+amplitudes[t]*fg,0,1)
        trajectories.append(xyz); drifts.append(drift)
        diagnostics.append([uv[0,0],uv[0,1],uv[-1,0],uv[-1,1],sizes[0],sizes[-1]])
        if i%4000==0: print('clips',i,flush=True)
    np.savez_compressed(DATA/'geometry.npz',xyz=trajectories,background_drift_yx=drifts,endpoint_geometry=diagnostics)
    arr.flush(); del arr; (DATA/'clips.partial.npy').replace(path)
    np.savez_compressed(DATA/'labels.npz',digit=y,motion=motion,source_indices=ids,train=train,validation=val,test=np.arange(20000,24000))
    info={'seed':42,'shape':[24000,10,28,28],'sha256':digest(path),'mnist':provenance,'unique_source_images':len(set(ids)),'joint_counts_train':np.bincount(y[:20000]*5+motion[:20000],minlength=50).tolist(),'joint_counts_test':np.bincount(y[20000:]*5+motion[20000:],minlength=50).tolist(),'generator_source_sha256':digest(Path(__file__)),'geometry_sha256':digest(DATA/'geometry.npz')}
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

def ridge_small(name,features,labels,outputs):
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

def ridge(name,features,labels,outputs):
    if features.shape[1]<10000: return ridge_small(name,features,labels,outputs)
    result=OUT/(name+'_result.json')
    if result.exists(): return json.loads(result.read_text(encoding='utf8'))
    start=time.perf_counter(); tasks={}; choices={}; checks=[]
    def solve(indices,alphas):
        scaler=StandardScaler().fit(features[indices]); d=features.shape[1]
        gram=torch.zeros((d,d),device=DEVICE,dtype=torch.float64)
        rhs=torch.zeros((d,15),device=DEVICE,dtype=torch.float64)
        target=np.concatenate([2*np.eye(k)[labels[task][indices]]-1 for task,k in [('digit',10),('motion',5)]],axis=1)
        ym=target.mean(0)
        for i in range(0,len(indices),512):
            ids=indices[i:i+512]; x=torch.tensor(scaler.transform(features[ids]),device=DEVICE,dtype=torch.float64)
            y=torch.tensor(target[i:i+512]-ym,device=DEVICE,dtype=torch.float64)
            gram.addmm_(x.T,x); rhs.addmm_(x.T,y)
        del x,y
        solutions={}; old=0.
        for alpha in alphas:
            gram.diagonal().add_(alpha-old); old=alpha
            chol=torch.linalg.cholesky(gram); coef=torch.cholesky_solve(rhs,chol); del chol
            residual=float((gram@coef-rhs).abs().max()/rhs.abs().max()); checks.append(residual)
            assert residual<1e-6
            solutions[alpha]=coef.cpu().numpy()
            del coef
        del gram,rhs; torch.cuda.empty_cache()
        return scaler,ym,solutions
    scaler,ym,solutions=solve(labels['train'],[.1,1.,10.,100.,1000.])
    v=scaler.transform(features[labels['validation']])
    for task,k,startcol in [('digit',10,0),('motion',5,10)]:
        choices[task]=[]
        for alpha,coef in solutions.items():
            pred=(v@coef[:,startcol:startcol+k]+ym[startcol:startcol+k]).argmax(1)
            choices[task].append({'alpha':alpha,'accuracy':float(accuracy_score(labels[task][labels['validation']],pred))})
    del v,solutions
    bests={task:max(rows,key=lambda r:r['accuracy']) for task,rows in choices.items()}
    scaler,ym,solutions=solve(np.arange(20000),sorted({r['alpha'] for r in bests.values()}))
    test=scaler.transform(features[20000:])
    for task,k,startcol in [('digit',10,0),('motion',5,10)]:
        best=bests[task]; coef=solutions[best['alpha']][:,startcol:startcol+k]
        model=RidgeClassifier(alpha=best['alpha']).fit(np.zeros((k,features.shape[1])),np.arange(k))
        model.coef_=coef.T; model.intercept_=ym[startcol:startcol+k]
        pred=model.predict(test); cm=confusion_matrix(labels[task][20000:],pred,labels=np.arange(k))
        path=OUT/f'{name}_{task}_ridge.joblib'; joblib.dump({'scaler':scaler,'classifier':model,'feature_name':name,'output_indices':outputs},path)
        np.testing.assert_array_equal(pred,joblib.load(path)['classifier'].predict(test))
        np.savez_compressed(OUT/f'{name}_{task}_ridge.npz',weight=model.coef_,bias=model.intercept_,mean=scaler.mean_,scale=scaler.scale_,classes=model.classes_,output_indices=outputs)
        np.savez_compressed(OUT/f'{name}_{task}_predictions.npz',prediction=pred,labels=labels[task][20000:],confusion_matrix=cm)
        acc=float(accuracy_score(labels[task][20000:],pred))
        tasks[task]={'alpha':best['alpha'],'validation_accuracy':best['accuracy'],'test_accuracy':acc,'tuning':choices[task],'solver':'CUDA float64 normal equations Cholesky','max_relative_residual':max(checks)}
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
    protected=[ROOT/'src'/f for f in ['visual_dynamics.py','run_stage3.py','run_stage3a_datasets.py','run_stage3b_dynamic.py']]+[ROOT/'data/processed/right_optic_lobe.npz']+[p for folder in ['results/stage3','results/stage3a','results/stage3b','archive'] for p in (ROOT/folder).rglob('*') if p.is_file()]
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in protected if p.is_file()}
    clips,labels,info=dataset(); mapping=pq.read_table(ROOT/'data/processed/input_mapping.parquet'); nodes=pq.read_table(ROOT/'data/processed/nodes.parquet'); outputs=np.flatnonzero(np.asarray(nodes['superclass'].to_pylist())=='visual_projection')
    assert len(outputs)==4612 and len(mapping)==1785
    fig,axes=plt.subplots(5,10,figsize=(18,9),layout='constrained')
    for row,m in enumerate(range(5)):
        idx=np.flatnonzero(labels['motion']==m)[0]
        for t in range(10): axes[row,t].imshow(clips[idx,t],cmap='gray',vmin=0,vmax=1); axes[row,t].axis('off'); axes[row,t].set_title(f'{MOTIONS[m]} t={t+1}',fontsize=8)
    fig.savefig(OUT/'sample_clips_3d.png',dpi=160); plt.close(fig)
    original=sparse.load_npz(ROOT/'data/processed/right_optic_lobe.npz').astype('float64'); previous=json.loads((ROOT/'results/stage3/summary.json').read_text(encoding='utf8'))
    stats={'seed':42,'device':torch.cuda.get_device_name(),'train_count':20000,'fit_count':16000,'validation_count':4000,'test_count':4000,'alpha':.5,'steps':10,'data':info,'features':{},'ridge':[],'selection':'maximum mean digit/motion validation accuracy among four connectome configurations','source_sha256':digest(Path(__file__))}
    fingerprint={'data':info['sha256'],'mapping':digest(ROOT/'data/processed/input_mapping.parquet'),'extract_source':hashlib.sha256(inspect.getsource(extract).encode()).hexdigest()}
    for name,kind,rho in [('real_signed_rho0.95','real_signed',.95),('real_signed_rho1.5','real_signed',1.5),('random_signed_rho0.95','random_signed',.95),('real_excitatory_rho1.5','real_excitatory',1.5)]:
        matrix=sparse.load_npz(ROOT/'results/stage3/random_signed_matrix.npz') if kind=='random_signed' else abs(original) if kind=='real_excitatory' else original
        fp={**fingerprint,'matrix':digest(ROOT/'results/stage3/random_signed_matrix.npz') if kind=='random_signed' else hashes['data/processed/right_optic_lobe.npz'],'kind':kind,'rho':rho}
        features,meta=extract(name,matrix,previous['spectra'][kind]['radius'],rho,clips,mapping,outputs,fp); stats['features'][name]=meta; stats['ridge'].append(ridge(name,features,labels,outputs)); write(OUT/'progress.json',stats)
    pixels=np.asarray(clips[:,-1,mapping['image_row'].to_numpy(),mapping['image_col'].to_numpy()]); np.save(CACHE/'last_frame_pixels.npy',pixels); stats['ridge'].append(ridge('last_frame_pixels',pixels,labels,np.array([],dtype=int)))
    allpixels=np.lib.format.open_memmap(CACHE/'all_frames_pixels.npy',mode='w+',dtype='float32',shape=(24000,17850))
    for i in range(0,24000,256): allpixels[i:i+256]=np.asarray(clips[i:i+256])[:,:,mapping['image_row'].to_numpy(),mapping['image_col'].to_numpy()].reshape(-1,17850)
    allpixels.flush(); stats['ridge'].append(ridge('all_frames_pixels',allpixels,labels,np.array([],dtype=int)))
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
    lines=['# 阶段 3C：三维空间运动与漂移背景','',
    '## 数据与实验方法','',
    '固定种子 42。MNIST 训练源构造 20,000 条视频，数字×运动分层划分 16,000 拟合 / 4,000 验证；MNIST 测试源构造 4,000 条，每组合 80 条。源图像互不重复。每条 10 帧，28×28，float32 [0,1]。',
    '', '真实三维坐标投影 u=13.5+18X/Z，v=13.5+18Y/Z，尺寸=32.4/Z。中心 X/Y 均匀分布于 ±0.22，中心深度 2.3–2.8。逼近/远离采用相反的深度斜率（全程变化 0.65–0.9），横向随机方向移动 0.32–0.52。圆周半径 0.27–0.4，随机初相位，全程转角 1.3π–1.8π，Z 起伏 0.16；图像 y 向下，因此正相位为顺时针。静止类几何固定，前景幅度 0.5+0.28sin(phase+3πτ)。',
    '', '每条独立生成 Gaussian σ=1.5 周期平滑背景，归一化至 [0,0.45]，以独立随机方向和 0.25–1 像素/帧匀速周期漂移。移动类前景幅度 0.78，叠加裁剪。完整 XYZ、背景速度及端点几何保存于 geometry.npz。',
    '', '![样本](../results/stage3c/sample_clips_3d.png)','',
    'V(0)=0，V(t)=0.5V(t−1)+0.5[gMReLU(V(t−1))+I(t)]，g=ρ/原谱半径。CUDA float32 CSR，batch=256，逐帧注入 1,785 维 L1/L2 像素，读出 4,612 维 visual_projection V(10)。真实/随机矩阵复用已有文件。每组与 CPU float64 参考传播核验。',
    '', '两个任务独立 RidgeClassifier；alpha 从 [0.1,1,10,100,1000] 按验证准确率选择。标准化仅拟合集拟合，选参后用全部 20,000 条重拟合。前五组使用 Cholesky，全帧 17,850 维基线以 CUDA float64 分块累计 Gram 矩阵，用 Cholesky 求解相同的 Ridge 正规方程，并导出为 sklearn RidgeClassifier；检查相对方程残差小于 1e-6。全帧按时间先后拼接采样像素。',
    '', '## 六组测试结果','', '| 配置 | 数字验证 | 数字测试 | 运动验证 | 运动测试 |','|---|---:|---:|---:|---:|']
    for r in s['ridge']: lines.append('| '+r['name']+' | '+' | '.join(f"{r['tasks'][t][split+'_accuracy']:.2%}" for t in ['digit','motion'] for split in ['validation','test'])+' |')
    chosen=next(r for r in s['ridge'] if r['name']==s['best_configuration'])
    baseline=s['ridge'][-1]
    lines += ['', '相对全帧像素基线，最优真实连接组的数字与运动测试准确率分别提高 '+ ' / '.join(f"{(chosen['tasks'][t]['test_accuracy']-baseline['tasks'][t]['test_accuracy'])*100:.2f}" for t in ['digit','motion'])+' 个百分点。真实有符号 ρ=0.95 与随机同谱半径的差异较小，ρ=1.5 真实组更强；因此优势同时涉及拓扑、符号与增益条件，不能全部归于真实拓扑。']
    lines += ['',f"仅按四组连接组的两任务验证均值选择 {s['best_configuration']}，测试集不参与选择。",'', '随机位置不能保证单帧完全无类别线索：逼近/远离的端点尺寸分布不同，静止闪烁类亮度也不同。因此末帧和全帧基线用于量化这些线索，不能仅凭高于机会水平的准确率宣称实现了运动分离。背景独立漂移检验该干扰条件下的解码能力，不等价于已证明因果的前景背景分离机制。','', '## 最优连接组双线性概率头','', '两个 nn.Linear 独立交叉熵训练，验证选择 L2=1e-4/1e-3，LBFGS 调参最多 300 次，重拟合最多 500 次。导出 NumPy 概率与 GPU 输出交叉核验。','']
    for task in ['digit','motion']:
        r=s['probability']['tasks'][task]
        lines += [f"{task}：验证 {r['validation_accuracy']:.2%}，测试 {r['test_accuracy']:.2%}，log loss={r['test_log_loss']:.4f}，迭代={r['refit']['iterations']}，最大梯度={r['refit']['max_gradient']:.3g}，达到迭代上限={r['refit']['hit_iteration_limit']}。",'',f'![Ridge {task}](../results/stage3c/{s["best_configuration"]}_{task}_confusion.png)','',f'![概率头 {task}](../results/stage3c/best_{task}_linear_confusion.png)','']
    lines += ['## 细胞类型权重分工','', '标准化特征坐标下跨类别平均绝对权重，再按类型求和；总权重受细胞数量影响，另列每神经元均值。权重描述解码关联，不是因果贡献。','', '![权重](../results/stage3c/decoder_celltype_weights.png)','']
    for task in ['digit','motion']:
        lines += [f'### {task}','','| 类型 | 数量 | 权重总和 | 每神经元均值 |','|---|---:|---:|---:|']
        for r in s['celltype_analysis'][task][:10]: lines.append(f"| {r['type']} | {r['count']} | {r['sum_abs_weight']:.4f} | {r['mean_abs_weight']:.4f} |")
    a={r['type'] for r in s['celltype_analysis']['digit'][:10]}; b={r['type'] for r in s['celltype_analysis']['motion'][:10]}
    lines += ['',f"前十类型交集 {len(a&b)} 种；数字独有：{', '.join(sorted(a-b))}；运动独有：{', '.join(sorted(b-a))}。",'', '## 数值核验、耗时与复现','',f"GPU {s['device']}；最终运行耗时 {s['elapsed_seconds']/60:.2f} 分钟（复用此前生成的数据与五组结果；各阶段实测耗时另列，首次 CPU 全帧尝试日志见 initial_run.log）。保护文件逐文件 SHA-256 核验：{s['protected_files_unchanged']}。"]
    for name,r in s['features'].items(): lines.append(f"- {name}：传播 {r['elapsed_seconds']:.1f} 秒，float64 参考最大误差 {r['float64_max_error']:.3e}。")
    lines += ['',f"Ridge 合计 {sum(r['elapsed_seconds'] for r in s['ridge']):.1f} 秒，概率头 {s['probability']['elapsed_seconds']:.1f} 秒。",'', '运行 `.venv-stage3/Scripts/python.exe src/run_stage3c_3d_motion.py`。数据与网络特征缓存均检查 SHA-256。更改生成器后需清除专用缓存重新运行。','', '## 阶段 4 接口','', '`results/stage3c/best_decoder.json` 提供动力学、特征及类别顺序。两个 best_*_linear.npz 含 weight、bias、mean、scale、classes、output_indices；同一 V(10) 分别计算 z=(feature−mean)/scale，logits=z@weight.T+bias，再 softmax。所有六组 Ridge 权重、测试预测与混淆矩阵亦已保存。summary.json 保存指标、调参、数值误差和类型分析，accuracies.csv 提供对照表。']
    (ROOT/'docs/stage3c_3d_motion.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':
    with threadpool_limits(limits=4): main()
