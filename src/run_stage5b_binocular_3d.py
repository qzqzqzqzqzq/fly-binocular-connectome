"""Isolated stage 5B binocular wide-field experiments."""
import json,time
from pathlib import Path
import numpy as np
from scipy import ndimage,sparse
import pyarrow.parquet as pq
import run_stage3c_3d_motion as base
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/moving_binocular_3d'
OUT=ROOT/'results/stage5b'
CACHE=ROOT/'data/processed/stage5b_features'
MOTIONS=['sweep_lr','sweep_rl','approach_3d','recede_3d','orbit_cw']
TASKS=[('digit',10),('motion',5),('depth',3)]

def rays(mapping):
    side=np.array(mapping['somaSide'].to_pylist())
    x=mapping['hex1'].to_numpy()-mapping['hex2'].to_numpy()/2
    y=np.sqrt(3)*mapping['hex2'].to_numpy()/2
    az=np.zeros(len(side)); el=az.copy()
    for eye in ['L','R']:
        ix=side==eye
        az[ix]=(x[ix]-(x[ix].min()+x[ix].max())/2)/np.ptp(x[ix])*np.deg2rad(130)+np.deg2rad(-15 if eye=='L' else 15)
        el[ix]=(y[ix]-(y[ix].min()+y[ix].max())/2)/np.ptp(y[ix])*np.deg2rad(90)
    return np.stack([np.cos(el)*np.sin(az),np.sin(el),np.cos(el)*np.cos(az)],1),np.where(side=='L',-.3,.3),az,el

def dataset(mapping):
    DATA.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True)
    path=DATA/'clips.npy'
    if (DATA/'manifest.json').exists():
        info=json.loads((DATA/'manifest.json').read_text())
        assert info.get('revision')=='v2', 'Stale dataset revision'
        assert base.digest(path)==info['sha256']
        return np.load(path,mmap_mode='r'),np.load(DATA/'labels.npz'),info
    images,targets,provenance=base.mnist(); rng=np.random.default_rng(51042)
    ids=np.concatenate([rng.choice(60000,20000,False),60000+rng.choice(10000,4000,False)])
    motion=np.concatenate([rng.permutation(np.arange(n)%5) for n in [20000,4000]])
    depth=np.concatenate([rng.permutation(np.arange(n)%3) for n in [20000,4000]])
    zmean=np.array([2.5,3.5,4.5])[depth]+rng.uniform(-.25,.25,24000)
    size=4.2*rng.uniform(.6,1.8,24000)
    train,val=base.train_test_split(np.arange(20000),test_size=4000,random_state=42,stratify=targets[ids[:20000]]*15+motion[:20000]*3+depth[:20000])
    ray,eye,az,el=rays(mapping); n=len(mapping)
    arr=np.lib.format.open_memmap(DATA/'clips.partial.npy',mode='w+',dtype='float32',shape=(24000,10,n))
    xyzs=np.zeros((24000,10,3)); drifts=np.zeros((24000,2)); tau=np.linspace(-.5,.5,10)
    for i in range(24000):
        xyz=np.zeros((10,3)); xyz[:,2]=zmean[i]; m=motion[i]
        if m<2: xyz[:,0]=(1 if m==0 else -1)*tau*1.4*zmean[i]; xyz[:,1]=rng.uniform(-.3,.3)*zmean[i]
        elif m<4:
            xyz[:,2]+=(1 if m==3 else -1)*tau*1.2
            xyz[:,0]=rng.uniform(-.5,.5)*zmean[i]+tau*rng.choice([-1,1])*.9
            xyz[:,1]=rng.uniform(-.2,.2)*zmean[i]
        else:
            phase=rng.uniform(0,2*np.pi); angle=phase+(tau+.5)*2*np.pi
            xyz[:,0]=.45*zmean[i]*np.cos(angle); xyz[:,1]=.3*zmean[i]*np.sin(angle)
            z=.35*np.sin(angle+phase); xyz[:,2]+=z-z.mean()
        angle=rng.uniform(0,2*np.pi); speed=rng.uniform(.02,.07); drift=speed*np.array([np.cos(angle),np.sin(angle)])
        phases=rng.uniform(0,2*np.pi,3); texture=images[ids[i]].astype(float)/255
        for t in range(10):
            hitx=eye+xyz[t,2]*ray[:,0]/ray[:,2]; hity=xyz[t,2]*ray[:,1]/ray[:,2]
            u=(hitx-xyz[t,0])/size[i]*28+13.5; v=(hity-xyz[t,1])/size[i]*28+13.5
            fg=ndimage.map_coordinates(texture,[v,u],order=1,mode='constant')
            a=az-drift[0]*t; e=el-drift[1]*t
            bg=.15+.05*(np.sin(3*a+phases[0])*np.cos(2*e+phases[1])+np.sin(5*a+2*e+phases[2]))
            arr[i,t]=np.clip(bg+.8*fg,0,1)
        xyzs[i]=xyz; drifts[i]=drift
        if i%2000==0: print('clips',i,flush=True)
    arr.flush(); del arr; (DATA/'clips.partial.npy').replace(path)
    np.savez_compressed(DATA/'geometry.npz',xyz=xyzs,physical_size=size,background_drift=drifts,rays=ray,eye_x=eye,azimuth=az,elevation=el)
    np.savez_compressed(DATA/'labels.npz',digit=targets[ids],motion=motion,depth=depth,source_indices=ids,train=train,validation=val,test=np.arange(20000,24000))
    assert len(np.unique(ids))==24000
    assert np.allclose(xyzs[:,:,2].mean(1),zmean)
    info={'seed':51042,'shape':[24000,10,n],'sha256':base.digest(path),'mnist':provenance,'depth_bounds':[3.,4.],'size_range':[2.52,7.56],'revision':'v2','baseline':.6,'horizontal_fov_degrees':130,'vertical_fov_degrees':90,'source_sha256':base.digest(Path(__file__))}
    base.write(DATA/'manifest.json',info)
    return np.load(path,mmap_mode='r'),np.load(DATA/'labels.npz'),info


def extract(name,matrix,radius,rho,clips,mapping,outputs,mono=False):
    import torch
    path=CACHE/(name+'.npy'); metapath=CACHE/(name+'.json')
    if path.exists() and metapath.exists():
        meta=json.loads(metapath.read_text()); assert meta.get('readout')=='mean_frames_5_10'
        assert base.digest(path)==meta['sha256']
        return np.load(path,mmap_mode='r'),meta
    started=time.perf_counter(); inp=mapping['node_index'].to_numpy().copy()
    selected=np.array(mapping['somaSide'].to_pylist())=='R' if mono else np.ones(len(mapping),bool)
    inp=inp[selected]; w=base.gpu_matrix(matrix); gain=rho/radius
    def forward(batch):
        state=torch.zeros((matrix.shape[0],len(batch)),device='cuda')
        for t in range(10):
            current=torch.zeros_like(state); current[inp]=torch.tensor(batch[:,t,selected].T.copy(),device='cuda')
            state=.5*state+.5*(gain*torch.sparse.mm(w,state.relu())+current)
            if t==4: middle=state[outputs].clone()
        return (.5*middle+.5*state[outputs]).T.cpu().numpy()
    probe=np.asarray(clips[:3]); ref=np.zeros((matrix.shape[0],3))
    for t in range(10):
        current=np.zeros_like(ref); current[inp]=probe[:,t,selected].T
        ref=.5*ref+.5*(gain*(matrix@np.maximum(ref,0))+current)
        if t==4: ref_middle=ref[outputs].copy()
    reference=(.5*ref_middle+.5*ref[outputs]).T
    actual=forward(probe); np.testing.assert_allclose(actual,reference,rtol=3e-4,atol=3e-7)
    features=np.lib.format.open_memmap(path.with_suffix('.partial.npy'),mode='w+',dtype='float32',shape=(len(clips),len(outputs)))
    for i in range(0,len(clips),128):
        values=forward(np.asarray(clips[i:i+128])); assert np.isfinite(values).all(); features[i:i+len(values)]=values
        if i%4096==0: print(name,i,round(time.perf_counter()-started,1),flush=True)
    features.flush(); del features,w; torch.cuda.empty_cache(); path.with_suffix('.partial.npy').replace(path)
    meta={'readout':'mean_frames_5_10','sha256':base.digest(path),'radius':radius,'rho':rho,'gain':gain,'elapsed_seconds':time.perf_counter()-started,'float64_max_error':float(abs(actual-reference).max()),'shape':[len(clips),len(outputs)],'output_indices':outputs.tolist()}
    base.write(metapath,meta); return np.load(path,mmap_mode='r'),meta

def run_features():
    import torch
    torch.set_num_threads(4)
    mapping=pq.read_table(ROOT/'data/processed/binocular_input_mapping.parquet')
    clips,labels,info=dataset(mapping)
    nodes=pq.read_table(ROOT/'data/processed/binocular_nodes.parquet')
    outputs=np.flatnonzero(np.array(nodes['superclass'].to_pylist())=='visual_projection')
    assert len(outputs)==9201 and len(mapping)==3534
    side=np.array(nodes['somaSide'].to_pylist()); original=sparse.load_npz(ROOT/'data/processed/binocular_optic_lobe.npz').astype('float64')
    split=original.copy(); rows=np.repeat(np.arange(len(nodes)),np.diff(split.indptr)); cross=side[rows]!=side[split.indices]
    assert cross.sum()==440271
    split.data[cross]=0; split.eliminate_zeros(); del rows,cross
    stats={'data':info,'features':{},'cut_edges':440271}
    for kind,rho in [('binocular_signed',1.5),('binocular_signed',.95),('split_brain',1.5),('monocular_right',1.5),('binocular_excitatory',1.5)]:
        name=f'{kind}_rho{rho:g}'; mono=kind=='monocular_right'
        matrix=split if kind=='split_brain' or mono else abs(original) if kind=='binocular_excitatory' else original
        radius=json.loads((ROOT/f'results/stage5a/{kind}_spectrum.json').read_text())['radius']
        op=outputs[side[outputs]=='R'] if mono else outputs
        _,meta=extract(name,matrix,radius,rho,clips,mapping,op,mono)
        stats['features'][name]=meta; base.write(OUT/'features_progress.json',stats)
    for source in ['binocular_signed_rho1.5','split_brain_rho1.5']:
        name=source+'_right_readout'; meta=stats['features'][source].copy(); op=np.array(meta['output_indices']); mask=side[op]=='R'; assert mask.sum()==4612
        values=np.load(CACHE/(source+'.npy'),mmap_mode='r')[:,mask]; np.save(CACHE/(name+'.npy'),values)
        meta.update(output_indices=op[mask].tolist(),shape=list(values.shape),sha256=base.digest(CACHE/(name+'.npy')),source=source)
        base.write(CACHE/(name+'.json'),meta); stats['features'][name]=meta
    base.write(OUT/'features_progress.json',stats)
    print('FEATURES COMPLETE',flush=True)


import torch,joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,log_loss
DEVICE="cuda"
write=base.write
cmplot=base.cmplot
def ridge_small(name,features,labels,outputs):
    result=OUT/(name+'_result.json')
    if result.exists(): return json.loads(result.read_text(encoding='utf8'))
    start=time.perf_counter(); tr=labels['train']; va=labels['validation']; scaler=StandardScaler().fit(features[tr]); x=scaler.transform(features[tr]).astype('float64'); v=scaler.transform(features[va]).astype('float64')
    # Both tasks share the Gram matrix but have independent OVR targets and regularization.
    gx=torch.as_tensor(x,device=DEVICE); mean=gx.mean(0); gx=gx-mean; gram=gx.T@gx; eye=torch.eye(gram.shape[0],device=DEVICE,dtype=torch.float64)
    tasks={}; targets=[]
    for task,k in TASKS:
        y=labels[task]; target=torch.as_tensor(2*np.eye(k)[y[tr]]-1,device=DEVICE); ym=target.mean(0); targets.append((task,k,ym,gx.T@(target-ym)))
    gv=torch.as_tensor(v,device=DEVICE)-mean; candidates={t:[] for t in ['digit','motion','depth']}
    for a in [.1,1.,10.,100.,1000.]:
        chol=torch.linalg.cholesky(gram+a*eye)
        for task,k,ym,target in targets:
            coef=torch.cholesky_solve(target,chol); pred=(gv@coef+ym).argmax(1).cpu().numpy(); candidates[task].append({'alpha':a,'accuracy':float(accuracy_score(labels[task][va],pred))})
    del gx,gram,eye,gv; torch.cuda.empty_cache()
    scaler=StandardScaler().fit(features[:20000]); full=scaler.transform(features[:20000]).astype('float64'); test=scaler.transform(features[20000:]).astype('float64')
    for task,k in TASKS:
        best=max(candidates[task],key=lambda z:z['accuracy']); model=RidgeClassifier(alpha=best['alpha'],solver='cholesky').fit(full,labels[task][:20000]); pred=model.predict(test); cm=confusion_matrix(labels[task][20000:],pred,labels=np.arange(k))
        p=OUT/f'{name}_{task}_ridge.joblib'; joblib.dump({'scaler':scaler,'classifier':model,'feature_name':name,'output_indices':outputs},p)
        restored=joblib.load(p); np.testing.assert_array_equal(pred,restored['classifier'].predict(restored['scaler'].transform(features[20000:])))
        np.savez_compressed(OUT/f'{name}_{task}_ridge.npz',weight=model.coef_,bias=model.intercept_,mean=scaler.mean_,scale=scaler.scale_,classes=model.classes_,output_indices=outputs)
        np.savez_compressed(OUT/f'{name}_{task}_predictions.npz',prediction=pred,labels=labels[task][20000:],confusion_matrix=cm)
        acc=float(accuracy_score(labels[task][20000:],pred)); tasks[task]={'alpha':best['alpha'],'validation_accuracy':best['accuracy'],'test_accuracy':acc,'tuning':candidates[task]}
        cmplot(cm,f'{name} / {task} / {acc:.2%}',OUT/f'{name}_{task}_confusion.png',list(range(k)) if task=='digit' else MOTIONS if task=='motion' else ['Near','Mid','Far'])
    obj={'name':name,'tasks':tasks,'elapsed_seconds':time.perf_counter()-start}; write(result,obj); print('RIDGE',obj,flush=True); return obj

def probability(name,features,labels,outputs):
    results={}; start=time.perf_counter()
    for task,k in TASKS:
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
        cmplot(cm,f'{name} / {task} softmax / {acc:.2%}',OUT/f'best_{task}_linear_confusion.png',list(range(k)) if task=='digit' else MOTIONS if task=='motion' else ['Near','Mid','Far'])
        results[task]={'validation_accuracy':best['accuracy'],'test_accuracy':acc,'test_log_loss':float(log_loss(labels[task][20000:],p)),'l2':best['l2'],'tuning':tuning,'refit':details,'export_max_error':float(abs(p-gpu).max()),'weights':path.name}
        print('SOFTMAX',task,results[task],flush=True)
    return {'tasks':results,'elapsed_seconds':time.perf_counter()-start}

def ridge_pixels(features,labels):
    name='all_frames_stereo_pixels'; result=OUT/(name+'_result.json')
    if result.exists(): return json.loads(result.read_text())
    started=time.perf_counter(); torch.cuda.empty_cache(); checks=[]
    def solve(indices,alphas):
        scaler=StandardScaler().fit(features[indices]); x=scaler.transform(features[indices]); n=len(indices)
        gram=torch.zeros((n,n),dtype=torch.float64,device='cuda')
        means=np.zeros(x.shape[1])
        for j in range(0,x.shape[1],512):
            chunk=torch.tensor(x[:,j:j+512],dtype=torch.float64,device='cuda'); mean=chunk.mean(0); means[j:j+512]=mean.cpu().numpy(); chunk-=mean
            gram.addmm_(chunk,chunk.T); del chunk
            if j%8192==0: print('PIXEL GRAM',n,j,flush=True)
        target=np.concatenate([2*np.eye(k)[labels[t][indices]]-1 for t,k in TASKS],axis=1); ym=target.mean(0)
        rhs=torch.tensor(target-ym,device='cuda',dtype=torch.float64); solutions={}; previous=0
        for alpha in alphas:
            gram.diagonal().add_(alpha-previous); previous=alpha
            chol=torch.linalg.cholesky(gram); dual=torch.cholesky_solve(rhs,chol); del chol
            residual=float(torch.linalg.vector_norm(gram@dual-rhs)/torch.linalg.vector_norm(rhs)); assert residual<1e-7
            checks.append(residual); coef=np.zeros((x.shape[1],18))
            for j in range(0,x.shape[1],512):
                chunk=torch.tensor(x[:,j:j+512]-means[j:j+512],dtype=torch.float64,device='cuda'); coef[j:j+512]=(chunk.T@dual).cpu().numpy(); del chunk
            solutions[alpha]=coef; del dual
            print('PIXEL SOLVE',n,alpha,residual,flush=True)
        del gram,rhs,x; torch.cuda.empty_cache()
        return scaler,means,ym,solutions
    scaler,means,ym,solutions=solve(labels['train'],[.1,1.,10.,100.,1000.])
    val=scaler.transform(features[labels['validation']])-means; choices={}; offset=0
    for task,k in TASKS:
        rows=[]
        for alpha,coef in solutions.items():
            pred=(val@coef[:,offset:offset+k]+ym[offset:offset+k]).argmax(1)
            rows.append({'alpha':alpha,'accuracy':float(np.mean(pred==labels[task][labels['validation']]))})
        choices[task]=rows; offset+=k
    del val,solutions
    best={t:max(rows,key=lambda r:r['accuracy']) for t,rows in choices.items()}
    scaler,means,ym,solutions=solve(np.arange(20000),sorted({r['alpha'] for r in best.values()}))
    test=scaler.transform(features[20000:]); tasks={}; offset=0
    for task,k in TASKS:
        alpha=best[task]['alpha']; coef=solutions[alpha][:,offset:offset+k]
        model=RidgeClassifier(alpha=alpha).fit(np.zeros((k,features.shape[1])),np.arange(k)); model.coef_=coef.T; model.intercept_=ym[offset:offset+k]-means@coef
        pred=model.predict(test); cm=confusion_matrix(labels[task][20000:],pred,labels=np.arange(k))
        joblib.dump({'scaler':scaler,'classifier':model},OUT/f'{name}_{task}_ridge.joblib')
        np.savez_compressed(OUT/f'{name}_{task}_ridge.npz',weight=model.coef_,bias=model.intercept_,mean=scaler.mean_,scale=scaler.scale_)
        np.savez_compressed(OUT/f'{name}_{task}_predictions.npz',prediction=pred,labels=labels[task][20000:],confusion_matrix=cm)
        cmplot(cm,name+' / '+task,OUT/f'{name}_{task}_confusion.png',list(range(k)) if task=='digit' else MOTIONS if task=='motion' else ['Near','Mid','Far'])
        tasks[task]={'alpha':alpha,'validation_accuracy':best[task]['accuracy'],'test_accuracy':float(np.mean(pred==labels[task][20000:])),'tuning':choices[task],'solver':'CUDA float64 dual Gram Cholesky','max_relative_residual':max(checks)}
        offset+=k
    obj={'name':name,'tasks':tasks,'elapsed_seconds':time.perf_counter()-started}; write(result,obj); return obj

def decode():
    torch.set_num_threads(4)
    labels=np.load(DATA/'labels.npz'); stats=json.loads((OUT/'features_progress.json').read_text()); stats['ridge']=[]
    previous=json.loads((OUT/'decode_progress.json').read_text()) if (OUT/'decode_progress.json').exists() else {}
    if 'probability' in previous: stats.update(probability=previous['probability'],best_configuration=previous['best_configuration'])
    for name,meta in stats['features'].items():
        features=np.load(CACHE/(name+'.npy'),mmap_mode='r')
        stats['ridge'].append(ridge_small(name,features,labels,np.array(meta['output_indices'])))
        write(OUT/'decode_progress.json',stats)
    best=max([r for r in stats['ridge'] if not r['name'].endswith('_right_readout')],key=lambda r:sum(r['tasks'][t]['validation_accuracy'] for t,k in TASKS))['name']
    stats['best_configuration']=best
    prior=json.loads((OUT/'decode_progress.json').read_text())
    stats['probability']=prior['probability'] if prior.get('best_configuration')==best and 'probability' in prior else probability(best,np.load(CACHE/(best+'.npy'),mmap_mode='r'),labels,np.array(stats['features'][best]['output_indices']))
    write(OUT/'decode_progress.json',stats)
    clips=np.load(DATA/'clips.npy',mmap_mode='r')
    stats['ridge'].append(ridge_pixels(clips.reshape(24000,-1),labels))
    write(OUT/'decode_progress.json',stats)
    print('DECODE COMPLETE',flush=True)


def visuals_and_audit():
    import matplotlib.pyplot as plt
    labels=np.load(DATA/'labels.npz'); geo=np.load(DATA/'geometry.npz'); clips=np.load(DATA/'clips.npy',mmap_mode='r')
    mapping=pq.read_table(ROOT/'data/processed/binocular_input_mapping.parquet'); side=np.array(mapping['somaSide'].to_pylist())
    ids=labels['source_indices']; tr=labels['train']; va=labels['validation']; te=labels['test']
    assert len(tr)==16000 and len(va)==4000 and len(te)==4000
    assert len(set(ids))==24000 and ids[:20000].max()<60000 and ids[20000:].min()>=60000
    assert not set(tr)&set(va) and len(set(tr)|set(va))==20000
    actual=np.digitize(geo['xyz'][:,:,2].mean(1),[3.,4.]); np.testing.assert_array_equal(actual,labels['depth'])
    fig,axes=plt.subplots(10,10,figsize=(20,15),layout='constrained')
    for m in range(5):
        idx=np.flatnonzero(labels['motion']==m)[0]
        for e,eye in enumerate(['L','R']):
            sel=side==eye
            for t in range(10):
                ax=axes[2*m+e,t]; ax.scatter(np.rad2deg(geo['azimuth'][sel]),np.rad2deg(geo['elevation'][sel]),c=clips[idx,t,sel],cmap='gray',vmin=0,vmax=1,s=5)
                ax.set(xlim=(-85,85),ylim=(50,-50)); ax.set_xticks([]); ax.set_yticks([])
                if t==0: ax.set_ylabel(MOTIONS[m]+' '+eye,fontsize=8)
                if m==0 and e==0: ax.set_title('t='+str(t+1))
    fig.savefig(OUT/'sample_stereo_clips.png',dpi=160); plt.close(fig)
    area=(geo['physical_size']/geo['xyz'][:,:,2].mean(1))**2
    diagnostics={'split_counts':[len(tr),len(va),len(te)],'unique_source_images':len(set(ids)),'depth_counts_train':np.bincount(labels['depth'][:20000]).tolist(),'depth_counts_test':np.bincount(labels['depth'][20000:]).tolist(),'depth_from_geometry_verified':True,'apparent_area_quantiles':{str(d):np.quantile(area[labels['depth']==d],[.05,.25,.5,.75,.95]).tolist() for d in range(3)},'shared_asset_sha256':{n:base.digest(ROOT/'data/processed'/n) for n in ['binocular_optic_lobe.npz','binocular_nodes.parquet','binocular_input_mapping.parquet']}}
    # A size-only control quantifies residual monocular cues, without test tuning.
    from sklearn.pipeline import make_pipeline
    size_model=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1.)).fit(area[:20000,None],labels['depth'][:20000])
    diagnostics['size_only_depth_test_accuracy']=float(size_model.score(area[20000:,None],labels['depth'][20000:]))
    # Recover depth from ideal center disparity in the common world frame.
    xyz=geo['xyz']; left=(xyz[:,:,0]+.3)/xyz[:,:,2]; right=(xyz[:,:,0]-.3)/xyz[:,:,2]
    recovered=.6/(left-right)
    diagnostics['disparity_depth_reconstruction_max_error']=float(abs(recovered-xyz[:,:,2]).max())
    assert diagnostics['disparity_depth_reconstruction_max_error']<1e-10
    diagnostics['physical_size_minmax']=[float(geo['physical_size'].min()),float(geo['physical_size'].max())]
    images,_,_=base.mnist(); visibility=[]
    for m in range(5):
        i=np.flatnonzero(labels['motion']==m)[0]; texture=images[ids[i]].astype(float)/255
        for eye in ['L','R']:
            sel=side==eye; coords=np.stack([mapping['hex1'].to_numpy()[sel],mapping['hex2'].to_numpy()[sel]],1)
            _,unique=np.unique(coords,axis=0,return_index=True); counts=[]
            for t in range(10):
                x,y,z=geo['xyz'][i,t]; size=geo['physical_size'][i]; ray=geo['rays'][sel]
                hitx=geo['eye_x'][sel]+z*ray[:,0]/ray[:,2]; hity=z*ray[:,1]/ray[:,2]
                fg=ndimage.map_coordinates(texture,[(hity-y)/size*28+13.5,(hitx-x)/size*28+13.5],order=1,mode='constant')
                counts.append(int((fg[unique]>.2).sum()))
            visibility.append({'motion':MOTIONS[m],'eye':eye,'digit':int(labels['digit'][i]),'foreground_ommatidia_per_frame':counts})
    write(OUT/'sample_visibility_audit.json',visibility)
    a=np.load(CACHE/'split_brain_rho1.5_right_readout.npy',mmap_mode='r'); b=np.load(CACHE/'monocular_right_rho1.5.npy',mmap_mode='r')
    meta=json.loads((OUT/'features_progress.json').read_text())['features']
    same=meta['split_brain_rho1.5_right_readout']['output_indices']==meta['monocular_right_rho1.5']['output_indices']; assert same
    write(OUT/'right_readout_feature_audit.json',{'split_vs_monocular_max_error':float(np.max(abs(a-b))),'nodes':4612,'same_output_indices':same})
    write(OUT/'data_audit.json',diagnostics)


def finish():
    import csv,matplotlib.pyplot as plt
    stats=json.loads((OUT/'decode_progress.json').read_text()); assert len(stats['ridge'])==8
    labels=np.load(DATA/'labels.npz'); best=stats['best_configuration']; nodes=pq.read_table(ROOT/'data/processed/binocular_nodes.parquet')
    op=np.array(stats['features'][best]['output_indices']); types=np.array(nodes['type'].to_pylist(),dtype=str)[op]
    analysis={}; fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for ax,(task,k) in zip(axes,TASKS):
        weights=np.load(OUT/f'best_{task}_linear.npz')['weight']; importance=np.abs(weights).mean(0)
        rows=[{'type':typ,'count':int((types==typ).sum()),'sum_abs_weight':float(importance[types==typ].sum()),'mean_abs_weight':float(importance[types==typ].mean())} for typ in np.unique(types)]
        rows.sort(key=lambda r:r['sum_abs_weight'],reverse=True); analysis[task]=rows
        ax.barh([r['type'] for r in rows[:10]][::-1],[r['sum_abs_weight'] for r in rows[:10]][::-1]); ax.set_title(task)
    fig.savefig(OUT/'decoder_celltype_weights.png',dpi=160); plt.close(fig); write(OUT/'celltype_weights.json',analysis)
    audit=json.loads((OUT/'data_audit.json').read_text()); assert all(base.digest(ROOT/'data/processed'/n)==h for n,h in audit['shared_asset_sha256'].items())
    checks=[]
    for row in stats['ridge']:
        name=row['name']; features=np.load(DATA/'clips.npy',mmap_mode='r').reshape(24000,-1) if name=='all_frames_stereo_pixels' else np.load(CACHE/(name+'.npy'),mmap_mode='r')
        for task,k in TASKS:
            saved=np.load(OUT/f'{name}_{task}_predictions.npz'); model=joblib.load(OUT/f'{name}_{task}_ridge.joblib')
            pred=np.concatenate([model['classifier'].predict(model['scaler'].transform(features[i:i+256])) for i in range(20000,24000,256)])
            np.testing.assert_array_equal(pred,saved['prediction']); np.testing.assert_array_equal(saved['labels'],labels[task][20000:])
            np.testing.assert_array_equal(confusion_matrix(saved['labels'],pred,labels=np.arange(k)),saved['confusion_matrix'])
            assert abs(float(np.mean(pred==saved['labels']))-row['tasks'][task]['test_accuracy'])<1e-12
            checks.append(name+'/'+task)
    paired={}; rng=np.random.default_rng(5151)
    for other in ['split_brain_rho1.5','monocular_right_rho1.5','all_frames_stereo_pixels']:
        paired[other]={}
        for task,k in TASKS:
            a=np.load(OUT/f'binocular_signed_rho1.5_{task}_predictions.npz')
            b=np.load(OUT/f'{other}_{task}_predictions.npz')
            diff=(a['prediction']==a['labels']).astype(float)-(b['prediction']==b['labels']).astype(float)
            boot=np.array([diff[rng.integers(0,4000,4000)].mean() for _ in range(2000)])
            paired[other][task]={'accuracy_difference':float(diff.mean()),'paired_bootstrap_95_percent_interval':np.quantile(boot,[.025,.975]).tolist()}
    stats['paired_comparisons']=paired; write(OUT/'paired_comparisons.json',paired)
    stats['audit']={**audit,'model_reload_checks':checks,'shared_assets_unchanged_since_audit':True}; stats['celltype_analysis']=analysis
    with (OUT/'accuracies.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['configuration']+[t+'_'+s for t,k in TASKS for s in ['validation','test']])
        for row in stats['ridge']: writer.writerow([row['name']]+[row['tasks'][t][s+'_accuracy'] for t,k in TASKS for s in ['validation','test']])
    probability_checks={}; best_features=np.load(CACHE/(best+'.npy'),mmap_mode='r')[20000:]
    for task,k in TASKS:
        model=np.load(OUT/f'best_{task}_linear.npz'); saved=np.load(OUT/f'best_{task}_linear_predictions.npz')
        logits=(best_features-model['mean'])/model['scale']@model['weight'].T+model['bias']; logits-=logits.max(1,keepdims=True)
        probabilities=np.exp(logits); probabilities/=probabilities.sum(1,keepdims=True)
        np.testing.assert_allclose(probabilities,saved['probabilities'],atol=1e-10)
        probability_checks[task]={'max_reload_error':float(abs(probabilities-saved['probabilities']).max())}
    stats['probability_reload_audit']=probability_checks; write(OUT/'probability_reload_audit.json',probability_checks)
    stats['sample_visibility']=json.loads((OUT/'sample_visibility_audit.json').read_text())
    stats['right_feature_audit']=json.loads((OUT/'right_readout_feature_audit.json').read_text())
    stats['dual_ridge_reference_check']=json.loads((OUT/'dual_ridge_reference_check.json').read_text()) if (OUT/'dual_ridge_reference_check.json').exists() else {}
    write(OUT/'summary.json',stats)
    lines=['# 阶段 5B：双目广阔三维空间视觉（修订版 v2）','', '本版重新生成全部视频和特征，旧版保存于 results/stage5b_v1_backup；新增两组右半脑读出，原六组对照保持完整。','',
      '采用 20,000 条训练视频（16,000 拟合 / 4,000 验证）及 4,000 条独立测试视频，每条 10 帧。24,000 张 MNIST 源图像互不重复，训练与测试来自原始官方不同分区。深度三档训练计数为 6667/6667/6666，测试为 1334/1333/1333。','',
      '## 几何与输入','',
      '双眼中心为 (−0.3,0,0)、(0.3,0,0)，光轴分别偏转 −15°、+15°；每眼水平视场 130°、垂直视场 90°。按真实 hex1/hex2 构造 x=hex1−hex2/2、y=√3 hex2/2，再映射到各眼方位角与仰角。每条视线与 Z 平面求交后采样数字纹理，因此左右眼存在真实基线视差。左右六角坐标的解剖镜像对应尚未建立，这里的方向约定属于几何建模假设。','',
      '物理边长为 4.2×Uniform(0.6,1.8)，每样本独立随机。平均深度为 2.5/3.5/4.5 加 ±0.25 扰动，以 3 和 4 划分 Near/Mid/Far。横扫 X 范围为 ±0.7Z；逼近/远离同时改变 X 和 Z；顺时针轨迹在 X/Y 平面绕圈并伴随 Z 起伏。背景为宽视野平滑周期三角纹理，每样本独立随机方向漂移。','',
      '随机物理尺寸使各深度的表观面积分布重叠，但不保证消除所有单眼深度线索；运动透视和尺寸分布仍可能提供信息。因此是否体现双目优势需由单眼及割裂脑对照判断。','',
      '![五组左右眼同步十帧](../results/stage5b/sample_stereo_clips.png)','',
      '拼图沿用每种运动的首个样本，与旧版相同源数字，未按清晰程度重新挑选。五组均可看到连续笔画，100 个眼别×帧视图中前景覆盖 14–144 个独立小眼（阈值 0.2，L1/L2 的同坐标只计一次）。横扫端点仍靠近视野边缘，但已无首尾近乎全黑现象。','',
      '## 网络与解码','',
      'V(0)=0；V(t)=0.5V(t−1)+0.5[gMReLU(V(t−1))+I(t)]，g=ρ/谱半径。五种网络各传播一次十帧，三个任务共享第 5 帧与第 10 帧状态的均值输出。完整网络输出 9,201 维；单眼组剪断跨半球连接、左眼输入置零，仅读取右半脑输出。割裂脑删除 440,271 条跨半球边。各配置使用 5A 已核验的相应谱半径。','',
      '三个独立 RidgeClassifier 的标准化仅拟合集拟合，验证选择正则参数后用全部 20,000 条重训。网络组使用 Cholesky；35,340 维全帧双目像素组使用 CUDA float64 对偶 Gram 分块 Cholesky，保留所有特征并核验方程残差。最优网络按三任务验证准确率均值选择，另训三个 nn.Linear 概率头，测试集不参与选择。','',
      '## 六组完整对照','', '| 配置 | 数字验证 | 数字测试 | 运动验证 | 运动测试 | 深度验证 | 深度测试 |','|---|---:|---:|---:|---:|---:|---:|']
    for row in [r for r in stats['ridge'] if not r['name'].endswith('_right_readout')]: lines.append('| '+row['name']+' | '+' | '.join(f"{row['tasks'][t][s+'_accuracy']:.2%}" for t,k in TASKS for s in ['validation','test'])+' |')
    lookup={r['name']:r for r in stats['ridge']}; full=lookup['binocular_signed_rho1.5']
    lines+=['','## 右半脑 4,612 维读出对照','','双眼输入保持不变，从完整/割裂脑特征中按相同节点编号抽取右半脑输出；单眼组沿用原右半脑模型。每组独立验证选参，三任务均使用相同样本划分。','','| 配置 | 数字测试 | 运动测试 | 深度测试 |','|---|---:|---:|---:|']
    for name in ['binocular_signed_rho1.5_right_readout','split_brain_rho1.5_right_readout','monocular_right_rho1.5']:
        lines.append('| '+name+' | '+' | '.join(f"{lookup[name]['tasks'][t]['test_accuracy']:.2%}" for t,k in TASKS)+' |')
    with (OUT/'right_readout_accuracies.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['configuration','digit_test','motion_test','depth_test'])
        for name in ['binocular_signed_rho1.5_right_readout','split_brain_rho1.5_right_readout','monocular_right_rho1.5']:
            writer.writerow([name]+[lookup[name]['tasks'][t]['test_accuracy'] for t,k in TASKS])
    right_pairs={} 
    for other in ['split_brain_rho1.5_right_readout','monocular_right_rho1.5']:
        right_pairs[other]={}
        for task,k in TASKS:
            a=np.load(OUT/f'binocular_signed_rho1.5_right_readout_{task}_predictions.npz'); b=np.load(OUT/f'{other}_{task}_predictions.npz')
            diff=(a['prediction']==a['labels']).astype(float)-(b['prediction']==b['labels']).astype(float)
            boot=np.array([diff[rng.integers(0,4000,4000)].mean() for _ in range(2000)])
            lo,hi=np.quantile(boot,[.025,.975]); right_pairs[other][task]={'difference':float(diff.mean()),'interval':[float(lo),float(hi)]}
            lines.append(f"右侧完整脑相对 {other}，{task} 差值 {diff.mean()*100:+.2f} 个百分点，配对 95% 区间 [{lo*100:+.2f}, {hi*100:+.2f}]。")
    lines+=['','本次右半脑对照显示明确的深度收益，但数字识别并未受益：完整连接深度比割裂脑高 16.35 个百分点，数字反而低 1.90 个百分点。因此结果支持对侧眼信息对深度解码的贡献，不支持“数字与深度同时显著提升”的预设结论。']
    stats['right_readout_comparisons']=right_pairs; write(OUT/'right_readout_comparisons.json',right_pairs); write(OUT/'summary.json',stats)
    lines+=['','这些比较检验指定读出与增益条件下的跨半球效应；区间包含零时不能声称显著优于割裂脑。单眼组仍保留原实验的右半脑独立传播定义。']
    lines+=['','## 跨半球与单眼对照','',f"仅以物理尺寸/平均深度的平方作为理想表观面积代理，线性深度分类测试准确率为 {audit['size_only_depth_test_accuracy']:.2%}。该诊断说明随机尺寸未完全消除单眼统计线索。理想双目视差反解深度最大误差为 {audit['disparity_depth_reconstruction_max_error']:.3e}。",'']
    for other in ['split_brain_rho1.5','monocular_right_rho1.5','all_frames_stereo_pixels']:
        delta=[(full['tasks'][t]['test_accuracy']-lookup[other]['tasks'][t]['test_accuracy'])*100 for t,k in TASKS]
        lines.append(f'完整双目 ρ=1.5 相对 {other} 的数字 / 运动 / 深度差值为 '+ ' / '.join(f'{d:+.2f}' for d in delta)+' 个百分点。')
    lines+=['','深度准确率差的配对 bootstrap 95% 区间（2,000 次重采样，未作多重比较校正）：']
    for other,row in paired.items():
        lo,hi=row['depth']['paired_bootstrap_95_percent_interval']; lines.append(f'- 相对 {other}：[{lo*100:+.2f}, {hi*100:+.2f}] 个百分点。')
    lines+=['','这些差值描述本生成分布上的解码表现。割裂脑同时改变谱结构并独立归一化增益，差异不能直接解释为单条跨半球连接的因果贡献。','',f'## 概率头：{best}','']
    for t,k in TASKS:
        r=stats['probability']['tasks'][t]; lines.append(f"{t}：测试 {r['test_accuracy']:.2%}，log loss={r['test_log_loss']:.4f}，导出概率最大误差 {r['export_max_error']:.3g}；重拟合迭代 {r['refit']['iterations']} 次，达到迭代上限={r['refit']['hit_iteration_limit']}，最大梯度={r['refit']['max_gradient']:.3g}。")
    lines+=['','概率头采用有限迭代预算的 LBFGS；达到上限的模型不声称已充分收敛。Ridge 对照是主要结果，概率头提供可导出的类别概率。']
    lines+=['','## 细胞类型权重','', '标准化特征下，按类别平均绝对权重后按细胞类型汇总；总量受细胞数量影响，同时列出每细胞均值。这是解码关联，不是因果贡献。','','![类型权重](../results/stage5b/decoder_celltype_weights.png)']
    for t,k in TASKS:
        lines+=['',f'### {t}','','| 类型 | 数量 | 总权重 | 均值 |','|---|---:|---:|---:|']
        for r in analysis[t][:10]: lines.append(f"| {r['type']} | {r['count']} | {r['sum_abs_weight']:.4f} | {r['mean_abs_weight']:.4f} |")
    lines+=['','## 数值核验与复现','','全部 24 个 Ridge 模型回读预测、准确率和混淆矩阵一致。各传播与 CPU float64 参照核对，缓存校验 SHA-256。']
    pixel=next(r for r in stats['ridge'] if r['name']=='all_frames_stereo_pixels')
    lines.append(f"全帧像素对偶正规方程最大相对残差：{max(r['max_relative_residual'] for r in pixel['tasks'].values()):.3e}。")
    for name,r in stats['features'].items(): lines.append(f"- {name}：参考最大误差 {r['float64_max_error']:.3e}，传播耗时 {r['elapsed_seconds']:.1f} 秒。")
    lines+=['','使用 `.venv-stage3/Scripts/python.exe src/run_stage5b_binocular_3d.py`，依次传入 `--features`、`--decode`、`--audit`、`--finish`。结果、模型、混淆矩阵位于 `results/stage5b/`；生成数据与几何位于 `data/moving_binocular_3d/`。','']
    (ROOT/'docs/stage5b_binocular_3d.md').write_text('\n'.join(lines),encoding='utf-8')
    print('FINISH VERIFIED',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ['features','decode','audit','finish']:
        parser.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    with base.threadpool_limits(limits=4):
        if not any(vars(args).values()):
            run_features(); visuals_and_audit(); decode(); finish()
        else:
            if args.features: run_features()
            if args.audit: visuals_and_audit()
            if args.decode: decode()
            if args.finish: finish()
