"""Independent binocular MNIST story, derived from stage4_story; source data are read-only."""
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import base64,gzip,json,os,time,threading,webbrowser
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import joblib
PROJECT=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('FLY_RESEARCH_ROOT', PROJECT)).resolve()
OUT=PROJECT/'results/stage5b_story_binocular_3d'
class StoryEngine:
    def __init__(self):
        self.matrix=sparse.load_npz(ROOT/'data/processed/binocular_optic_lobe.npz').astype(np.float64)
        self.ridge=joblib.load(ROOT/'results/stage5a/binocular_signed_rho1.5_ridge.joblib')
        self.output=self.ridge['output_indices'];self.gain=1.5/json.loads((ROOT/'results/stage5a/binocular_signed_spectrum.json').read_text())['radius']
        self.nodes=pq.read_table(ROOT/'data/processed/binocular_nodes.parquet');self.side=np.array(self.nodes['somaSide'].to_pylist());self.types=np.array(self.nodes['type'].to_pylist());classes=np.array(self.nodes['superclass'].to_pylist())
        self.tags=np.where(classes=='visual_projection',2,np.where(np.isin(self.types,['L1','L2']),1,0));assert len(self.tags)==99188 and len(self.output)==9201
        np.testing.assert_array_equal(self.output,np.flatnonzero(classes=='visual_projection'))
        self.mapping=pq.read_table(ROOT/'data/processed/binocular_input_mapping.parquet').to_pydict();self.input_mapping={key:self.mapping[key] for key in ['node_index','hex1','hex2','somaSide','image_row','image_col']};self.input=np.array(self.mapping['node_index']);self.rows=np.array(self.mapping['image_row']);self.cols=np.array(self.mapping['image_col'])
        self.images=np.frombuffer(gzip.decompress((ROOT/'data/mnist/t10k-images-idx3-ubyte.gz').read_bytes()),np.uint8,offset=16).reshape(-1,28,28)
        self.labels=np.frombuffer(gzip.decompress((ROOT/'data/mnist/t10k-labels-idx1-ubyte.gz').read_bytes()),np.uint8,offset=8)
        self.groups={f'{s}:{c}':np.flatnonzero((self.types==c)&(self.side==s)&(self.tags==2)) for s in ['L','R'] for c in sorted(set(self.types[(self.side==s)&(self.tags==2)]),key=str) if c is not None}
        self.clips=np.load(ROOT/'data/moving_binocular_3d/clips.npy',mmap_mode='r')
        self.spatial=np.load(ROOT/'data/moving_binocular_3d/geometry.npz')
        self.targets=np.load(ROOT/'data/moving_binocular_3d/labels.npz')
        self.models={task:joblib.load(ROOT/f'results/stage5b/binocular_signed_rho1.5_{task}_ridge.joblib') for task in ['digit','motion','depth']}
        for model in self.models.values():np.testing.assert_array_equal(model['output_indices'],self.output)
        self.geometry=self.prepare_geometry();self.initial=self.sequence({'seed':42})
    def prepare_geometry(self):
        n=len(self.nodes);p=np.full((n,3),np.nan);source=np.zeros(n,dtype=int)
        for key,code in [('somaLocation',1),('tosomaLocation',2)]:
            for i,v in enumerate(self.nodes[key].to_pylist()):
                if not np.isfinite(p[i]).all() and v is not None and len(v)==3 and np.isfinite(v).all():p[i]=v;source[i]=code
        adjacency=self.matrix.copy();adjacency.data=np.ones_like(adjacency.data);adjacency=adjacency+adjacency.T;adjacency.data[:]=1
        for _ in range(8):
            known=np.isfinite(p).all(1);den=adjacency@known.astype(float);fill=~known&(den>0)
            if not fill.any():break
            centers=adjacency@np.nan_to_num(p);p[fill]=centers[fill]/den[fill,None];source[fill]=3
        # Isolated neurons have no graph-defined barycenter: same-side centroid.
        for s in ['L','R']:
            missing=(self.side==s)&~np.isfinite(p).all(1);p[missing]=np.nanmean(p[self.side==s],axis=0);source[missing]=4
        assert np.isfinite(p).all();raw=p.copy();display=np.zeros_like(p);transforms={}
        for s,sign in [('L',-1),('R',1)]:
            mask=self.side==s;center=p[mask].mean(0);axis=p[(self.tags==1)&mask].mean(0)-p[(self.tags==2)&mask].mean(0);axis/=np.linalg.norm(axis)
            up=np.array([0.,0.,1.]);up-=axis*np.dot(up,axis);up/=np.linalg.norm(up);depth=np.cross(axis,up);basis=np.stack([axis,up,depth],axis=1);aligned=(p[mask]-center)@basis
            low=aligned.min(0);high=aligned.max(0);q=(aligned-(low+high)/2)/(high-low)
            # Independent measured hemispheres, symmetric envelope in schematic head.
            q*=np.array([.43,.55,.57]);q[:,0]*=sign;q+=np.array([sign*.205,.61,-.60]);display[mask]=q
            transforms[s]={'source_center':center.tolist(),'basis':basis.tolist(),'aligned_min':low.tolist(),'aligned_max':high.tolist(),'display_center':[sign*.205,.61,-.60],'display_extent':[.43,.55,.57]}
        co=self.matrix.tocoo();chosen=[];edge_counts={}
        for pre,post in [('L','L'),('R','R'),('L','R'),('R','L')]:
            idx=np.flatnonzero((self.side[co.col]==pre)&(self.side[co.row]==post));edge_counts[pre+post]=len(idx);k=min(320 if pre==post else 160,len(idx));chosen.extend(idx[np.argpartition(abs(co.data[idx]),-k)[-k:]].tolist())
        ids=np.array(chosen);edges=np.stack([co.col[ids],co.row[ids]],axis=1);kinds=[str(self.side[a])+str(self.side[b]) for a,b in edges]
        audit={'nodes':n,'hemispheres':{s:int(sum(self.side==s)) for s in ['L','R']},'projection':len(self.output),'matrix_edges':self.matrix.nnz,'edge_counts':edge_counts,'representative_edges':{k:kinds.count(k) for k in edge_counts},'coordinate_sources':{str(i):int(sum(source==i)) for i in range(1,5)},'display_transforms':transforms,'mapping_inputs':len(self.input),'gain':self.gain,'alpha':.5,'steps':10}
        OUT.mkdir(parents=True,exist_ok=True);(OUT/'geometry_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8');np.savez_compressed(OUT/'geometry_cache.npz',source_positions=raw,display_positions=display.astype('float32'),source=source,edges=edges)
        return {'positions':display.astype('float32').tolist(),'tags':self.tags.tolist(),'sides':self.side.tolist(),'edges':edges.tolist(),'edge_kinds':kinds,'counts':audit}
    def sequence(self,body):
        start=time.perf_counter();rng=np.random.default_rng(body.get('seed'));motion=body.get('motion','all')
        if motion!='all' and (not isinstance(motion,int) or motion not in range(5)):raise ValueError('Invalid motion filter')
        pool=np.arange(20000,24000);indices=[]
        for i in range(6):
            candidates=pool[(self.targets['motion'][pool]==(i%5 if motion=='all' else motion))&(self.targets['depth'][pool]==i%3)]
            candidates=np.setdiff1d(candidates,indices);indices.append(int(rng.choice(candidates)))
        clips=np.asarray(self.clips[indices]);states=np.zeros((11,len(self.nodes),6))
        for t in range(10):
            current=np.zeros((len(self.nodes),6));current[self.input]=clips[:,t,:].T
            states[t+1]=.5*states[t]+.5*(self.gain*(self.matrix@np.maximum(states[t],0))+current)
        features=(states[5,self.output]+states[10,self.output]).T*.5
        decoded={}
        for task,model in self.models.items():
            scaled=model['scaler'].transform(features);scores=model['classifier'].decision_function(scaled);pred=model['classifier'].predict(scaled)
            decoded[task]=(scores,pred)
        seq=[]
        for j,idx in enumerate(indices):
            tasks={}
            for task,(scores,pred) in decoded.items():
                tasks[task]={'prediction':int(pred[j]),'label':int(self.targets[task][idx]),'scores':scores[j].tolist()}
            source=int(self.targets['source_indices'][idx]);assert source>=60000
            seq.append({'clip_index':idx,'pixels':(self.images[source-60000].astype(float)/255).tolist(),'xyz':self.spatial['xyz'][idx].tolist(),'physical_size':float(self.spatial['physical_size'][idx]),'inputs':clips[j].tolist(),'tasks':tasks,'states':base64.b64encode(states[:,:,j].astype('<f4').tobytes()).decode(),'state_shape':[11,len(self.nodes)]})
        return {'sequence':seq,'elapsed_ms':round((time.perf_counter()-start)*1000,1),'readout':'mean_frames_5_10','steps':10,'gain':self.gain}
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):super().__init__(*a,directory=str(PROJECT/'docs'),**kw)
    def send_json(self,value,status=200):
        data=gzip.compress(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode(),compresslevel=3);self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Encoding','gzip');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.send_response(302)
            self.send_header('Location', '/index.html?mode=live')
            self.end_headers()
            return
        if self.path=='/api/story_init':return self.send_json({'geometry':self.server.engine.geometry,'input_mapping':self.server.engine.input_mapping,'eye_geometry':{k:self.server.engine.spatial[k].tolist() for k in ['azimuth','elevation','eye_x']},**self.server.engine.initial})
        if self.path=='/favicon.ico':self.send_response(204);self.end_headers();return
        super().do_GET()
    def do_POST(self):
        if self.path!='/api/story_sequence':return self.send_json({'error':'not found'},404)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=100000:raise ValueError('请求长度无效')
            body=json.loads(self.rfile.read(size))
            if not isinstance(body,dict):raise ValueError('请求必须是 JSON 对象')
            with self.server.lock:result=self.server.engine.sequence(body)
            self.send_json(result)
        except (ValueError,TypeError,KeyError) as e:self.send_json({'error':str(e)},400)
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',8003),Handler);server.engine=StoryEngine();server.lock=threading.Lock();print('Binocular story ready: http://127.0.0.1:8003',flush=True)
    import sys
    if '--open' in sys.argv:webbrowser.open('http://127.0.0.1:8003')
    server.serve_forever()
