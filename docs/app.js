import {T,stage,buildStory,buildBrain} from './scenes.js';
import {createCompoundInput,createLayerLabels} from './input_layers.js';
import {createMotionStage} from './motion_stage.js';
const $=id=>document.getElementById(id);
const live = new URLSearchParams(location.search).get('mode') === 'live';

const storyStage=stage('storyCanvas',[10,8,12],[0,.5,-3]),brainStage=stage('brainCanvas',[4.5,11,-17],[0,1.6,-.7]);
const story=buildStory(storyStage),motionStage=createMotionStage(storyStage,story),compoundInput=createCompoundInput();
let brain,updateLayerLabels=()=>{},sequence=[],index=0,elapsed=0,playing=true,busy=false,done=false,printed=0,previous=performance.now(),active=-1,lastFrame=-1;
const MOTIONS=['左→右横扫','右→左横扫','迎面靠近','向后远离','顺时针绕圈'],DEPTH=['近','中','远'];
function buildWholeFlyBrain(stage,geo){
 const brain=buildBrain(stage,geo);
 // Retain the real point cloud only; discard the previous ellipsoidal shell.
 for(const child of [...brain.root.children])if(child!==brain.points){brain.root.remove(child);child.geometry?.dispose()}
 stage.scene.remove(brain.root);
 const specimen=new T.Group();specimen.scale.setScalar(3.5);stage.scene.add(specimen);
 const fly=story.fly.clone(true);fly.position.set(0,0,0);fly.rotation.set(0,0,0);specimen.add(fly);
 const meshes=[];fly.traverse(o=>{if(o.isMesh)meshes.push(o)});
 for(const mesh of meshes){
  mesh.castShadow=false;const type=mesh.geometry.type;
  const small=type==='SphereGeometry'&&mesh.scale.x<.03;
  mesh.material=new T.MeshBasicMaterial({color:small?'#A99F90':'#C9C0B0',transparent:true,opacity:small?.25:type==='TubeGeometry'?.46:type==='TorusGeometry'?.28:type==='ShapeGeometry'?.13:.08,depthWrite:false,side:T.DoubleSide,blending:T.NormalBlending});
  if(type==='SphereGeometry'&&!small){
   const wire=new T.LineSegments(new T.WireframeGeometry(new T.SphereGeometry(1,16,8)),new T.LineBasicMaterial({color:'#AA9F8C',transparent:true,opacity:.20,depthWrite:false,blending:T.NormalBlending}));
   mesh.add(wire);
  }else if(type==='ShapeGeometry')mesh.add(new T.LineSegments(new T.EdgesGeometry(mesh.geometry),new T.LineBasicMaterial({color:'#A99D87',transparent:true,opacity:.4,depthWrite:false})));
 }
 // Coordinates are fitted independently from the two measured hemispheres.
 brain.root.position.set(0,0,0);brain.root.scale.set(1,1,1);specimen.add(brain.root);

 const inputs={L:new T.Vector3(),R:new T.Vector3()},counts={L:0,R:0};geo.tags.forEach((tag,i)=>{if(tag===1){inputs[geo.sides[i]].add(new T.Vector3(...geo.positions[i]));counts[geo.sides[i]]++}});for(const side of ['L','R'])inputs[side].divideScalar(counts[side]);
 const image=new T.Mesh(new T.PlaneGeometry(.9,.9),new T.MeshBasicMaterial({transparent:true,opacity:.7,side:T.FrontSide,depthWrite:false,blending:T.NormalBlending}));image.position.set(0,.76,-1.8);image.lookAt(inputs.L.clone().add(inputs.R).multiplyScalar(.5));const imageBack=new T.Mesh(image.geometry,image.material);imageBack.rotation.y=Math.PI;imageBack.position.z=-.001;image.add(imageBack);specimen.add(image);image.updateMatrix();
 const rayMaterials=[],rayLines=[];
 for(const side of ['L','R']){const rays=[];for(const [x,y]of [[-.45,-.45],[.45,-.45],[.45,.45],[-.45,.45],[0,-.45],[0,.45]])rays.push(new T.Vector3(x,y,0).applyMatrix4(image.matrix),inputs[side].clone());const material=new T.LineBasicMaterial({color:side==='L'?'#0F766E':'#D97757',transparent:true,opacity:.25,depthWrite:false,blending:T.NormalBlending});rayMaterials.push(material);const rayLine=new T.LineSegments(new T.BufferGeometry().setFromPoints(rays),material);rayLines.push(rayLine);specimen.add(rayLine)}
 const edges=geo.edges,edgePositions=[],edgeColors=[];
 edges.forEach(([a,b],i)=>{edgePositions.push(...geo.positions[a],...geo.positions[b]);const cross=geo.edge_kinds[i][0]!==geo.edge_kinds[i][1];const c=new T.Color(cross?'#D97757':'#A99F90');edgeColors.push(c.r,c.g,c.b,c.r,c.g,c.b)});
 const edgeGeometry=new T.BufferGeometry();edgeGeometry.setAttribute('position',new T.Float32BufferAttribute(edgePositions,3));edgeGeometry.setAttribute('color',new T.Float32BufferAttribute(edgeColors,3));specimen.add(new T.LineSegments(edgeGeometry,new T.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.22,depthWrite:false,blending:T.NormalBlending})));
 const pulseGeometry=new T.BufferGeometry();pulseGeometry.setAttribute('position',new T.Float32BufferAttribute(new Float32Array(edges.length*3),3));pulseGeometry.setAttribute('color',new T.Float32BufferAttribute(new Float32Array(edges.length*3),3));const pulses=new T.Points(pulseGeometry,new T.PointsMaterial({size:.045,vertexColors:true,transparent:true,opacity:.85,depthWrite:false,blending:T.NormalBlending}));specimen.add(pulses);
 let stateValues;const originalSetStates=brain.setStates;brain.setStates=values=>{stateValues=values;originalSetStates(values)};
 brain.setImage=pixels=>{const canvas=document.createElement('canvas');canvas.width=canvas.height=112;const ctx=canvas.getContext('2d');ctx.fillStyle='#FCFBF8';ctx.fillRect(0,0,112,112);for(let y=0;y<28;y++)for(let x=0;x<28;x++){const ink=Math.round(252-220*pixels[y][x]);ctx.fillStyle=`rgb(${ink},${ink},${ink})`;ctx.fillRect(x*4,y*4,4,4)}image.material.map?.dispose();const texture=new T.CanvasTexture(canvas);texture.colorSpace=T.SRGBColorSpace;image.material.map=texture;image.material.needsUpdate=true};
 // Compact the draw range so weak signals contribute no dark or dormant pulses.
 pulseGeometry.setDrawRange(0,0);
 edgeGeometry.computeBoundingSphere();
 pulseGeometry.boundingSphere=edgeGeometry.boundingSphere.clone();
 const excitation=new T.Color('#D97706'),inhibition=new T.Color('#1D4ED8');
 const update=brain.update;
 brain.update=t=>{
  update(t);rayMaterials.forEach(m=>m.opacity=t>0?.24+.08*Math.sin(t*Math.PI):.08);
  const pos=pulseGeometry.attributes.position.array,col=pulseGeometry.attributes.color.array,n=geo.tags.length,lo=Math.floor(t),hi=Math.min(10,lo+1),u=t-lo;
  let activeCount=0;
  edges.forEach(([a,b],i)=>{
   const v=stateValues?stateValues[lo*n+a]*(1-u)+stateValues[hi*n+a]*u:0;
   if(Math.abs(v)<=.02)return;
   const q=(t*.45+i*.127)%1,offset=activeCount++*3;
   for(let k=0;k<3;k++)pos[offset+k]=geo.positions[a][k]*(1-q)+geo.positions[b][k]*q;
   (v<0?inhibition:excitation).toArray(col,offset);
  });
  pulseGeometry.setDrawRange(0,activeCount);
  pulseGeometry.attributes.position.needsUpdate=true;pulseGeometry.attributes.color.needsUpdate=true;
  pulses.visible=t>0&&activeCount>0;
 };
 brain.moveImage=xyz=>{image.position.set(xyz[0]*.08,.76-xyz[1]*.06,-1.35-xyz[2]*.12);image.scale.setScalar(3.5/xyz[2]);image.lookAt(inputs.L.clone().add(inputs.R).multiplyScalar(.5));image.updateMatrix();rayLines.forEach((line,i)=>{const a=line.geometry.attributes.position.array;[[-.45,-.45],[.45,-.45],[.45,.45],[-.45,.45],[0,-.45],[0,.45]].forEach(([x,y],j)=>{new T.Vector3(x,y,0).applyMatrix4(image.matrix).toArray(a,j*6);inputs[i===0?'L':'R'].toArray(a,j*6+3)});line.geometry.attributes.position.needsUpdate=true;line.frustumCulled=false})};
 brain.inputs=inputs;brain.edgeKinds=geo.edge_kinds;
 return brain;
}

function bytesFromBase64(encoded) {
    return Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
}

function decodeGeometry(geometry) {
    const bytes = bytesFromBase64(geometry.positions_i16);
    const coordinates = new DataView(bytes.buffer);
    const position = i => coordinates.getInt16(i * 2, true) * geometry.position_scale;
    return {
        ...geometry,
        positions: Array.from(geometry.tags, (_, i) => [position(3 * i), position(3 * i + 1), position(3 * i + 2)]),
        tags: Array.from(geometry.tags, Number),
        sides: Array.from(geometry.sides),
    };
}

function decode(sample) {
    if (sample.states) return new Float32Array(bytesFromBase64(sample.states).buffer);
    const bytes = bytesFromBase64(sample.states_i8);
    const codes = new Int8Array(bytes.buffer);
    const [, nodes] = sample.state_shape;
    return Float32Array.from(codes, (code, i) =>
        Math.sign(code) * (code / 127) ** 2 * sample.state_scales[Math.floor(i / nodes)]);
}

async function getData(file) {
    const response = await fetch(new URL(`./data/${file}`, import.meta.url));
    if (!response.ok) throw new Error(`无法读取 ${file}（HTTP ${response.status}）`);
    return response.json();
}

let samples = [];
let selected = 0;
const sampleCache = new Map();

function blankAnswers(){$('answers').innerHTML=sequence.map((_,i)=>`<div class="answer" id="answer${i}"><span class="placeholder"></span></div>`).join('');$('accuracy').textContent='数字 — / 运动 — / 测距 —'}
function printAnswer(i){const d=sequence[i].tasks,el=$('answer'+i);el.classList.add('printed');el.innerHTML=`<strong>${d.digit.prediction}</strong><span>${MOTIONS[d.motion.prediction]}</span><span>距离：${DEPTH[d.depth.prediction]}</span>`;printed=i+1;$('accuracy').textContent=['digit','motion','depth'].map((k,j)=>['数字','运动','测距'][j]+' '+Math.round(sequence.slice(0,printed).filter(s=>s.tasks[k].prediction===s.tasks[k].label).length/printed*100)+'%').join(' / ')}
function readout(complete){$('taskResults').innerHTML=['digit','motion','depth'].map((task,j)=>{const d=sequence[index].tasks[task],labels=task==='digit'?Array.from({length:10},(_,i)=>String(i)):task==='motion'?MOTIONS:DEPTH;const ids=task==='digit'?d.scores.map((_,i)=>i).sort((a,b)=>d.scores[b]-d.scores[a]).slice(0,3):d.scores.map((_,i)=>i);const min=Math.min(...d.scores),range=Math.max(...d.scores)-min||1;return `<section><h3>${['数字识别','3D 运动判断','双目远近测距'][j]} <b>${complete?labels[d.prediction]:'…'}</b></h3>${task==='depth'?`<div class="depth-scale">${DEPTH.map((name,i)=>`<span class="${complete&&i===d.prediction?'chosen':''}">${name}</span>`).join('')}</div>`:''}${ids.map(i=>`<div class="taskbar ${complete&&i===d.prediction?'selected':''}"><span>${labels[i]}</span><i><em style="width:${complete?(d.scores[i]-min)/range*100:0}%"></em></i><small>${complete?d.scores[i].toFixed(2):'—'}</small></div>`).join('')}</section>`}).join('')}
function setCurrent(){if(active===index)return;active=index;lastFrame=-1;brain.setStates(sequence[index].values);brain.setImage(sequence[index].pixels);motionStage.setSample(sequence[index]);readout(false)}
function loadSequence(data) {
    sequence = live ? data.sequence.map(sample => ({...sample, values: decode(sample)})) : [data];
    index = elapsed = printed = 0;
    active = -1;
    done = false;
    playing = true;
    blankAnswers();
    setCurrent();
    $('play').textContent = '暂停';
    $('latency').textContent = '';
    $('status').textContent = live ? '正在观测' : '正在播放预计算样本';
    document.body.dataset.ready = 'true';
}

async function selectSample(next) {
    if (busy || !samples.length) return;
    busy = true;
    $('shuffle').disabled = $('motion').disabled = true;
    $('status').textContent = '正在加载样本…';
    try {
        const {file} = samples[next];
        if (!sampleCache.has(file)) {
            const sample = await getData(file);
            const values = decode(sample);
            delete sample.states_i8;
            sampleCache.set(file, {...sample, values});
        }
        selected = next;
        $('motion').value = String(next);
        loadSequence(sampleCache.get(file));
    } catch (error) {
        $('motion').value = String(selected);
        $('status').textContent = `加载失败：${error.message}`;
        throw error;
    } finally {
        busy = false;
        $('shuffle').disabled = $('motion').disabled = false;
    }
}

function animate(now){requestAnimationFrame(animate);const dt=Math.min(.1,(now-previous)/1000);previous=now;if(sequence.length){if(playing&&!busy&&!done)elapsed+=dt*Number($('speed').value);while(elapsed>=6&&!done){if(printed<=index)printAnswer(index);if(index===sequence.length-1){done=true;playing=false;elapsed=6;$('play').textContent='重新播放';$('status').textContent='观测完成';break}elapsed-=6;index++;setCurrent()}const t=Math.min(10,elapsed*2),frame=Math.max(0,Math.min(9,Math.ceil(t)-1));if(lastFrame!==frame){compoundInput.setValues(sequence[index].inputs[frame]);lastFrame=frame}brain.update(t);const xyz=motionStage.update(Math.max(0,t-1));brain.moveImage(xyz);if(t===10&&printed<=index){printAnswer(index);readout(true)}$('step').textContent='t = '+t.toFixed(2);$('stepfill').style.width=t*10+'%';$('progress').textContent=live ? `${index+1} / ${sequence.length}` : `${selected+1} / ${samples.length}`;$('phase').textContent=done?'观测完成':`帧 ${frame+1} / 10`;}storyStage.render();brainStage.render();updateLayerLabels()}
async function requestLiveSequence() {
    if (busy) return;
    busy = true;
    $('shuffle').disabled = $('motion').disabled = true;
    try {
        const motion = $('motion').value;
        const response = await fetch('./api/story_sequence', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({motion: motion === 'all' ? motion : Number(motion)}),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        loadSequence(await response.json());
    } catch (error) {
        $('status').textContent = `推理失败：${error.message}`;
        console.error(error);
    } finally {
        busy = false;
        $('shuffle').disabled = $('motion').disabled = false;
    }
}

$('shuffle').onclick = live ? requestLiveSequence : () => selectSample((selected + 1) % samples.length).catch(console.error);
$('motion').onchange = live ? requestLiveSequence : event => selectSample(Number(event.target.value)).catch(console.error);
$('play').onclick=()=>{if(busy)return;if(done){index=elapsed=printed=0;active=-1;done=false;blankAnswers();setCurrent()}playing=!playing;$('play').textContent=playing?'暂停':'播放'};$('reset').onclick=()=>{storyStage.controls.reset();brainStage.controls.reset()};requestAnimationFrame(animate);
try {
    const response = live ? await fetch('./api/story_init') : null;
    if (response && !response.ok) throw new Error(`HTTP ${response.status}`);
    const data = response ? await response.json() : await getData('init.json');
    const geometry = live ? data.geometry : decodeGeometry(data.geometry);
    brain = buildWholeFlyBrain(brainStage, geometry);
    compoundInput.setMapping(data.input_mapping);
    updateLayerLabels = createLayerLabels(brainStage, brain.root, geometry);
    if (live) {
        $('demoMode').textContent = '本地实时推理';
        $('shuffle').textContent = '换一组样本';
        $('motion').replaceChildren(new Option('全部运动', 'all'), ...MOTIONS.map((name, i) => new Option(name, i)));
        $('motion').setAttribute('aria-label', '运动类型');
        $('shuffle').disabled = $('motion').disabled = false;
        loadSequence(data);
    } else {
        samples = data.samples;
        $('motion').replaceChildren(...samples.map((sample, i) => new Option(
            `${i + 1} · 数字 ${sample.digit} · ${MOTIONS[sample.motion]} · ${DEPTH[sample.depth]}`, i)));
        await selectSample(0);
    }
} catch (error) {
    $('status').textContent = `加载失败：${error.message}`;
    document.body.dataset.error = error.message;
    console.error(error);
}

window.storyDiagnostics=()=>({ready:!!sequence.length,index,frame:lastFrame,printed,done,playing,points:brain?.points.geometry.attributes.position.count,compoundInput:compoundInput.snapshot(),sequence:sequence.map(d=>({clip_index:d.clip_index,tasks:d.tasks})),scroll:document.documentElement.scrollHeight>innerHeight});
