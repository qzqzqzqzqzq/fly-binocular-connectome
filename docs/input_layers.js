import {T} from './scenes.js';

// Use the same image indices as the server's injected current, without resampling.
export function createCompoundInput(){
 const canvases={L:document.getElementById('compoundLeft'),R:document.getElementById('compoundRight')};
 let mapping,pixels,values=[],cells={L:[],R:[]},span=[1,1];
 function draw(){
  if(!mapping||(!pixels&&!values.length))return;
  if(pixels)values=mapping.node_index.map((_,i)=>pixels[mapping.image_row[i]][mapping.image_col[i]]);
  for(const side of ['L','R']){
   const canvas=canvases[side],rect=canvas.getBoundingClientRect(),ratio=Math.min(devicePixelRatio,2);
   const width=Math.max(1,rect.width),height=Math.max(1,rect.height);
   canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);
   const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);ctx.clearRect(0,0,width,height);
   const points=cells[side],xs=points.map(p=>p.x),ys=points.map(p=>p.y);
   const cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2;
   const scale=Math.min((width-6)/(span[0]+1.2),(height-6)/(span[1]+1.2)),radius=scale*.53;
   for(const point of points){
    const x=width/2+(point.x-cx)*scale,y=height/2+(point.y-cy)*scale;
    const gray=Math.round(246-217*values[point.index]);ctx.fillStyle=`rgb(${gray},${gray},${gray})`;
    ctx.beginPath();for(let k=0;k<6;k++){const angle=Math.PI/6+k*Math.PI/3;const px=x+radius*Math.cos(angle),py=y+radius*Math.sin(angle);if(k===0)ctx.moveTo(px,py);else ctx.lineTo(px,py)}ctx.closePath();ctx.fill();
   }
  }
 }
 const observer=new ResizeObserver(draw);Object.values(canvases).forEach(c=>observer.observe(c));
 return{
  setMapping(data){
   mapping=data;cells={L:[],R:[]};const seen={L:new Set(),R:new Set()};
   mapping.node_index.forEach((node,i)=>{
    const side=mapping.somaSide[i],key=`${mapping.hex1[i]},${mapping.hex2[i]}`;
    // L1 and L2 at the same ommatidium receive identical current: one hex tile.
    if(seen[side].has(key))return;seen[side].add(key);
    cells[side].push({index:i,x:mapping.hex1[i]-mapping.hex2[i]/2,y:Math.sqrt(3)*mapping.hex2[i]/2});
   });
   span=[0,0];for(const side of ['L','R']){const xs=cells[side].map(p=>p.x),ys=cells[side].map(p=>p.y);span[0]=Math.max(span[0],Math.max(...xs)-Math.min(...xs));span[1]=Math.max(span[1],Math.max(...ys)-Math.min(...ys))}draw();
  },
  setValues(input){pixels=null;values=input;draw()},
  setPixels(image){pixels=image;draw()},
  snapshot(){return{neurons:mapping?.node_index.length??0,hexes:{L:cells.L.length,R:cells.R.length},values}}
 };
}

export function createLayerLabels(stage,root,geo){
 const svg=document.getElementById('layerLabels'),ns='http://www.w3.org/2000/svg';
 function element(name,attributes,parent=svg){const el=document.createElementNS(ns,name);for(const [key,value]of Object.entries(attributes))el.setAttribute(key,value);parent.append(el);return el}
 const layers=[{tag:1,side:'R',text:'输入层 (L1/L2)',color:'#0F766E',width:120},{tag:2,side:'L',text:'输出层 (视觉投射)',color:'#BE185D',width:142}];
 for(const layer of layers){
  layer.anchor=new T.Vector3();let count=0,total=0;
  geo.tags.forEach((tag,i)=>{if(tag===layer.tag){total++;if(geo.sides[i]===layer.side){layer.anchor.add(new T.Vector3(...geo.positions[i]));count++}}});layer.anchor.divideScalar(count);
  const group=element('g',{'data-layer':layer.tag,'data-neurons':total,'data-anchor':JSON.stringify(layer.anchor.toArray())});
  layer.path=element('path',{class:'leader'},group);layer.dot=element('circle',{r:2.5,fill:layer.color},group);
  layer.label=element('g',{},group);element('rect',{width:layer.width,height:28,rx:7},layer.label);
  element('circle',{cx:11,cy:14,r:2,fill:layer.color},layer.label);element('text',{x:20,y:18},layer.label).textContent=layer.text;
  layer.group=group;
 }
 return()=>{
  const {width,height}=svg.getBoundingClientRect();svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
  for(const layer of layers){
   const point=root.localToWorld(layer.anchor.clone()).project(stage.camera);
   layer.group.style.display=point.z < -1||point.z > 1?'none':'';
   const ax=(point.x+1)*width/2,ay=(1-point.y)*height/2;
   const x=layer.tag===1?width-layer.width-24:24,y=height*(layer.tag===1?.34:.46);
   const endX=layer.tag===1?x:x+layer.width,endY=y+14;
   layer.label.setAttribute('transform',`translate(${x},${y})`);
   layer.path.setAttribute('d',`M ${ax} ${ay} L ${endX+(layer.tag===1?-20:20)} ${endY} L ${endX} ${endY}`);
   layer.dot.setAttribute('cx',ax);layer.dot.setAttribute('cy',ay);
  }
 };
}
