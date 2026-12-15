
export function rectangleVertices(start,end){const x1=Math.min(start[0],end[0]),x2=Math.max(start[0],end[0]),y1=Math.min(start[1],end[1]),y2=Math.max(start[1],end[1]);return [[x1,y1],[x2,y1],[x2,y2],[x1,y2]];}
export function nextParkingId(spaces){let id=1,used=new Set(spaces.map(s=>String(s.id)));while(used.has(String(id)))id++;return String(id);}
export function editCorner(points,index,point){const result=points.map(p=>[p[0],p[1]]);result[index]=[point[0],point[1]];return result;}
export function translateShape(points,dx,dy,width,height){
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  dx=Math.max(-Math.min(...xs),Math.min(width-Math.max(...xs),dx));
  dy=Math.max(-Math.min(...ys),Math.min(height-Math.max(...ys),dy));
  return points.map(p=>[p[0]+dx,p[1]+dy]);
}
export function resizeSide(points,index,start,current,width,height){
  const i=index,j=(i+1)%4,a=points[i],b=points[j],dx=b[0]-a[0],dy=b[1]-a[1],length=Math.hypot(dx,dy)||1,n=[-dy/length,dx/length];
  let amount=(current[0]-start[0])*n[0]+(current[1]-start[1])*n[1],lo=-Infinity,hi=Infinity;
  for(const vertex of [i,j]){const p=points[vertex];for(const [origin,delta,max] of [[p[0],n[0],width],[p[1],n[1],height]]){if(Math.abs(delta)>1e-9){const a=(0-origin)/delta,b=(max-origin)/delta;lo=Math.max(lo,Math.min(a,b));hi=Math.min(hi,Math.max(a,b));}}}
  amount=Math.max(lo,Math.min(hi,amount));
  return points.map((p,k)=>[p[0]+([i,j].includes(k)?n[0]*amount:0),p[1]+([i,j].includes(k)?n[1]*amount:0)]);
}
export function rotatePoints(points,center,delta){return points.map(p=>{const x=p[0]-center[0],y=p[1]-center[1];return [center[0]+x*Math.cos(delta)-y*Math.sin(delta),center[1]+x*Math.sin(delta)+y*Math.cos(delta)];});}

export default function(component) {
  const {data, parentElement, setStateValue} = component;
  const canvas=parentElement.querySelector('canvas'),ctx=canvas.getContext('2d');
  const status=parentElement.querySelector('.status'),image=new Image();
  const clone=value=>JSON.parse(JSON.stringify(value));
  const spaces=clone(data.spaces||[]);
  const saved=clone(data.editor_state||{});
  let selected=Number.isInteger(saved.selected)?saved.selected:-1;
  let mode=saved.mode==='select'?'select':'rectangle';
  let undoStack=Array.isArray(saved.undo)?saved.undo:[],redoStack=Array.isArray(saved.redo)?saved.redo:[];
  let pointer=null,draft=null,imageReady=false;
  const emit=()=>{
    setStateValue('spaces',spaces);
    setStateValue('editor_state',{mode,selected,undo:undoStack,redo:redoStack});
  };
  const snapshot=()=>{undoStack.push(clone(spaces));if(undoStack.length>50)undoStack.shift();redoStack=[];};
  const nextId=()=>nextParkingId(spaces);
  const selectedSpace=()=>selected>=0&&selected<spaces.length?spaces[selected]:null;
  const clampPoint=p=>[Math.max(0,Math.min(canvas.width,Math.round(p[0]))),Math.max(0,Math.min(canvas.height,Math.round(p[1])))];

  image.onload=()=>{canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;imageReady=true;draw();};
  image.onerror=()=>{status.textContent='The editor could not decode this image.';};
  image.src=data.image;

  // getBoxQuads maps the actual drawable content box, excluding CSS border and padding.
  const point=(event,clamp=true)=>{
    let u,v,q;
    try{q=canvas.getBoxQuads?.({box:'content'})?.[0];}catch(_){}
    if(q){
      const ax=q.p2.x-q.p1.x,ay=q.p2.y-q.p1.y,bx=q.p4.x-q.p1.x,by=q.p4.y-q.p1.y;
      const dx=event.clientX-q.p1.x,dy=event.clientY-q.p1.y,det=ax*by-bx*ay;
      if(Math.abs(det)>1e-9){u=(dx*by-bx*dy)/det;v=(ax*dy-dx*ay)/det;}
    }
    if(u===undefined||v===undefined){
      const r=canvas.getBoundingClientRect(),cs=getComputedStyle(canvas),bw=canvas.offsetWidth,bh=canvas.offsetHeight;
      const origin=cs.transformOrigin.split(' ').map(parseFloat),ox=origin[0]||0,oy=origin[1]||0;
      let matrix;try{matrix=new DOMMatrix(cs.transform==='none'?undefined:cs.transform);}catch(_){matrix=new DOMMatrix();}
      const transform=(x,y,m)=>{const z=new DOMPoint(x-ox,y-oy).matrixTransform(m);return [z.x+ox,z.y+oy];};
      const corners=[[0,0],[bw,0],[bw,bh],[0,bh]].map(p=>transform(p[0],p[1],matrix));
      const minX=Math.min(...corners.map(p=>p[0])),minY=Math.min(...corners.map(p=>p[1]));
      const inv=matrix.inverse(),local=transform(event.clientX-(r.left-minX),event.clientY-(r.top-minY),inv);
      const bl=parseFloat(cs.borderLeftWidth)||0,br=parseFloat(cs.borderRightWidth)||0,bt=parseFloat(cs.borderTopWidth)||0,bb=parseFloat(cs.borderBottomWidth)||0;
      const pl=parseFloat(cs.paddingLeft)||0,pr=parseFloat(cs.paddingRight)||0,pt=parseFloat(cs.paddingTop)||0,pb=parseFloat(cs.paddingBottom)||0;
      u=(local[0]-bl-pl)/Math.max(1,bw-bl-br-pl-pr);v=(local[1]-bt-pt)/Math.max(1,bh-bt-bb-pt-pb);
    }
    const mapped=[Math.round(u*canvas.width),Math.round(v*canvas.height)];
    return clamp?clampPoint(mapped):mapped;
  };
  const centroid=pts=>[pts.reduce((n,p)=>n+p[0],0)/pts.length,pts.reduce((n,p)=>n+p[1],0)/pts.length];
  const inside=(p,pts)=>{let c=false;for(let i=0,j=pts.length-1;i<pts.length;j=i++){const a=pts[i],b=pts[j];if(((a[1]>p[1])!==(b[1]>p[1]))&&(p[0]<(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0]))c=!c;}return c;};
  const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
  const edgeMidpoints=space=>space.points.map((a,i)=>{const b=space.points[(i+1)%space.points.length];return [(a[0]+b[0])/2,(a[1]+b[1])/2];});
  const rotateHandle=space=>{
    const pts=space.points,mid=edgeMidpoints(space)[0],center=centroid(pts),dx=mid[0]-center[0],dy=mid[1]-center[1],len=Math.hypot(dx,dy)||1,offset=Math.max(18,canvas.width/100);
    let p=[mid[0]+dx/len*offset,mid[1]+dy/len*offset];
    if(p[0]<0||p[1]<0||p[0]>canvas.width||p[1]>canvas.height)p=[mid[0]-dx/len*offset,mid[1]-dy/len*offset];
    return p;
  };
  const isOutOfBounds=space=>space.points.some(p=>p[0]<0||p[1]<0||p[0]>canvas.width||p[1]>canvas.height);
  const draw=()=>{
    if(!imageReady)return;
    ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0);
    const scale=Math.max(1,canvas.width/1100),line=Math.max(2,2*scale),cornerR=Math.max(5,5*scale),sideR=Math.max(4,4*scale);
    spaces.forEach((space,i)=>{
      const pts=space.points.map(p=>[p[0],p[1]]),path=pts.map(p=>[Math.max(0,Math.min(canvas.width,p[0])),Math.max(0,Math.min(canvas.height,p[1]))]);
      ctx.beginPath();ctx.moveTo(path[0][0],path[0][1]);path.slice(1).forEach(p=>ctx.lineTo(p[0],p[1]));ctx.closePath();
      const invalid=isOutOfBounds(space),active=i===selected;
      ctx.lineWidth=line;ctx.strokeStyle=invalid?'#eab308':active?'#2563eb':'#16a34a';ctx.fillStyle=active?'rgba(37,99,235,.10)':'rgba(22,163,74,.06)';ctx.fill();ctx.stroke();
      const c=centroid(path);ctx.font=`bold ${Math.max(14,16*scale)}px sans-serif`;ctx.lineWidth=Math.max(2,3*scale);ctx.strokeStyle='#fff';ctx.strokeText(String(space.id),c[0],c[1]);ctx.fillStyle=invalid?'#a16207':active?'#1d4ed8':'#15803d';ctx.fillText(String(space.id),c[0],c[1]);
      if(active){
        pts.forEach(p=>{ctx.beginPath();ctx.arc(p[0],p[1],cornerR,0,Math.PI*2);ctx.fillStyle='#fff';ctx.fill();ctx.lineWidth=line;ctx.strokeStyle='#1d4ed8';ctx.stroke();});
        if(pts.length===4){
          edgeMidpoints(space).forEach(p=>{ctx.beginPath();ctx.rect(p[0]-sideR,p[1]-sideR,sideR*2,sideR*2);ctx.fillStyle='#fff';ctx.fill();ctx.lineWidth=line;ctx.strokeStyle='#1d4ed8';ctx.stroke();});
          const h=rotateHandle(space);ctx.beginPath();ctx.moveTo(c[0],c[1]);ctx.lineTo(h[0],h[1]);ctx.strokeStyle='#1d4ed8';ctx.lineWidth=line;ctx.stroke();
          ctx.beginPath();ctx.arc(h[0],h[1],cornerR+1,0,Math.PI*2);ctx.fillStyle='#f59e0b';ctx.fill();ctx.lineWidth=line;ctx.strokeStyle='#1d4ed8';ctx.stroke();
        }
      }
    });
    if(draft){const a=draft.start,b=draft.current,x1=Math.min(a[0],b[0]),x2=Math.max(a[0],b[0]),y1=Math.min(a[1],b[1]),y2=Math.max(a[1],b[1]);ctx.setLineDash([8*scale,5*scale]);ctx.lineWidth=line;ctx.strokeStyle='#f59e0b';ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.setLineDash([]);}
    const invalid=spaces.some(isOutOfBounds);
    status.textContent=invalid?'A shape extends beyond the image. Move or edit it back inside before detection.':mode==='rectangle'?'Drag on the image to draw a parking space.':'Drag a corner, side handle, or shape to edit it.';
  };
  const setMode=next=>{mode=next;draft=null;parentElement.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));emit();draw();};
  const nearest= (points,p,limit)=>{let best=-1,dist=limit;points.forEach((v,i)=>{const d=distance(v,p);if(d<dist){best=i;dist=d;}});return best;};
  const shapeAt=p=>{for(let i=spaces.length-1;i>=0;i--)if(inside(p,spaces[i].points))return i;return -1;};
  const uniqueValidPoint=p=>p.every(Number.isFinite);
  const beginEdit=(kind,p,index=-1)=>{snapshot();pointer={kind,start:p,base:clone(selectedSpace().points),index,shapeType:selectedSpace().type,center:centroid(selectedSpace().points),angle:kind==='rotate'?Math.atan2(p[1]-centroid(selectedSpace().points)[1],p[0]-centroid(selectedSpace().points)[0]):0};};
  const onDown=event=>{
    if(!imageReady)return;
    const p=point(event);canvas.focus();canvas.setPointerCapture(event.pointerId);
    if(mode==='rectangle'){draft={start:p,current:p};pointer={kind:'draw',start:p};draw();return;}
    const existing=selectedSpace(),radius=Math.max(11,canvas.width/105);
    if(existing&&existing.points.length===4&&distance(rotateHandle(existing),p)<radius){beginEdit('rotate',p);return;}
    if(existing){const existingVertex=nearest(existing.points,p,radius);if(existingVertex>=0){beginEdit('vertex',p,existingVertex);return;}if(existing.points.length===4){const existingSide=nearest(edgeMidpoints(existing),p,radius);if(existingSide>=0){beginEdit('side',p,existingSide);return;}}}
    const hit=shapeAt(p);
    if(hit<0){selected=-1;emit();draw();return;}
    selected=hit;const space=selectedSpace(),vertex=nearest(space.points,p,radius);
    if(vertex>=0){beginEdit('vertex',p,vertex);draw();return;}
    if(space.points.length===4){const midpoints=edgeMidpoints(space),side=nearest(midpoints,p,radius);if(side>=0){beginEdit('side',p,side);draw();return;}}
    beginEdit('move',p);draw();
  };
  const onMove=event=>{
    if(!pointer)return;const p=point(event,pointer.kind!=='rotate');
    if(pointer.kind==='draw'){draft.current=p;draw();return;}
    const space=selectedSpace();if(!space)return;
    if(pointer.kind==='move'){
      let dx=p[0]-pointer.start[0],dy=p[1]-pointer.start[1];
      space.points=translateShape(pointer.base,dx,dy,canvas.width,canvas.height);
    }
    if(pointer.kind==='vertex'){
      space.points=editCorner(pointer.base,pointer.index,p);
      if(space.points.length===4&&pointer.shapeType!=='polygon')space.type='quadrilateral';
    }
    if(pointer.kind==='side'){
      space.points=resizeSide(pointer.base,pointer.index,pointer.start,p,canvas.width,canvas.height);
      if(space.type==='rectangle')space.type='quadrilateral';
    }
    if(pointer.kind==='rotate'){
      const angle=Math.atan2(p[1]-pointer.center[1],p[0]-pointer.center[0]),delta=angle-pointer.angle;
      space.points=rotatePoints(pointer.base,pointer.center,delta);
      if(pointer.shapeType==='rectangle')space.type='rotated_rectangle';
    }
    draw();
  };
  const onUp=event=>{
    if(!pointer)return;const current=pointer;pointer=null;
    if(current.kind==='draw'){
      const p=point(event),points=rectangleVertices(current.start,p),x1=points[0][0],x2=points[2][0],y1=points[0][1],y2=points[2][1];draft=null;
      if(x2-x1>=2&&y2-y1>=2){snapshot();spaces.push({id:nextId(),type:'rectangle',points,zone:''});selected=spaces.length-1;mode='select';parentElement.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));}
    }
    if(current.kind==='move'||current.kind==='vertex'||current.kind==='side'||current.kind==='rotate')emit();
    if(current.kind==='draw'&&selected>=0)emit();draw();
  };
  const cancel=()=>{if(pointer&&pointer.kind==='draw'){draft=null;}else if(pointer&&selectedSpace())selectedSpace().points=clone(pointer.base);pointer=null;draw();};
  const action=name=>{
    if(name==='undo'&&undoStack.length){redoStack.push(clone(spaces));const prior=undoStack.pop();spaces.splice(0,spaces.length,...prior);selected=-1;emit();}
    if(name==='redo'&&redoStack.length){undoStack.push(clone(spaces));const next=redoStack.pop();spaces.splice(0,spaces.length,...next);selected=-1;emit();}
    if(name==='delete'&&selectedSpace()){snapshot();spaces.splice(selected,1);selected=-1;emit();}
    if(name==='clear'&&spaces.length){snapshot();spaces.splice(0,spaces.length);selected=-1;emit();}
    draw();
  };
  const onKeyDown=event=>{
    const target=event.target;if(target&&target.closest?.('input,textarea,[contenteditable="true"]'))return;
    const key=event.key.toLowerCase(),modifier=event.ctrlKey||event.metaKey;
    if(key==='escape'){event.preventDefault();cancel();if(mode==='rectangle'){mode='select';parentElement.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));}if(selected>=0){selected=-1;emit();}draw();return;}
    if(modifier&&key==='z'){event.preventDefault();action(event.shiftKey?'redo':'undo');return;}
    if(modifier&&key==='y'){event.preventDefault();action('redo');return;}
    if((key==='delete'||key==='backspace')&&selectedSpace()){event.preventDefault();action('delete');}
  };

  canvas.onpointerdown=onDown;canvas.onpointermove=onMove;canvas.onpointerup=onUp;canvas.onpointercancel=cancel;
  parentElement.onkeydown=onKeyDown;
  parentElement.querySelectorAll('[data-mode]').forEach(button=>button.onclick=()=>setMode(button.dataset.mode));
  parentElement.querySelectorAll('[data-action]').forEach(button=>button.onclick=()=>action(button.dataset.action));
  parentElement.querySelector('[data-action="undo"]').disabled=undoStack.length===0;
  parentElement.querySelector('[data-action="redo"]').disabled=redoStack.length===0;
  parentElement.querySelector('[data-action="delete"]').disabled=!selectedSpace();
  parentElement.querySelector('[data-action="clear"]').disabled=spaces.length===0;
  parentElement.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));
  draw();
  return ()=>{canvas.onpointerdown=canvas.onpointermove=canvas.onpointerup=canvas.onpointercancel=null;parentElement.onkeydown=null;parentElement.querySelectorAll('button').forEach(button=>button.onclick=null);};
}
