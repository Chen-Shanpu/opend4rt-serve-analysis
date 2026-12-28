// The left panel is the native crop from the current exposure, with no overlays.
let inspect=false,freshPlay=true;
function flightRange(){
 const first=D.frames.findIndex(a=>a.f===(D.proof?.begin??D.pointFrames[0]));
 const last=D.frames.findIndex(a=>a.f===D.pointFrames[D.pointFrames.length-1]);
 return [Math.max(first,0),last<0?D.frames.length-1:last]
}
const detail=$('detail').getContext('2d'),fullProof=$('proofPanel').getContext('2d');
const nativePhotos=new Map();
function getNative(f){
 if(!f?.native)return;
 if(!nativePhotos.has(f)){
   const im=new Image();
   im.onload=()=>{if(f===F)refresh()};
   im.src='data:image/png;base64,'+f.native;
   nativePhotos.set(f,im);
   if(nativePhotos.size>12)nativePhotos.delete(nativePhotos.keys().next().value);
 }
 const img=nativePhotos.get(f);
 return img.complete&&img.naturalWidth?img:null;
}
function sampleIndex(){
 if(active>=0)return active;
 let i=D.frames.indexOf(F);
 while(i>0&&D.proof?.duplicate.includes(D.frames[i].f))i--;
 return D.pointFrames.indexOf(D.frames[i].f);
}
function currentBall(ctx,proj){
 const i=sampleIndex();if(i<0||!$('showPath').checked)return;
 const [x,y]=proj(D.fitted[i]);
 // The physical radius is 20 mm. Show a hollow locator outside the ball.
 const r=clamp(.020*S/(1-dot(diff(D.fitted[i],cam),N)*perspective)+3.5,6,42);
 ctx.save();
 for(const [col,lw] of [['#382612',3.9],['#ffcb61',2.25]]){
   ctx.beginPath();
   for(let k=0;k<4;k++)ctx.arc(x,y,r,TAU*(k+.075)/4,TAU*(k+.925)/4);
   ctx.strokeStyle=col;ctx.lineWidth=lw;ctx.stroke();
 }
 ctx.restore();
}
function nativeView(){
 const ev=D.proof;
 $('proofBox').hidden=$('proofView').hidden=!ev;
 if(!ev)return;
 const i=sampleIndex(),repeat=active<0&&ev.duplicate.includes(F.f);
 const state=repeat?'重复曝光':i<0?(F.f<D.pointFrames[0]?'离手附近':'已过跟踪段'):
             Math.abs(ev.steps[i]-ev.apex)<.51?'最高点附近':ev.steps[i]<ev.apex?'上升':'下降';
 const im=getNative(F);getNative(D.frames[D.frames.indexOf(F)+1]);
 $('nativeFrame').textContent='F'+F.f+' · '+state;
 const [pw,ph]=planeSize(detail);
 const [x0,y0,cw,ch]=ev.box;
 const f=n=>n.toFixed(2);
 const small=(ctx,x,y,s)=>{if(im)ctx.drawImage(im,x,y,cw*s,ch*s)};
 const scale=Math.min(pw/cw,ph/ch);
 small(detail,(pw-cw*scale)/2,(ph-ch*scale)/2,scale);
 $('pix').textContent=i>=0&&!repeat?'本帧偏差 '+f(ev.pix[i])+' px　留出 '+f(ev.cvErr[i])+' px':
   repeat?'重复画面，仅计一次。':'本帧未参与球心拟合。';
 $('stage').classList.toggle('evidenceOn',inspect);
 $('proofView').setAttribute('aria-pressed',String(inspect));
 $('enlarge').textContent=inspect?'返回点云':'放大核对';
 $('reset').disabled=inspect;
 for(const e of document.querySelectorAll('[data-view]'))if(inspect)e.setAttribute('aria-pressed','false');
 document.querySelector('.legend').hidden=inspect;
 $('sceneLine').hidden=inspect||!D.canRestore;
 if(!inspect)return;
 const p=fullProof,[W,H]=planeSize(p),stack=W<565;
 const cellW=stack?W:(W-12)/2,cellH=stack?(H-26)/2:H-33;
 const s=Math.min((cellW-18)/cw,(cellH-39)/ch);
 for(let k=0;k<2;k++){
   const center=stack?W/2:k*(cellW+12)+cellW/2;
   const top=stack?k*cellH:0;
   const x=center-cw*s/2,y=top+31+Math.max(0,(cellH-36-ch*s)/2);
   text(p,k?'同帧轨迹投影':'原片  F'+F.f+'  ·  '+state,[center,top+17],ink,13,'center',true);
   small(p,x,y,s);
   if(!k||!im||F.f>D.pointFrames.at(-1))continue;
   const flat=q=>[x+(q[0]-x0+.5)*s,y+(q[1]-y0+.5)*s];
   const paths=ev.path.map(flat);
   p.save();p.beginPath();p.rect(x,y,cw*s,ch*s);p.clip();
   line(p,paths,'#ffffffeb',3.5);line(p,paths,navy,1.8);
   for(let m=0;m<ev.uv.length;m++)if(m!==i)circle(p,flat(ev.uv[m]),2.4,teal,'#fff',1.2);
   if(i>=0){
     const q=flat(ev.uv[i]),r=clamp(s*3.8,7,22);
     circle(p,q,r,'transparent','#182b37',3.4);circle(p,q,r,'transparent','#ffce66',2);
     circle(p,flat(ev.fitted[i]),3,navy,white,1.1);
     const [X,Y]=flat(ev.cv[i]);
     for(const [color,size] of [[white,3],['#8a3567',1.5]]){
       line(p,[[X-5,Y],[X+5,Y]],color,size);line(p,[[X,Y-5],[X,Y+5]],color,size);
     }
   }
   p.restore();
 }
 text(p,F.f>D.pointFrames.at(-1)?'已超出跟踪段。':i<0?'蓝线为本次抛球的拟合轨迹。':'金环为原片取点，蓝线为拟合，十字为留出预测。',[W/2,H-13],slate,stack?11:13);
 $('guide').textContent='本回合 '+ev.uv.length+' 个独立球心　重投影 RMS '+f(ev.rms)+' px　留一预测 RMS '+f(ev.cvRms)+' px';
}
function flipProof(){
 if(!D.proof)return;
 inspect=!inspect;refresh();
}
$('proofView').onclick=$('enlarge').onclick=flipProof;

