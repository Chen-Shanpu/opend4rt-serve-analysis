// Display-only, local inverse depth interpolation. No writes to the measured points.
const photos=new Map(),pending=new Set(),bad=new Set();
const scratch=document.createElement('canvas');
scratch.width=512;scratch.height=256;
const colors=scratch.getContext('2d',{willReadFrequently:true});
function preparePhoto(f){
 if(!f?.photo||photos.has(f)||pending.has(f)||bad.has(f))return;
 const img=new Image();pending.add(f);
 img.onload=()=>{
   pending.delete(f);
   if(img.width!==512||img.height!==256){bad.add(f);return}
   colors.drawImage(img,0,0);
   photos.set(f,colors.getImageData(0,0,512,256).data);
   if(photos.size>8)photos.delete(photos.keys().next().value);
   if(F===f)refresh();
 };
 img.onerror=()=>{pending.delete(f);bad.add(f)};
 img.src='data:image/webp;base64,'+f.photo;
}
const denseCtx=$('dense').getContext('2d',{alpha:true});
let lastField,canvasPixels,depthBuffer;
function field(raw,factor,photo){
 if(lastField?.raw===raw&&lastField.factor===factor&&lastField.photo===photo)return lastField;
 const {xyz,rgb,flags}=raw.grid,frame=raw.frame,c=D.camera;
 const W=128*factor,H=64*factor,count=W*H;
 const pts=new Float32Array(3*count),cls=new Uint8Array(count),pixels=new Uint32Array(count);
 const ids=frame.ids?atob(frame.ids):'';
 const type=new Uint8Array(8192),depth=new Float32Array(8192);
 const eye=c.eye,dir=c.R[2];
 for(let i=0;i<8192;i++){
   const j=i*3;
   depth[i]=(xyz[j]-eye[0])*dir[0]+(xyz[j+1]-eye[1])*dir[1]+(xyz[j+2]-eye[2])*dir[2];
   const id=raw.members[i]||(ids?(ids.charCodeAt(i>>1)>>(4*(i&1)))&15:1);
   // Separate players, floor, rear barrier, tabletop, net and base.
   type[i]=flags[i]&1?id:flags[i]&2?16:flags[i]&8?17:flags[i]&4?
        (Math.abs(xyz[j+1])<.003&&xyz[j+2]>.004?19:18):20;
 }
 const r0=c.ray0,du=c.du,dv=c.dv,hide=raw.floor==='hide';
 const fringe=new Int32Array(8192);fringe.fill(-1);
 if(photo&&hide){
   // A low-resolution mask can include court-coloured pixels at the
   // silhouette. Use a nearby observed floor colour only at the boundary.
   for(let i=0;i<8192;i++)if(type[i]<16&&!raw.members[i]){
     for(let row=-1;row<=1;row++)for(let col=-1;col<=1;col++){
       const u=i%128+col,j=i+128*row+col;
       if(u<0||u>=128||type[j]!==16)continue;
       const k=3*j;
       if(Math.max(rgb[k+1],rgb[k+2])-rgb[k]>35)fringe[i]=k;
     }
   }
 }
 const idx=new Int32Array(4),weight=new Float32Array(4);
 let shown=0;
 for(let y=0;y<H;y++){
   const v=(y+.5)/H,ty=v*64-.5,l=Math.floor(ty),fy=ty-l;
   const y1=128*Math.max(0,l),y2=128*Math.min(63,l+1);
   for(let x=0;x<W;x++){
     const u=(x+.5)/W,tx=u*128-.5,k=Math.floor(tx),fx=tx-k;
     const x1=Math.max(k,0),x2=Math.min(k+1,127);
     idx[0]=y1+x1;idx[1]=y1+x2;idx[2]=y2+x1;idx[3]=y2+x2;
     weight[0]=(1-fx)*(1-fy);weight[1]=fx*(1-fy);weight[2]=(1-fx)*fy;weight[3]=fx*fy;
     let center=idx[(fx>.5?1:0)+(fy>.5?2:0)],id=type[center];
     const q=4*(Math.floor(v*256)*512+Math.floor(u*512));
     let red=0,green=0,blue=0;
     if(photo){
       red=photo[q];green=photo[q+1];blue=photo[q+2];
       // Only refine a cell boundary if image colour supports the change.
       if(type[idx[0]]!==id||type[idx[1]]!==id||type[idx[2]]!==id||type[idx[3]]!==id){
         let best=Infinity;
         for(let p=0;p<4;p++){
           const j=idx[p]*3;
           const e=Math.abs(rgb[j]-red)+Math.abs(rgb[j+1]-green)+Math.abs(rgb[j+2]-blue);
           const cost=Math.min(300,e)-weight[p]*340;
           if(cost<best){best=cost;center=idx[p]}
         }
         id=type[center];
       }
     }
     if(hide&&(id===16||id===17))continue;
     const floorRef=fringe[center];
     if(floorRef>=0&&Math.max(Math.abs(red-rgb[floorRef]),Math.abs(green-rgb[floorRef+1]),
        Math.abs(blue-rgb[floorRef+2]))<22)continue;
     const z=depth[center],limit=id<16?.16:id===16?.68:id===18?.32:.19;
     let t=0,d=0;
     for(let p=0;p<4;p++){
       const i=idx[p],wgt=weight[p];
       if(type[i]!==id||Math.abs(depth[i]-z)>limit)continue;
       t+=wgt;d+=wgt/depth[i];
       if(!photo){red+=rgb[i*3]*wgt;green+=rgb[i*3+1]*wgt;blue+=rgb[i*3+2]*wgt}
     }
     if(!photo){red=Math.round(red/t);green=Math.round(green/t);blue=Math.round(blue/t)}
     const m=y*W+x,j=m*3,dist=t/d;
     cls[m]=id;shown++;
     pts[j]=eye[0]+dist*(r0[0]+u*du[0]+v*dv[0]);
     pts[j+1]=eye[1]+dist*(r0[1]+u*du[1]+v*dv[1]);
     pts[j+2]=eye[2]+dist*(r0[2]+u*du[2]+v*dv[2]);
     pixels[m]=0xff000000|(blue<<16)|(green<<8)|red;
   }
 }
 return lastField={raw,factor,photo,pts,cls,pixels,W,H,count,shown,proj:new Float32Array(3*count)};
}
// Project visibly connected points as small elliptical splats. A software
// depth buffer also covers local-file viewers where WebGL is disabled.
function paintDense(frame,factor){
 const raw=decode(frame),p=field(raw,factor,photos.get(frame));
 const a=p.pts,g=p.proj,ids=p.cls,W=p.W,H=p.H;
 const cv=denseCtx.canvas,ss=Math.min(1.5,dpr),Wc=Math.round(w*ss),Hc=Math.round(h*ss);
 if(!canvasPixels||cv.width!==Wc||cv.height!==Hc){
   cv.width=Wc;cv.height=Hc;
   const im=denseCtx.createImageData(Wc,Hc);
   canvasPixels={im,rgba:new Uint32Array(im.data.buffer)};
   depthBuffer=new Float32Array(Wc*Hc);
 }
 const colors=canvasPixels.rgba,Z=depthBuffer;colors.fill(0);Z.fill(-Infinity);
 const sx=S*ss,cx=(w*.5+shift[0])*ss-.5,cy=(h*.5+shift[1])*ss-.5;
 for(let i=0;i<p.count;i++){
   if(!ids[i])continue;
   const j=3*i,x=a[j]-cam[0],y=a[j+1]-cam[1],z=a[j+2]-cam[2];
   const d=x*N[0]+y*N[1]+z*N[2],s=sx/(1-perspective*d);
   g[j]=cx+s*(x*R[0]+y*R[1]+z*R[2]);
   g[j+1]=cy-s*(x*U[0]+y*U[1]+z*U[2]);
   g[j+2]=d;
 }
 // Scales follow the local world-space footprint rather than webcam zoom.
 const pitch=sx*D.camera.span[0]/W,core=.55*ss;
 for(let i=0;i<p.count;i++){
   const id=ids[i];if(!id)continue;
   const j=i*3,x=g[j],y=g[j+1],z=g[j+2];
   if(x<-32||y<-32||x>=Wc+32||y>=Hc+32)continue;
   let ax=0,ay=0,bx=0,by=0;
   const col=i%W;
   const s=pitch/(1-perspective*z);
   const cap=Math.min(32*ss,Math.max(2,s*(id===16?7:id===18?8.5:2.7)));
   const sq=cap*cap;
   for(let direction=0;direction<2;direction++){
     let tx=0,ty=0,n=0;
     for(let sign=-1;sign<=1;sign+=2){
       if(!direction&&(col+sign<0||col+sign>=W))continue;
       const k=i+sign*(direction?W:1);
       if(ids[k]!==id)continue;
       const u=(g[3*k]-x)*sign,v=(g[3*k+1]-y)*sign;
       if(u*u+v*v>sq||Math.abs(g[3*k+2]-z)>(id===16?.4:.125))continue;
       tx+=u;ty+=v;n++;
     }
     if(!n){tx=direction?0:s;ty=direction?s:0}
     else if(n===2){tx*=.5;ty*=.5}
     if(direction){bx=tx;by=ty}else{ax=tx;ay=ty}
   }
   const c=.60,eps=core*core;
   const xx=c*(ax*ax+bx*bx)+eps,yy=c*(ay*ay+by*by)+eps,xy=c*(ax*ay+bx*by);
   const det=xx*yy-xy*xy,rx=Math.sqrt(xx),ry=Math.sqrt(yy);
   const l=Math.max(0,Math.ceil(x-rx)),r=Math.min(Wc-1,Math.floor(x+rx));
   const b=Math.max(0,Math.ceil(y-ry)),t=Math.min(Hc-1,Math.floor(y+ry));
   const color=p.pixels[i];
   for(let v=b;v<=t;v++){
     const dy=v-y,by=xx*dy*dy,k2=2*xy*dy;
     for(let u=l,k=v*Wc+l;u<=r;u++,k++){
       if(z<Z[k])continue;
       const dx=u-x;
       if(dx*(yy*dx-k2)+by>det)continue;
       colors[k]=color;Z[k]=z;
     }
   }
 }
 denseCtx.putImageData(canvasPixels.im,0,0);
 return p;
}
