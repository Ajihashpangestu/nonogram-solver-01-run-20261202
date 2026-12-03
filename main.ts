import{readdirSync as RD,readFileSync as RF,mkdirSync as MD,writeFileSync as WF}from'node:fs';
import{join as J}from'node:path';
const I=process.env.MAKEFUN_INPUT_DIR??'/input',O=process.env.MAKEFUN_OUTPUT_DIR??'/output',U=2;
let work=0;
const FB=new Float64Array(2400),BB=new Float64Array(2400),W1=new Float64Array(80),W0=new Float64Array(80),LP=new Float64Array(81),LZ=new Int32Array(81),DD=new Float64Array(81);
function L(c,a,p){
 work++;
 const n=a.length,m=c.length,st=n+1;
 for(let i=0;i<n;i++){let q=a[i]==1?1:a[i]==0?0:1/(1+Math.exp(-p[i]));W1[i]=q;W0[i]=1-q;LZ[i+1]=LZ[i]+(q==0);LP[i+1]=LP[i]+(q>0?Math.log(q):0)}
 FB.fill(0,0,(m+1)*st);BB.fill(0,0,(m+1)*st);
 FB[0]=1;
 for(let k=0;k<=m;k++){const ko=k*st,no=ko+st,l=k<m?c[k]:0;
  for(let i=0;i<=n;i++){const f=FB[ko+i];if(!f)continue;
   if(i<n)FB[ko+i+1]+=f*W0[i];
   if(k<m&&i+l<=n&&!(LZ[i+l]-LZ[i])){let nx=i+l,sw=1;if(nx<n){sw=W0[nx];nx++}FB[no+nx]+=f*Math.exp(LP[i+l]-LP[i])*sw}}}
 const tot=FB[m*st+n];if(!(tot>0))return null;
 for(let k=m;k>=0;k--){const ko=k*st,no=ko+st,l=k<m?c[k]:0;
  for(let i=n;i>=0;i--){let s=k==m&&i==n?1:0;
   if(i<n)s+=W0[i]*BB[ko+i+1];
   if(k<m&&i+l<=n&&!(LZ[i+l]-LZ[i])){let nx=i+l,sw=1;if(nx<n){sw=W0[nx];nx++}s+=Math.exp(LP[i+l]-LP[i])*sw*BB[no+nx]}
   BB[ko+i]=s}}
 DD.fill(0,0,n+1);
 for(let k=0;k<m;k++){const ko=k*st,no=ko+st,l=c[k];
  for(let s=0;s+l<=n;s++){if(!FB[ko+s]||LZ[s+l]-LZ[s])continue;let nx=s+l,sw=1;if(nx<n){sw=W0[nx];nx++}const w=FB[ko+s]*Math.exp(LP[s+l]-LP[s])*sw*BB[no+nx];DD[s]+=w;DD[s+l]-=w}}
 const out=new Float64Array(n);let cur=0;
 for(let i=0;i<n;i++){cur+=DD[i];out[i]=cur/tot}
 return out;
}
function solve(W,H,R,C){
 const N=W*H;work=0;
 const row=(g,y)=>g.subarray(y*W,y*W+W);
 const col=(g,x)=>{const a=new Int8Array(H);for(let y=0;y<H;y++)a[y]=g[y*W+x];return a};
 const clamp=x=>x>25?25:x<-25?-25:x,logit=p=>{p=p<1e-12?1e-12:p>1-1e-12?1-1e-12:p;return Math.log(p/(1-p))};
 function bp(g,rM,cM,it){
  for(let t=0;t<it;t++){let md=0;
   for(let y=0;y<H;y++){const pr=cM.subarray(y*W,y*W+W),po=L(R[y],row(g,y),pr);if(!po)return null;
    for(let x=0;x<W;x++){const i=y*W+x;if(g[i]!=U)continue;const nv=clamp(.4*rM[i]+.6*clamp(logit(po[x])-pr[x]));md=Math.max(md,Math.abs(nv-rM[i]));rM[i]=nv}}
   for(let x=0;x<W;x++){const pr=new Float64Array(H);for(let y=0;y<H;y++)pr[y]=rM[y*W+x];const po=L(C[x],col(g,x),pr);if(!po)return null;
    for(let y=0;y<H;y++){const i=y*W+x;if(g[i]!=U)continue;const nv=clamp(.4*cM[i]+.6*clamp(logit(po[y])-pr[y]));md=Math.max(md,Math.abs(nv-cM[i]));cM[i]=nv}}
   if(md<1e-3)break}
  const b=new Float64Array(N);for(let i=0;i<N;i++)b[i]=rM[i]+cM[i];return b;
 }
 function prop(g,init){
  const q=[],inq=new Uint8Array(H+W);for(const i of init)if(!inq[i]){q.push(i);inq[i]=1}
  let hd=0;
  while(hd<q.length){const id=q[hd++];inq[id]=0;const len=id<H?W:H,po=L(id<H?R[id]:C[id-H],id<H?row(g,id):col(g,id-H),new Float64Array(len));if(!po)return -1;
   for(let j=0;j<len;j++){const i=id<H?id*W+j:j*W+id-H;if(g[i]==U&&(po[j]<1e-12||po[j]>1-1e-12)){g[i]=po[j]>0.5?1:0;const o=id<H?H+j:j;if(!inq[o]){q.push(o);inq[o]=1}}}}
  let u=0;for(let i=0;i<N;i++)if(g[i]==U)u++;return u;
 }
 function comp(g,b){
  const seen=new Uint8Array(N),comps=[];
  for(let i=0;i<N;i++){if(g[i]!=U||seen[i])continue;const cells=[],lines=new Set(),stack=[i];seen[i]=1;
   while(stack.length){const c=stack.pop();cells.push(c);const y=Math.floor(c/W),x=c%W;lines.add(y);lines.add(H+x);
    for(let j=0;j<W;j++){const idx=y*W+j;if(g[idx]==U&&!seen[idx]){seen[idx]=1;stack.push(idx)}}
    for(let j=0;j<H;j++){const idx=j*W+x;if(g[idx]==U&&!seen[idx]){seen[idx]=1;stack.push(idx)}}}
   comps.push({cells,lines:[...lines]})}
  comps.sort((a,b)=>a.cells.length-b.cells.length);
  for(const cp of comps){const s=cd(g.slice(),cp,b);if(!s)return null;for(const c of cp.cells)g[c]=s[c]}
  return prop(g,Array.from({length:H+W},(_,i)=>i))==0?g:null;
 }
 function cd(g,cp,b){
  if(work>340000)return null;
  let u=prop(g,cp.lines);if(u<0)return null;
  let un=0;for(const c of cp.cells)if(g[c]==U)un++;if(!un)return g;
  for(const i of cp.cells){if(g[i]!=U)continue;let bad1=false,bad0=false,sol=null;
   for(const v of[1,0]){const c=g.slice();c[i]=v;const uu=prop(c,[Math.floor(i/W),H+i%W]);if(uu<0){if(v)bad1=true;else bad0=true}else{let un2=0;for(const cc of cp.cells)if(c[cc]==U)un2++;if(!un2)sol=c}}
   if(sol)return sol;if(bad1&&bad0)return null;if(bad1||bad0){g[i]=bad1?0:1;return cd(g,cp,b)}}
  let bi=-1,bc=-1;for(const i of cp.cells)if(g[i]==U){const c=Math.abs(b[i]);if(c>bc){bc=c;bi=i}}
  if(bi<0)return null;const fav=b[bi]>=0?1:0;
  for(const v of[fav,1-fav]){const c=g.slice();c[bi]=v;const r=cd(c,cp,b);if(r)return r;if(work>340000)return null}
  return null;
 }
 function S(g,rM,cM,d,init){
  if(work>340000)return null;
  let u=prop(g,init);if(u<0)return null;
  if(!u){for(let y=0;y<H;y++)if(!L(R[y],row(g,y),new Float64Array(W)))return null;for(let x=0;x<W;x++)if(!L(C[x],col(g,x),new Float64Array(H)))return null;return g}
  const b=bp(g,rM,cM,d?14:45);if(!b)return null;
  if(u<=320)return comp(g,b);
  const cand=[];for(let i=0;i<N;i++)if(g[i]==U)cand.push(i);
  cand.sort((x,y)=>Math.abs(b[y])-Math.abs(b[x]));
  const batch=cand.filter(i=>Math.abs(b[i])>=6).slice(0,250);
  if(batch.length>1){const c=g.slice(),touched=new Set();for(const i of batch){c[i]=b[i]>=0?1:0;touched.add(Math.floor(i/W));touched.add(H+i%W)}const r=S(c,rM.slice(),cM.slice(),d+1,[...touched]);if(r)return r;if(work>340000)return null}
  const best=cand[0],fav=b[best]>=0?1:0;
  for(const v of[fav,1-fav]){const c=g.slice();c[best]=v;const r=S(c,rM.slice(),cM.slice(),d+1,[Math.floor(best/W),H+best%W]);if(r)return r;if(work>340000)return null}
  return null;
 }
 const s=S(new Int8Array(N).fill(U),new Float64Array(N),new Float64Array(N),0,Array.from({length:H+W},(_,i)=>i));
 if(s)return s;
 const g=new Int8Array(N).fill(U),b=bp(g,new Float64Array(N),new Float64Array(N),45);
 if(b)for(let i=0;i<N;i++)g[i]=b[i]>=0?1:0;
 return g;
}
for(const id of RD(I).sort()){
 const ls=RF(J(I,id,'puzzle.txt'),'utf8').trim().split('\n'),[W,H]=ls[0].split(' ').map(Number),pa=l=>l.trim()=='0'?[]:l.trim().split(' ').map(Number);
 const R=ls.slice(1,1+H).map(pa),C=ls.slice(1+H,1+H+W).map(pa),g=solve(W,H,R,C),rows=[];
 for(let y=0;y<H;y++){let s='';for(let x=0;x<W;x++)s+=g[y*W+x]==1?'#':'.';rows.push(s)}
 MD(J(O,id),{recursive:true});WF(J(O,id,'solution.txt'),rows.join('\n')+'\n');
}
