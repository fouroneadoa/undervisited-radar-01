import{readdirSync,readFileSync,writeFileSync,mkdirSync}from"node:fs";
const Y=[.3978,5.8148,1.0246,-.0578,5.5943,1.1237,.0506,-.0012,.1711,.4516,-.0357,.3619,.3185,.0522,.0305,.3947,2.4101,.6248,.3711,-2.2777,1.0415,.2268,5.8505,1.0766,-.1127,6.8773,1.2095,.4781,-1.2732,1.4071];
const O=[.2595,4.4878,1.6191,.2543,4.5113,1.6052,.674,.0196,.0812,-.1101,.0002,.2566,.2761,-.0563,.1581,.4178,.2225,1.0156,.2242,.6464,.2729,.2494,.0525,.0297,.2046,2.4692,.6188,.1685,8.2803,1.2138,-.1204,4.0484,1.2159,.2484,-3.546,1.6527,-.3724,.1564,.1154,-.3087,1.439,1.7336,.0547,1.0287,.3099,-.0779,-6.2455,4.7001,.0455,-.0235,.2645];
const I=[0,1,2,5,7,8,11,17,9,15],L=Math.log;
const M=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:0;
const C=(v,a,b)=>v<a?a:v>b?b:v;
function S(y){let n=y.length,m=(n-1)/2,u=M(y),a=0,b=0;for(let i=0;i<n;i++){let d=i-m;a+=d*(y[i]-u);b+=d*d}return b?a/b:0}
function P(g){let d=g.daily_visits,n=d.length,l=d[n-1],m3=M(d.slice(-3)),z=[],s=0,x=0,j=0;
for(let i=0;i<n;i++){if(d[i]>0){z.push(d[i]);s+=d[i]}if(d[i]>x){x=d[i];j=i}}
let q=z.length,f=q?z[0]:0,a=q>=3?S(z.map(v=>L(v))):q==2?L(z[1]/Math.max(z[0],1)):0,e=[];
for(let i=j+1;i<n;i++)if(d[i]>0)e.push(d[i]);
let p=e.length>=2?S(e.map(v=>L(v))):0,r=q?L(Math.max(l,1)/Math.max(f,1)):0,w=(1e5-g.visits)/30,v=g.visits;
let A=[L(Math.max(l,1)),L(Math.max(m3,1)),a,C(S(d.slice(-3).map(v=>L(v+1))),-1,1),p,r,q?l/Math.max(x,1):0,v?g.favorites/v:0,L(Math.max(g.avg_session_min,.5)),L(Math.max(v,1)),L(Math.max(g.days_since_release,1)),L(Math.max(l/Math.max(w,1),.001)),q?x/Math.max(s,1):0,Math.min(m3/Math.max(M(d.slice(-10,-3)),1),10),m3/Math.max(M(d.slice(-7)),1),j-n+1,L(Math.max(l/Math.max(m3,1),.01)),L(Math.max(f,1))];
let t,z2;
if(q<=6){t=Y;z2=-3.6356;for(let k=0;k<10;k++)z2+=t[3*k]*((A[I[k]]-t[3*k+1])/t[3*k+2])}
else{t=O;z2=-4.2518;for(let k=0;k<17;k++)z2+=t[3*k]*((A[k]-t[3*k+1])/t[3*k+2])}
return[1/(1+Math.exp(-z2)),q<=6]}
let F=readdirSync("/input").filter(f=>f.endsWith(".in")).sort()[0],D=F.slice(0,-3),G=JSON.parse(readFileSync("/input/"+F,"utf8")).games,n=Math.max(...G.map(g=>g.daily_visits.length)),T=new Array(n).fill(0);
for(let g of G)for(let j=0;j<g.daily_visits.length;j++)T[j]+=g.daily_visits[j];
let R=T[0]>0?T[n-1]/T[0]:T[n-1]>0?99:1,K=[];
if(R>=1.05){let c=R<1.3?3:R<=1.7?7:10;K=G.filter(g=>g.visits<25000).map(g=>{let a=P(g);return{id:g.id,p:a[0],y:a[1]}}).filter(a=>a.p>=(a.y?.25:.2)).sort((a,b)=>b.p-a.p||(a.id<b.id?-1:1)).slice(0,c).map(a=>a.id)}
function V(K,G,R){let c=R<1.05?0:R<1.3?3:R<=1.7?7:10;if(K.length>c)throw new Error("picks exceed cap");let s=new Set;for(let id of K){if(s.has(id))throw new Error("dup pick");s.add(id);let g=G.find(x=>x.id===id);if(!g||g.visits>=25000)throw new Error("bad pick")}}
V(K,G,R);
mkdirSync("/output",{recursive:true});
writeFileSync("/output/"+D+".out",JSON.stringify({ranked:K})+"\n");
function W(D,K){let o=JSON.parse(readFileSync("/output/"+D+".out","utf8"));if(!o||!Array.isArray(o.ranked)||o.ranked.length!==K.length)throw new Error("bad output");for(let i=0;i<K.length;i++)if(o.ranked[i]!==K[i])throw new Error("output mismatch")}
W(D,K);
