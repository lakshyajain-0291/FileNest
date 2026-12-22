"""E5 - two candidate POSITIVE results.
 P1 LOCALITY-PRESERVING PLACEMENT. FileNest hashes the creation-time tagging vector
    to get a DHT key, which scatters semantically-adjacent regions uniformly over
    peers. E4 showed every query then contacts ALL peers. Test: assign a whole
    depth-1 subtree to one peer instead. Does fan-out collapse?
 P2 lambda sweep in the regime where pruning is ACTIVE (E4 tested only beta=80,
    where beta+psi saturates, so lambda did nothing). Sweep beta=50..70."""
import json, math, sys, time, hashlib
import numpy as np
from sklearn.cluster import KMeans

ALPHA1,BETA0,D=62.455872,50.0,3
N,K_ROOTS,SLACK=10000,20,1e-6
CACHE="/tmp/emb10k.npz"

def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)
def sched(a1,aD,md):
    a=[0.0]*md; a[0]=a1
    if md>1:
        g=(aD/a1)**(1/(md-1))
        for d in range(1,md-1): a[d]=a[d-1]*g
        a[md-1]=aD
    return a
class Node:
    __slots__=("vec","count","radius","kids","docs","born","root")
    def __init__(s,e,root):
        s.vec=np.asarray(e,dtype=np.float32).copy(); s.count=1; s.radius=0.0
        s.kids=[]; s.docs=[]; s.born=np.asarray(e,dtype=np.float32).copy(); s.root=root
    def absorb(s,e):
        n=float(s.count)+1.0; prev=s.vec.astype(np.float64); e64=np.asarray(e,dtype=np.float64)
        nxt=(prev+(e64-prev)/n).astype(np.float32); n64=nxt.astype(np.float64)
        pa=prev/np.linalg.norm(prev); na=n64/np.linalg.norm(n64)
        s.radius=min(max(s.radius+math.acos(min(1,max(-1,float(pa@na)))),
                         math.acos(min(1,max(-1,float(na@e64))))),math.pi)
        s.vec=nxt; s.count+=1
def lvlmat(ns): return unit(np.stack([n.vec for n in ns]).astype(np.float64))

def build(E,alphas,roots0):
    roots=[]
    for ri,v in enumerate(roots0):
        n=Node(v,ri); roots.append(n)
    for i,e in enumerate(E):
        lvl,d=roots,0; e32=e.astype(np.float32); cur_root=None
        while True:
            j=-1
            if lvl:
                a=np.arccos(np.clip(lvlmat(lvl)@e,-1,1)); jj=int(np.argmin(a))
                if a[jj]<=alphas[d]: j=jj
            if j<0:
                rid=cur_root if cur_root is not None else len(roots)
                nn=Node(e32,rid); lvl.append(nn)
                for dd in range(d+1,len(alphas)):
                    c=Node(e32,rid); nn.kids.append(c); nn=c
                nn.docs.append(i); break
            if d==0: cur_root=lvl[j].root
            lvl[j].absorb(e)
            if d==len(alphas)-1: lvl[j].docs.append(i); break
            lvl=lvl[j].kids; d+=1
    return roots
def levels(roots,D):
    L=[roots]
    for _ in range(1,D): L.append([k for n in L[-1] for k in n.kids])
    return L
def peer_hash(n,dep,NP):
    h=hashlib.sha256(n.born.tobytes()+bytes([dep])).digest()
    return int.from_bytes(h[:4],'big')%NP
def peer_local(n,dep,NP): return n.root%NP
def descend(roots,q,beta,lam):
    ex=[];vis=[];fr=[(n,1) for n in roots]
    while fr:
        ns=[n for n,_ in fr];M=lvlmat(ns);R=np.array([n.radius for n in ns])
        ok=np.arccos(np.clip(M@q,-1,1))<=beta+lam*R+SLACK
        nx=[]
        for (n,dep),o in zip(fr,ok):
            if not o: continue
            vis.append((n,dep))
            if n.kids: nx.extend((k,dep+1) for k in n.kids)
            else: ex.extend(n.docs)
        fr=nx
    return ex,vis


z=np.load(CACHE); E,C,Q=z["E"],z["C"],z["Q"]
km=KMeans(n_clusters=K_ROOTS,n_init=10,random_state=0).fit(C)
roots=build(E,sched(math.radians(ALPHA1),math.radians(BETA0),D),[unit(c) for c in km.cluster_centers_])
L=levels(roots,D); print("levels",[len(x) for x in L],flush=True)
def alldocs(n):
    if not n.kids: return list(n.docs)
    o=[]
    for k in n.kids: o.extend(alldocs(k))
    return o
rootdocs=[alldocs(r) for r in roots]
def full_count(q,beta,lam):
    """Every distance: client scores all roots; each visited internal node scores its children; leaves score docs."""
    calls=len(roots); fr=list(roots); docs=0; visited=0
    while fr:
        M=lvlmat(fr); R=np.array([n.radius for n in fr])
        ok=np.arccos(np.clip(M@q,-1,1))<=beta+lam*R+SLACK; nx=[]
        for n,o in zip(fr,ok):
            if not o: continue
            visited+=1
            if n.kids: calls+=len(n.kids); nx.extend(n.kids)
            else: docs+=len(n.docs); calls+=len(n.docs)
        fr=nx
    return calls,docs,visited
def d1_count(q,beta):
    a=np.arccos(np.clip(lvlmat(roots)@q,-1,1)); R=np.array([n.radius for n in roots])
    vis=np.nonzero(a<=beta+R+SLACK)[0]
    return len(roots)+sum(len(rootdocs[i]) for i in vis), len(vis)
out=[]
for bd in (53,60,70,80):
    b=math.radians(bd); f=[full_count(q,b,1.0) for q in Q]; h=[full_count(q,b,0.5) for q in Q]; d1=[d1_count(q,b) for q in Q]
    r={"beta":bd,
       "D3_docs_only":round(np.mean([x[1] for x in f])/N,3),
       "D3_all_distances":round(np.mean([x[0] for x in f])/N,3),
       "D3_nodes_visited":round(float(np.mean([x[2] for x in f])),0),
       "D3_lam05_all":round(np.mean([x[0] for x in h])/N,3),
       "D1_all_distances":round(np.mean([x[0] for x in d1])/N,3),
       "D1_roots_visited":round(float(np.mean([x[1] for x in d1])),0),
       "roots_total":len(roots)}
    out.append(r); print(json.dumps(r),flush=True)
json.dump(out,open("/tmp/e7_recount.json","w"))
