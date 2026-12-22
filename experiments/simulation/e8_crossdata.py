"""E8 - Fable's data-vs-general test. Every distance counted. Per-query radius = its k-th NN
angle, so the answer fraction is fixed (1e-3 on 100k) and the exact ceiling is 1/answer-fraction.
Schedule rule mirrors the deployed one: K=20 bootstrap roots, alpha1 = eta(0.95) quantile,
alpha_D = beta0 = median query radius, clamped below alpha1 as NewSchedule requires."""
import json, math, sys, time
import numpy as np
from sklearn.neighbors import BallTree
from sklearn.cluster import KMeans
SMALL = "--small" in sys.argv
NQ = 20 if SMALL else 100
def unit(x): n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)
def chord(rad): return 2*math.sin(rad/2)

class Node:
    __slots__=("vec","count","radius","kids","docs","kmat")
    def __init__(s,e): s.vec=np.array(e,dtype=np.float64); s.count=1; s.radius=0.0; s.kids=[]; s.docs=[]; s.kmat=None
    def absorb(s,e):
        n=s.count+1.0; p=s.vec; x=p+(e-p)/n
        pa=p/np.linalg.norm(p); xa=x/np.linalg.norm(x)
        s.radius=min(max(s.radius+math.acos(min(1,max(-1,pa@xa))),math.acos(min(1,max(-1,xa@e)))),math.pi)
        s.vec=x; s.count+=1

class Tree:
    def __init__(s,alphas,roots0):
        s.al=alphas; s.roots=[Node(r) for r in roots0]
        s.R=unit(np.stack([r.vec for r in s.roots]))          # cached unit root matrix
    def insert(s,e,doc):
        a=np.arccos(np.clip(s.R@e,-1,1)); j=int(np.argmin(a))
        if a[j]>s.al[0]:
            n=Node(e); s.roots.append(n); s.R=np.vstack([s.R,e[None]]); cur=n
            for _ in range(1,len(s.al)): c=Node(e); cur.kids.append(c); cur=c
            cur.docs.append(doc); return
        r=s.roots[j]; r.absorb(e); s.R[j]=unit(r.vec)
        lvl,d=r.kids,1
        while True:
            if d==len(s.al): r.docs.append(doc); return
            if lvl:
                M=unit(np.stack([n.vec for n in lvl])); a=np.arccos(np.clip(M@e,-1,1)); j=int(np.argmin(a))
            if not lvl or a[j]>s.al[d]:
                n=Node(e); lvl.append(n); cur=n
                for _ in range(d+1,len(s.al)): c=Node(e); cur.kids.append(c); cur=c
                cur.docs.append(doc); return
            lvl[j].absorb(e)
            if d==len(s.al)-1: lvl[j].docs.append(doc); return
            r=lvl[j]; lvl=r.kids; d+=1
    def finalize(s):
        def rec(n):
            if n.kids:
                n.kmat=unit(np.stack([k.vec for k in n.kids])); ds=[]
                for k in n.kids: ds.extend(rec(k))
                return ds
            return list(n.docs)
        s.rootdocs=[rec(r) for r in s.roots]
    def cost_full(s,q,beta):
        calls=len(s.roots); a=np.arccos(np.clip(s.R@q,-1,1))
        fr=[s.roots[i] for i in np.nonzero(a<=beta+np.array([r.radius for r in s.roots])+1e-6)[0]]
        while fr:
            nx=[]
            for n in fr:
                if n.kids:
                    calls+=len(n.kids)
                    a=np.arccos(np.clip(n.kmat@q,-1,1)); R=np.array([k.radius for k in n.kids])
                    nx.extend(k for k,o in zip(n.kids,a<=beta+R+1e-6) if o)
                else: calls+=len(n.docs)
            fr=nx
        return calls
    def cost_d1(s,q,beta):
        a=np.arccos(np.clip(s.R@q,-1,1)); vis=np.nonzero(a<=beta+np.array([r.radius for r in s.roots])+1e-6)[0]
        return len(s.roots)+sum(len(s.rootdocs[i]) for i in vis)

def run(name,X,Q,boot,k):
    t0=time.perf_counter(); n=len(X); r={"dataset":name,"n":n,"dim":X.shape[1],"queries":len(Q),"k":k,"answer_frac":k/n}
    A=np.arccos(np.clip(Q@X.T,-1,1)); betas=np.sort(A,axis=1)[:,k-1]
    r["beta_median_deg"]=round(math.degrees(float(np.median(betas))),2)
    r["qdoc_mean_sd_deg"]=[round(math.degrees(float(A.mean())),2),round(math.degrees(float(A.std())),2)]
    S=X[:3000]; G=np.arccos(np.clip(S@S.T,-1,1)); np.fill_diagonal(G,9)
    nn=G.min(1); r["nn_median_deg"]=round(math.degrees(float(np.median(nn))),2)
    r["pair_median_deg"]=round(math.degrees(float(np.median(G[np.triu_indices(len(S),1)]))),2)
    r["relative_contrast"]=round(r["pair_median_deg"]/max(r["nn_median_deg"],1e-9),2)
    bt=BallTree(X,leaf_size=32); tot=0
    for q,b in zip(Q,betas):
        bt.reset_n_calls(); bt.query_radius(q[None],r=chord(b)+1e-9); tot+=bt.get_n_calls()
    r["balltree_cost"]=round(tot/len(Q)/n,4)
    km=KMeans(n_clusters=20,n_init=4,random_state=0).fit(boot); cen=unit(km.cluster_centers_)
    aa=np.arccos(np.clip(np.einsum("ij,ij->i",unit(boot),cen[km.labels_]),-1,1))
    a1=float(np.quantile(aa,0.95)); b0=float(np.median(betas)); clamped=b0>=a1
    if clamped: b0=0.9*a1
    r.update({"alpha1_deg":round(math.degrees(a1),2),"alphaD_deg":round(math.degrees(b0),2),"beta0_clamped":clamped})
    g=(b0/a1)**0.5; al=[a1,a1*g,b0]
    T=Tree(al,list(cen))
    for i,x in enumerate(X): T.insert(x,i)
    T.finalize()
    lv=[len(T.roots)]; cur=T.roots
    for _ in range(2): cur=[k for n in cur for k in n.kids]; lv.append(len(cur))
    r["tagging_vectors"]=lv; r["docs_per_leaf"]=round(n/lv[-1],2)
    r["filenest_D3_cost"]=round(float(np.mean([T.cost_full(q,b) for q,b in zip(Q,betas)]))/n,4)
    r["filenest_D1_cost"]=round(float(np.mean([T.cost_d1(q,b) for q,b in zip(Q,betas)]))/n,4)
    r["runtime_s"]=round(time.perf_counter()-t0,1)
    print(json.dumps(r),flush=True); return r

import h5py
rng=np.random.default_rng(0); out=[]
N=5000 if SMALL else 100000
for name in ("sift-128-euclidean","glove-100-angular","nytimes-256-angular"):
    with h5py.File(f"/tmp/annb/{name}.hdf5","r") as f:
        tr=f["train"]; idx=np.sort(rng.choice(len(tr),N+1500,replace=False))
        D_=unit(np.asarray(tr[idx],dtype=np.float64)); Q=unit(np.asarray(f["test"][:NQ],dtype=np.float64))
    out.append(run(name,D_[:N],Q,D_[N:],max(1,N//1000)))

z=np.load("/tmp/emb10k.npz"); Eq,Cq,Qq=z["E"],z["C"],z["Q"]
out.append(run("20ng-qwen3-asym",Eq[:N] if SMALL else Eq,Qq,Cq,10))
if not SMALL:
    from sklearn.datasets import fetch_20newsgroups
    from sentence_transformers import SentenceTransformer
    ng=fetch_20newsgroups(subset="all",remove=("headers","footers","quotes"),shuffle=True,random_state=42)
    tx=[t.strip() for t in ng.data if len(t.strip())>200]
    qs=[l.split("\t")[1] for l in open("/tmp/topics.tsv",encoding="utf-8").read().splitlines() if l.strip()]
    m=SentenceTransformer("BAAI/bge-base-en-v1.5",device="cuda"); m.max_seq_length=512
    enc=lambda t: unit(np.asarray(m.encode(t,batch_size=64,normalize_embeddings=True),dtype=np.float64))
    out.append(run("20ng-bge-base-sym",enc(tx[:10000]),enc(qs),enc(tx[10000:11500]),10))
json.dump(out,open("/tmp/e8_result.json" if not SMALL else "/tmp/e8_small.json","w"),indent=1)
print("WROTE",flush=True)
