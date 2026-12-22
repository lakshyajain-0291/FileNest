"""E0 verification. Fixes three possible invalidators of the first run:
 V1 proper tree DESCENT (first run tested leaves independently -> cost may be wrong)
 V2 K=20 bootstrap seeding from C0 (deployed genesis has roots=20; first run started empty)
 V3 seed sensitivity + does the bootstrap reproduce alpha1=62.456 at eta=0.95?
 V4 self-check: exactness - with lambda=1 a descent must never miss a brute-force match."""
import json, math, sys, time
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.cluster import KMeans
from filenest.sdk.embedder import EmbedderClient

ALPHA1, BETA0, D = 1.0900606062651061, 0.8726646259971648, 3
N_DOCS, N_C0, K_ROOTS, ETA = 1000, 1500, 20, 0.95
SLACK = 1e-6

def schedule(a1,b0,md):
    a=[0.0]*md; a[0]=a1
    if md>1:
        g=(b0/a1)**(1/(md-1))
        for d in range(1,md-1): a[d]=a[d-1]*g
        a[md-1]=b0
    return a
def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True); return x/np.maximum(n,1e-12)
def ang(u,v): return math.acos(min(1.0,max(-1.0,float(np.dot(unit(u),unit(v))))))

class Node:
    __slots__=("vec","count","radius","kids","docs")
    def __init__(s,e): s.vec=np.asarray(e,dtype=np.float32).copy(); s.count=1; s.radius=0.0; s.kids=[]; s.docs=[]
    def absorb(s,e):
        n=float(s.count)+1.0; prev=s.vec.astype(np.float64); e64=np.asarray(e,dtype=np.float64)
        nxt=(prev+(e64-prev)/n).astype(np.float32)
        s.radius=min(max(s.radius+ang(prev,nxt.astype(np.float64)), ang(nxt.astype(np.float64),e64)), math.pi)
        s.vec=nxt; s.count+=1

def decide(e,cands,alpha):
    if not cands: return -1
    T=unit(np.stack([c.vec for c in cands]).astype(np.float64))
    a=np.arccos(np.clip(T@unit(np.asarray(e,dtype=np.float64)),-1,1))
    i=int(np.argmin(a)); return i if a[i]<=alpha else -1

def insert(roots,e,alphas,doc):
    lvl,d=roots,0
    while True:
        i=decide(e,lvl,alphas[d])
        if i<0:
            n=Node(e); lvl.append(n)
            for dd in range(d+1,len(alphas)): c=Node(e); n.kids.append(c); n=c
            n.docs.append(doc); return
        lvl[i].absorb(e)
        if d==len(alphas)-1: lvl[i].docs.append(doc); return
        lvl=lvl[i].kids; d+=1

def descend(roots,q,beta,lam=1.0):
    """Real search: only visit children of visited nodes. Returns (docs_examined, nodes_visited)."""
    examined=[]; visited=0; frontier=roots; depth=0
    while frontier:
        nxt=[]
        for n in frontier:
            if ang(np.asarray(n.vec,dtype=np.float64),q) <= beta+lam*n.radius+SLACK:
                visited+=1
                if n.kids: nxt.extend(n.kids)
                else: examined.extend(n.docs)
        frontier=nxt; depth+=1
        if depth>len(str(D))+D: break
    return examined,visited

def run(seed, bootstrap):
    ng=fetch_20newsgroups(subset="all",remove=("headers","footers","quotes"),shuffle=True,random_state=seed)
    texts=[t.strip() for t in ng.data if len(t.strip())>200]
    labs=[ng.target_names[y] for t,y in zip(ng.data,ng.target) if len(t.strip())>200]
    docs,dlab=texts[:N_DOCS],labs[:N_DOCS]; c0=texts[N_DOCS:N_DOCS+N_C0]
    qs=[l.split("\t") for l in open(sys.argv[1],encoding="utf-8").read().splitlines() if l.strip()]
    qlab=[a for a,_ in qs]; qtxt=[b for _,b in qs]
    cl=EmbedderClient("127.0.0.1:50051",batch_size=64)
    E=unit(np.asarray(cl.embed_documents(docs),dtype=np.float64))
    C=unit(np.asarray(cl.embed_documents(c0),dtype=np.float64))
    Q=unit(np.asarray(cl.embed_queries(qtxt),dtype=np.float64))
    rel=np.array([[a==b for b in dlab] for a in qlab])
    out={"seed":seed,"bootstrap":bootstrap}

    # V3: does K=20 + eta=0.95 reproduce alpha1 = 62.456 deg?
    km=KMeans(n_clusters=K_ROOTS,n_init=10,random_state=0).fit(C)
    cen=unit(km.cluster_centers_)
    a_assign=np.arccos(np.clip(np.einsum('ij,ij->i',C,cen[km.labels_]),-1,1))
    out["bootstrap_alpha1_eta95_deg"]=round(math.degrees(float(np.percentile(a_assign,ETA*100))),3)
    out["bootstrap_alpha1_max_deg"]=round(math.degrees(float(a_assign.max())),3)

    alphas=schedule(ALPHA1,BETA0,D)
    roots=[]
    if bootstrap:
        for k in range(K_ROOTS):
            m=km.labels_==k
            n=Node(cen[k].astype(np.float32)); n.count=int(m.sum())
            n.radius=float(a_assign[m].max()) if m.any() else 0.0
            # no pre-created child chain (see e2e3.py): phantom empty leaves
            roots.append(n)
    for i,e in enumerate(E): insert(roots,e.astype(np.float32),alphas,i)
    lvl=[roots]
    for d in range(1,D): lvl.append([k for n in lvl[-1] for k in n.kids])
    out["tagging_vectors"]=[len(x) for x in lvl]
    out["docs_per_leaf"]=round(N_DOCS/len(lvl[-1]),3)
    out["psi_deg"]={f"d{d+1}":{"mean":round(math.degrees(float(np.mean([n.radius for n in L]))),2),
                               "max":round(math.degrees(float(np.max([n.radius for n in L]))),2),
                               "at_pi":int(sum(1 for n in L if n.radius>=math.pi-1e-9))} for d,L in enumerate(lvl)}
    out["max_leaf_count"]=int(max(n.count for n in lvl[-1]))

    curve=[]; misses=0; checked=0
    for bdeg in (50,60,65,70,75,80,85):
        b=math.radians(bdeg); ex=[]; vis=[]
        for qi in range(len(Q)):
            e_,v_=descend(roots,Q[qi],b); ex.append(len(set(e_))); vis.append(v_)
            truth=set(np.nonzero(np.arccos(np.clip(E@Q[qi],-1,1))<=b)[0])
            found=set(i for i in set(e_) if math.acos(min(1,max(-1,float(E[i]@Q[qi]))))<=b)
            misses+=len(truth-found); checked+=len(truth)
        qd=np.arccos(np.clip(Q@E.T,-1,1)); hit=qd<=b
        curve.append({"beta_deg":bdeg,
                      "recall_semantic":round(float((hit&rel).sum()/rel.sum()),4),
                      "examined_frac":round(float(np.mean(ex)/N_DOCS),4),
                      "speedup_vs_flat":round(N_DOCS/max(np.mean(ex),1e-9),2),
                      "nodes_visited":round(float(np.mean(vis)),1)})
    out["curve"]=curve
    out["exactness_silent_misses"]=misses; out["exactness_truths_checked"]=checked
    return out

res=[run(42,True), run(42,False), run(7,True)]
json.dump(res,open("/tmp/e0_verify.json","w"),indent=1)
print(json.dumps(res,indent=1))
