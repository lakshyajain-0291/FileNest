"""R1 pilot, Qdrant: does a 3-node cluster silently lose recall when a node dies?
exact=True makes every shard brute-force, so any recall < 1 comes from the fault, not from HNSW."""
import json, subprocess, sys, time
import numpy as np, h5py
from qdrant_client import QdrantClient, models

N, NQ, K, SHARDS = 100_000, 200, 10, 6
RF = int(sys.argv[1]) if len(sys.argv) > 1 else 1
NAMES = ["fnr1-q0", "fnr1-q1", "fnr1-q2"]
PORTS = [16333, 16334, 16335]

def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
def unit(x): return x / np.linalg.norm(x, axis=1, keepdims=True)

def up():
    sh("docker rm -f " + " ".join(NAMES) + " >/dev/null 2>&1; docker network create fnr1-net >/dev/null 2>&1")
    for i, (n, p) in enumerate(zip(NAMES, PORTS)):
        boot = "--uri http://fnr1-q0:6335" if i == 0 else "--bootstrap http://fnr1-q0:6335"
        r = sh(f"docker run -d --name {n} --network fnr1-net -p 127.0.0.1:{p}:6333 "
               f"--ulimit nofile=65536:65536 --cpus 8 -e QDRANT__CLUSTER__ENABLED=true -e QDRANT__SERVICE__MAX_WORKERS=4 -e QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS=4 qdrant/qdrant:v1.12.6 ./qdrant {boot}")
        if r.returncode: sys.exit(r.stderr)
        time.sleep(4)
    time.sleep(6)

def main():
    with h5py.File("/tmp/annb/glove-100-angular.hdf5") as f:
        X = unit(np.asarray(f["train"][:N], dtype=np.float32)); Q = unit(np.asarray(f["test"][:NQ], dtype=np.float32))
    truth = [set(np.argsort(-(X @ q))[:K].tolist()) for q in Q]
    up()
    c = QdrantClient(url=f"http://127.0.0.1:{PORTS[0]}", timeout=30)
    c.create_collection("g", vectors_config=models.VectorParams(size=100, distance=models.Distance.COSINE),
                        shard_number=SHARDS, replication_factor=RF)
    for s in range(0, N, 2000):
        c.upsert("g", points=models.Batch(ids=list(range(s, min(s + 2000, N))), vectors=X[s:s + 2000].tolist()), wait=True)
    out = {"system": "qdrant v1.12.6", "nodes": 3, "shards": SHARDS, "replication_factor": RF, "n": N, "k": K,
           "count": c.count("g", exact=True).count}
    def phase(name):
        rec, err, n_ok, errs = [], 0, 0, {}
        for q, t in zip(Q, truth):
            try:
                r = c.query_points("g", query=q.tolist(), limit=K, search_params=models.SearchParams(exact=True))
                got = {p.id for p in r.points}; rec.append(len(got & t) / K); n_ok += 1
            except Exception as e:
                err += 1; m = type(e).__name__ + ": " + str(e)[:90]; errs[m] = errs.get(m, 0) + 1
        ok = np.array(rec) if rec else np.array([1.0])
        res = {"answered": n_ok, "errored": err,
               "answered_recall_mean": round(float(ok.mean()), 4),
               "answered_with_recall_below_1": int((ok < 1).sum()),
               "error_kinds": errs}
        out[name] = res; print(name, json.dumps(res), flush=True)
    phase("healthy")
    sh(f"docker kill {NAMES[2]}"); time.sleep(3)
    phase("node2_killed")
    sh(f"docker start {NAMES[2]}"); time.sleep(20)
    phase("node2_restarted")
    json.dump(out, open(f"/tmp/r1_qdrant_rf{RF}.json", "w"), indent=1)
    sh("docker rm -f " + " ".join(NAMES) + " >/dev/null 2>&1")

if __name__ == "__main__":
    main()
