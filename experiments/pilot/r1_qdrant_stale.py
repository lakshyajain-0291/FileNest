"""R1, stale replica: Qdrant RF=2. Ingest half, kill node 2, ingest the other half (node 2 misses
those writes), restart node 2, then search continuously. Does any answer read a stale replica?"""
import json, sys, time
import numpy as np, h5py
from qdrant_client import QdrantClient, models
sys.path.insert(0, "~/fn-r1")
import r1_qdrant as base

N, NQ, K, SHARDS = 100_000, 200, 10, 6
def main():
    with h5py.File("/tmp/annb/glove-100-angular.hdf5") as f:
        X = base.unit(np.asarray(f["train"][:N], dtype=np.float32)); Q = base.unit(np.asarray(f["test"][:NQ], dtype=np.float32))
    truth = [set(np.argsort(-(X @ q))[:K].tolist()) for q in Q]
    base.up()
    c = QdrantClient(url=f"http://127.0.0.1:{base.PORTS[0]}", timeout=30)
    c.create_collection("g", vectors_config=models.VectorParams(size=100, distance=models.Distance.COSINE),
                        shard_number=SHARDS, replication_factor=2, write_consistency_factor=1)
    def ingest(a, b):
        fails = 0
        for s in range(a, b, 2000):
            try: c.upsert("g", points=models.Batch(ids=list(range(s, min(s+2000, b))), vectors=X[s:min(s+2000,b)].tolist()), wait=True)
            except Exception: fails += 1
        return fails
    out = {"system": "qdrant v1.12.6", "rf": 2, "write_consistency_factor": 1}
    out["ingest_first_half_failed_batches"] = ingest(0, N//2)
    base.sh(f"docker kill {base.NAMES[2]}"); time.sleep(3)
    out["ingest_second_half_while_node2_down_failed_batches"] = ingest(N//2, N)
    base.sh(f"docker start {base.NAMES[2]}")
    t0 = time.time(); rounds = []
    for consistency in (None, "all"):
        t0 = time.time()
        while time.time() - t0 < 60:
            rec, err = [], 0
            for q, tr in zip(Q, truth):
                try:
                    kw = {} if consistency is None else {"consistency": models.ReadConsistencyType.ALL}
                    r = c.query_points("g", query=q.tolist(), limit=K, search_params=models.SearchParams(exact=True), **kw)
                    rec.append(len({p.id for p in r.points} & tr) / K)
                except Exception: err += 1
            a = np.array(rec) if rec else np.array([1.0])
            rounds.append({"read_consistency": consistency or "default(1)", "t_after_restart_s": round(time.time()-t0, 1),
                           "answered": len(rec), "errored": err, "recall_mean": round(float(a.mean()), 4),
                           "answered_below_1": int((a < 1).sum())})
            print(json.dumps(rounds[-1]), flush=True)
    out["rounds"] = rounds
    json.dump(out, open("/tmp/r1_qdrant_stale.json", "w"), indent=1)
    base.sh("docker rm -f " + " ".join(base.NAMES) + " >/dev/null 2>&1")
main()
