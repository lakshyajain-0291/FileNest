"""R1 pilot, Elasticsearch: brute-force (script_score) kNN on a 3-node cluster, 6 shards, 0 replicas.
Kill one node; does search still return HTTP 200 with lower recall, and is the loss visible?"""
import json, subprocess, sys, time
import numpy as np, h5py
from elasticsearch import Elasticsearch, helpers

N, NQ, K, SHARDS = 100_000, 200, 10, 6
REPL = int(sys.argv[1]) if len(sys.argv) > 1 else 0
NAMES = ["fnr1-e0", "fnr1-e1", "fnr1-e2"]
IMG = "docker.elastic.co/elasticsearch/elasticsearch:8.15.1"
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
def unit(x): return x / np.linalg.norm(x, axis=1, keepdims=True)

def up():
    sh("docker rm -f " + " ".join(NAMES) + " >/dev/null 2>&1; docker network create fnr1-net >/dev/null 2>&1")
    seeds = ",".join(NAMES)
    for i, n in enumerate(NAMES):
        port = f"-p 127.0.0.1:19200:9200" if i == 0 else ""
        r = sh(f"docker run -d --name {n} --network fnr1-net {port} --cpus 8 --ulimit nofile=65536:65536 "
               f"-e node.name={n} -e cluster.name=fnr1 -e discovery.seed_hosts={seeds} "
               f"-e cluster.initial_master_nodes={seeds} -e xpack.security.enabled=false "
               f"-e ES_JAVA_OPTS='-Xms2g -Xmx2g' {IMG}")
        if r.returncode: sys.exit(r.stderr)
    es = Elasticsearch("http://127.0.0.1:19200", request_timeout=60)
    for _ in range(90):
        try:
            if es.cluster.health()["number_of_nodes"] == 3: return es
        except Exception: pass
        time.sleep(3)
    sys.exit("cluster did not form")

def main():
    with h5py.File("/tmp/annb/glove-100-angular.hdf5") as f:
        X = unit(np.asarray(f["train"][:N], dtype=np.float32)); Q = unit(np.asarray(f["test"][:NQ], dtype=np.float32))
    truth = [set(np.argsort(-(X @ q))[:K].tolist()) for q in Q]
    es = up()
    es.indices.create(index="g", settings={"number_of_shards": SHARDS, "number_of_replicas": REPL},
                      mappings={"properties": {"v": {"type": "dense_vector", "dims": 100, "index": False}}})
    helpers.bulk(es, ({"_index": "g", "_id": i, "v": X[i].tolist()} for i in range(N)), chunk_size=2000, request_timeout=120)
    es.indices.refresh(index="g")
    es.cluster.health(index="g", wait_for_status="green", timeout="120s")
    out = {"system": "elasticsearch 8.15.1", "nodes": 3, "shards": SHARDS, "replicas": REPL, "n": N, "k": K,
           "count": es.count(index="g")["count"], "allow_partial_default": "true"}
    def phase(name):
        rec, err, part, hidden, errs = [], 0, 0, 0, {}
        for q, t in zip(Q, truth):
            try:
                r = es.search(index="g", size=K, query={"script_score": {"query": {"match_all": {}},
                      "script": {"source": "cosineSimilarity(params.q,'v')+1.0", "params": {"q": q.tolist()}}}})
                got = {int(h["_id"]) for h in r["hits"]["hits"]}; rc = len(got & t) / K; rec.append(rc)
                failed = r["_shards"]["failed"]
                part += failed > 0
                hidden += (rc < 1 and failed == 0)
            except Exception as e:
                err += 1; m = type(e).__name__ + ": " + str(e)[:80]; errs[m] = errs.get(m, 0) + 1
        ok = np.array(rec) if rec else np.array([1.0])
        res = {"answered_http_200": len(rec), "errored": err, "recall_mean": round(float(ok.mean()), 4),
               "answered_with_recall_below_1": int((ok < 1).sum()),
               "flagged_by__shards.failed": part, "recall_loss_with_no_flag": hidden, "error_kinds": errs}
        out[name] = res; print(name, json.dumps(res), flush=True)
    phase("healthy")
    sh(f"docker kill {NAMES[2]}"); time.sleep(5)
    phase("node_killed")
    sh(f"docker start {NAMES[2]}")
    try: es.cluster.health(index="g", wait_for_status="green", timeout="180s")
    except Exception as e: out["recovery_note"] = str(e)[:120]
    phase("node_restarted")
    json.dump(out, open(f"/tmp/r1_es_r{REPL}.json", "w"), indent=1)
    sh("docker rm -f " + " ".join(NAMES) + " >/dev/null 2>&1")

if __name__ == "__main__":
    main()
