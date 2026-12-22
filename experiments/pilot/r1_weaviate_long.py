"""R1, Weaviate 1.27.3, 3 nodes, flat (brute-force) index, 6 shards.
mode=kill  : RF=1, kill a node, search.  mode=stale: RF=2, kill node, write half, restart, search at ONE."""
import json, subprocess, sys, time
import numpy as np, h5py, requests

N, NQ, K, SHARDS = 100_000, 200, 10, 6
MODE = sys.argv[1]
NAMES = ["fnr1-w0", "fnr1-w1", "fnr1-w2"]; IMG = "semitechnologies/weaviate:1.27.3"
URL = "http://127.0.0.1:18080"
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
def unit(x): return x / np.linalg.norm(x, axis=1, keepdims=True)

def up():
    sh("docker rm -f " + " ".join(NAMES) + " >/dev/null 2>&1; docker network create fnr1-net >/dev/null 2>&1")
    for i, n in enumerate(NAMES):
        port = "-p 127.0.0.1:18080:8080" if i == 0 else ""
        join = "" if i == 0 else "-e CLUSTER_JOIN=fnr1-w0:7100"
        r = sh(f"docker run -d --name {n} --hostname {n} --network fnr1-net {port} --cpus 8 "
               f"-e CLUSTER_HOSTNAME={n} -e CLUSTER_GOSSIP_BIND_PORT=7100 -e CLUSTER_DATA_BIND_PORT=7101 {join} "
               f"-e RAFT_JOIN=fnr1-w0,fnr1-w1,fnr1-w2 -e RAFT_BOOTSTRAP_EXPECT=3 "
               f"-e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e PERSISTENCE_DATA_PATH=/var/lib/weaviate "
               f"-e DEFAULT_VECTORIZER_MODULE=none -e GOMAXPROCS=8 {IMG}")
        if r.returncode: sys.exit(r.stderr)
    for _ in range(90):
        try:
            if len(requests.get(URL + "/v1/nodes", timeout=3).json().get("nodes", [])) == 3: return
        except Exception: pass
        time.sleep(3)
    sys.exit("cluster did not form")

def search(q, level):
    cl = "" if level == "-" else ", consistencyLevel:%s" % level
    g = ('{Get{G(nearVector:{vector:%s}, limit:%d%s){i _additional{id}}}}'
         % (json.dumps([round(float(x), 6) for x in q]), K, cl))
    r = requests.post(URL + "/v1/graphql", json={"query": g}, timeout=30)
    j = r.json()
    if r.status_code != 200 or j.get("errors"): raise RuntimeError(str(j.get("errors"))[:120])
    return {h["i"] for h in j["data"]["Get"]["G"]}

def ingest(X, a, b, level):
    fails = 0
    for s in range(a, b, 1000):
        objs = [{"class": "G", "properties": {"i": i}, "vector": X[i].tolist()} for i in range(s, min(s+1000, b))]
        try:
            r = requests.post(URL + f"/v1/batch/objects?consistency_level={level}", json={"objects": objs}, timeout=120)
            if r.status_code != 200 or any(o.get("result", {}).get("errors") for o in r.json()): fails += 1
        except Exception: fails += 1
    return fails

def main():
    with h5py.File("/tmp/annb/glove-100-angular.hdf5") as f:
        X = unit(np.asarray(f["train"][:N], dtype=np.float32)); Q = unit(np.asarray(f["test"][:NQ], dtype=np.float32))
    truth = [set(np.argsort(-(X @ q))[:K].tolist()) for q in Q]
    up()
    rf = 1 if MODE == "kill" else 2
    r = requests.post(URL + "/v1/schema", json={"class": "G", "vectorizer": "none", "vectorIndexType": "flat",
        "replicationConfig": {"factor": rf}, "shardingConfig": {"desiredCount": SHARDS},
        "properties": [{"name": "i", "dataType": ["int"]}]}, timeout=60)
    if r.status_code != 200: sys.exit("schema: " + r.text[:200])
    out = {"system": "weaviate 1.27.3", "mode": MODE, "rf": rf, "index": "flat"}
    def phase(name, level, secs=0):
        t0 = time.time(); rec, err, errs = [], 0, {}
        while True:
            for q, t in zip(Q, truth):
                try: rec.append(len(search(q, level) & t) / K)
                except Exception as e:
                    err += 1; m = str(e)[:80]; errs[m] = errs.get(m, 0) + 1
            if time.time() - t0 >= secs: break
        a = np.array(rec) if rec else np.array([1.0])
        res = {"consistency": level, "answered": len(rec), "errored": err, "recall_mean": round(float(a.mean()), 4),
               "answered_below_1": int((a < 1).sum()), "error_kinds": dict(list(errs.items())[:3])}
        out[name] = res; print(name, json.dumps(res), flush=True)
    if MODE == "kill":
        out["ingest_failed_batches"] = ingest(X, 0, N, "ONE")
        phase("healthy", "-")
        sh(f"docker kill {NAMES[2]}"); time.sleep(5)
        phase("node_killed", "-")
    else:
        out["ingest_first_half_failed"] = ingest(X, 0, N//2, "ONE")
        sh(f"docker kill {NAMES[2]}"); time.sleep(5)
        out["ingest_second_half_node_down_failed"] = ingest(X, N//2, N, "ONE")
        sh(f"docker start {NAMES[2]}"); time.sleep(2)
        for w in range(10):                       # 10 windows of 60 s: does staleness clear?
            phase(f"ONE_window_{w}", "ONE", secs=60)
    json.dump(out, open(f"/tmp/r1_weaviate_{MODE}{'_long' if MODE=='stale' else ''}.json", "w"), indent=1)
    sh("docker rm -f " + " ".join(NAMES) + " >/dev/null 2>&1")
main()
