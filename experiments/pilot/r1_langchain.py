"""R1 end-to-end: LangChain ElasticsearchStore (exact script-score strategy) on a 3-node, 0-replica
cluster. Kill a node. Does the RAG-facing API raise, warn, or return fewer correct docs as success?"""
import json, subprocess, sys, time, warnings, logging
import numpy as np, h5py
sys.path.insert(0, "~/fn-r1")
import r1_es as base                      # reuse cluster bring-up
from langchain_core.embeddings import Embeddings
from langchain_elasticsearch import ElasticsearchStore, DenseVectorScriptScoreStrategy

N, NQ, K = 100_000, 200, 10
class Fixed(Embeddings):
    cur = None   # the test sets the query vector here; text is ignored
    def embed_documents(self, t): raise RuntimeError("unused")
    def embed_query(self, t): return Fixed.cur

def main():
    with h5py.File("/tmp/annb/glove-100-angular.hdf5") as f:
        X = base.unit(np.asarray(f["train"][:N], dtype=np.float32)); Q = base.unit(np.asarray(f["test"][:NQ], dtype=np.float32))
    truth = [set(np.argsort(-(X @ q))[:K].tolist()) for q in Q]
    es = base.up()
    store = ElasticsearchStore(index_name="lc", embedding=Fixed(), es_url="http://127.0.0.1:19200",
                               strategy=DenseVectorScriptScoreStrategy(), num_dimensions=100,
                               custom_index_settings={"number_of_shards": 6, "number_of_replicas": 0})
    for s in range(0, N, 5000):
        store.add_embeddings([(str(i), X[i].tolist()) for i in range(s, min(s + 5000, N))],
                             metadatas=[{"i": i} for i in range(s, min(s + 5000, N))], refresh_indices=False)
    es.indices.refresh(index="lc")
    out = {"framework": "langchain-elasticsearch 1.0.0", "strategy": "DenseVectorScriptScoreStrategy (exact)"}
    def phase(name):
        rec, raised, warned = [], 0, 0
        logs = []
        h = logging.Handler(); h.emit = lambda r: logs.append(r.levelno)
        logging.getLogger().addHandler(h); logging.getLogger().setLevel(logging.WARNING)
        for q, t in zip(Q, truth):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    Fixed.cur = q.tolist(); docs = store.similarity_search("q", k=K)
                    rec.append(len({d.metadata["i"] for d in docs} & t) / K)
                except Exception as e:
                    raised += 1
                    if raised == 1: print("FIRST-EXC", type(e).__name__, str(e)[:300], flush=True)
                warned += len(w)
        logging.getLogger().removeHandler(h)
        r = np.array(rec) if rec else np.array([1.0])
        res = {"returned_normally": len(rec), "raised": raised, "python_warnings": warned,
               "log_records_warning_or_above": sum(1 for l in logs if l >= logging.WARNING),
               "recall_mean": round(float(r.mean()), 4), "returned_with_recall_below_1": int((r < 1).sum())}
        out[name] = res; print(name, json.dumps(res), flush=True)
    phase("healthy")
    base.sh(f"docker kill {base.NAMES[2]}"); time.sleep(5)
    phase("node_killed")
    json.dump(out, open("/tmp/r1_langchain.json", "w"), indent=1)
    base.sh("docker rm -f " + " ".join(base.NAMES) + " >/dev/null 2>&1")

main()
