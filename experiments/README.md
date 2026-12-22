# Experiments behind the preprint

Scripts and records for the numbers in *FileNest: Rethinking Index Placement
for Fault-Tolerant Decentralized Semantic Search*. The system code and the
fault-injection harness (`harness/`) live in the rest of this repository. The
crash and message-loss campaigns used the tag `preprint-v1`; the SYNC-loss
stress test compares that code with v0.2.1, which resends SYNC deltas.

| Folder | What | Paper |
|---|---|---|
| `runs/genesis.json` | The deployed hierarchy (genesis) used by every FileNest campaign | Appendix C |
| `runs/v5/` | Single-host campaign v5 (45 peers on one machine): harness configs, campaign script, per-scenario logs, and per-run `run.json` / `faults.jsonl` / `phases.jsonl` | Section 6, Appendix E |
| `runs/v5-loss/` | Message-loss runs, old vs. fixed build, seeds 3 to 5 (`runs-loss-old/`, `runs-loss-fixed/`), and the script that counts silent misses | Section 6 (message loss) |
| `simulation/` | In-process simulations: pruning cost against a full scan (`e7_recount.py`, `e8_crossdata.py`), the exactness check (`e0_verify.py`), their results (`*.json`) and the Figure 7 plot (`plot_cost.py`) | Section 6, Figure 7 |
| `syncloss-stress/` | SYNC-loss stress test, 1,000 runs before and after the SYNC-retry fix of v0.2.1 | Section 6 (message loss) |
| `pilot/` | Fault pilots on Elasticsearch 8.15.1, Qdrant 1.12.6, Weaviate 1.27.3 and LangChain: clients and results | Table 1, Section 6 |

Provenance labels follow the paper: `runs/` are measured on real libp2p peers,
`simulation/` is in-process, and `pilot/` runs the other systems in local
containers. The scripts are research code: they read embeddings and datasets
from local caches named at the top of each file (for example `/tmp/emb10k.npz`),
which are not included. Raw per-peer traces of the two-machine campaigns
(v1 to v4) are not included.
