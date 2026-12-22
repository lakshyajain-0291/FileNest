# SYNC-loss stress test (v0.2.1)

`TestLostSyncIsNotSilent` (`node/internal/overlay/syncloss_test.go`): 12 peers in
the in-process network, replication 3, 300 items, 30% of SYNC messages dropped,
then 192 searches checked against brute force. A search is *silent* if it misses
a match yet reports itself complete.

Run on a 256-core server, 100 test processes in parallel, each built with `-race`
(`run.sh <binary> 100 <runs-per-process> <outdir>`).

| Build | Runs | Runs with a silent miss | Silent misses |
|---|---|---|---|
| before the fix (`node/` identical to `preprint-v1`, commit a1f4ebc) | 1,000 | 94 | 257 of 192,000 searches |
| v0.2.1, SYNC deltas resent until acknowledged (PR #88) | 1,000 | 0 | 0 of 192,000 searches |

`records.tgz` holds the per-process logs (`out-base`, `out-base2`: 500 runs each
of the earlier build; `out-final`: 1,000 runs of v0.2.1) and the summaries that
`run.sh` printed. In the earlier build's logs the test is named `TestDiagSyncLoss`:
the same test with extra logging of where each missed match was held.
