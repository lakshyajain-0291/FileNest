"""Experiment harness for FileNest.

Runs many independent filenestd peers across machines, drives workloads
through the filenest SDK, injects crash faults from outside the processes,
and records what happened for the report. It never changes FileNest itself.

Contract modules (shared by every part of the harness):
    topology  -- machines and peers of an experiment (TOML)
    cluster   -- the Cluster interface: start, crash, restart, collect
    records   -- the run directory format the report reads
"""
