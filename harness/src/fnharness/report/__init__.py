"""The experiment report: run directories in, one self-contained HTML page out.

``fnreport RUN_DIR [RUN_DIR ...] --out PATH`` reads only what a run wrote
(``fnharness.records``), so it can run on any machine after the fact.

Modules, in data-flow order:
    logs      -- slog text lines of filenestd stdout, split into incarnations
    traces    -- protocol trace records (docs/TRACING.md) on the orchestrator's clock
    analysis  -- operations, faults and status samples: summaries and time series
    flows     -- trace-derived message flows: fan-out trees, insertion paths, matrices
    findings  -- plain-language statements computed from the above
    dataset   -- one run directory -> the JSON the page embeds
    page      -- the HTML page (static tables in Python, charts in assets/report.js)
    build     -- the command line
"""
