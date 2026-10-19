#!/usr/bin/env python3
"""Sweep the search threshold for a network's embedding model.

A network bundle fixes the default similarity threshold that searches use
when they set none (``filenest network create --default-threshold``). The
right value depends on the model, so this script measures it on labelled
20 Newsgroups posts: it embeds every post on the document side, one per
request as the node does when it indexes a file, embeds per-topic queries
of three styles (short keywords, descriptive sentences, questions), the
harness's topical queries (``harness/queries/topics.tsv``) and off-topic
queries that no post answers on the query side, and reports for each
threshold what a search returns: recall and precision against the topic
labels, the relevant results on the first page, and the hits of the
off-topic queries. Search is exact (every match with ``sim >= threshold``,
as brute force), so the answers are computed here without a network.

The output is Markdown on standard output; progress goes to standard error.
Results and the recommendation: docs/EXPERIMENTS.md, "Default search
threshold".

Usage (from the repository root, with the venv that has the filenest package
and the corpus in data/, which is not in git):
    .venv/Scripts/python scripts/threshold_sweep.py \\
        [--docs data/docs --labels data/docs.csv] [--embedder HOST:PORT]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from filenest.cli import DEFAULT_EMBEDDER
from filenest.extract import default_registry
from filenest.sdk import Float32Array
from filenest.sdk.embedder import EmbedderClient

REPO = Path(__file__).resolve().parents[1]
STYLES = ("keywords", "description", "question")
THRESHOLDS = (0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.45, 0.5)
# Fine grid for the threshold that maximises F1.
GRID = tuple(round(0.15 + 0.005 * i, 3) for i in range(91))

FloatMatrix = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

# Two queries per style for every topic of 20 Newsgroups, written from the
# topic names, not from the posts.
QUERIES: dict[str, dict[str, tuple[str, str]]] = {
    "alt.atheism": {
        "keywords": ("atheism arguments", "existence of god debate"),
        "description": (
            "Discussions between atheists and believers about whether God exists "
            "and the basis of morality without religion.",
            "Atheist critiques of religious belief, faith and the evidence for God.",
        ),
        "question": (
            "Is there any evidence that God exists?",
            "Can people be moral without believing in God?",
        ),
    },
    "comp.graphics": {
        "keywords": ("3D rendering software", "image file formats"),
        "description": (
            "Computer graphics programming: rendering 3D scenes, ray tracing and "
            "image processing algorithms.",
            "Converting between image file formats such as GIF, JPEG and TIFF and "
            "the tools for viewing them.",
        ),
        "question": (
            "What is a good algorithm for drawing 3D polygons on screen?",
            "Which program can convert TIFF images to GIF?",
        ),
    },
    "comp.os.ms-windows.misc": {
        "keywords": ("Windows 3.1 problems", "Windows drivers and configuration"),
        "description": (
            "Troubleshooting Microsoft Windows 3.1: crashes, memory settings, "
            "SYSTEM.INI and device drivers.",
            "Running and configuring applications under Microsoft Windows on a PC.",
        ),
        "question": (
            "Why does Windows keep crashing with a general protection fault?",
            "How do I install a new video driver in Windows 3.1?",
        ),
    },
    "comp.sys.ibm.pc.hardware": {
        "keywords": ("IDE SCSI hard drive", "PC motherboard upgrade"),
        "description": (
            "IBM PC compatible hardware: hard disks, IDE and SCSI controllers, "
            "motherboards and memory.",
            "Upgrading a 386 or 486 PC with a new motherboard, BIOS or disk controller.",
        ),
        "question": (
            "Should I buy an IDE or a SCSI hard drive for my PC?",
            "Why does my PC not recognize the second hard disk?",
        ),
    },
    "comp.sys.mac.hardware": {
        "keywords": ("Macintosh hardware", "Mac monitor and RAM upgrade"),
        "description": (
            "Apple Macintosh hardware: models like the Quadra and PowerBook, memory "
            "upgrades and monitors.",
            "Problems and upgrades for Apple Mac computers, their SIMMs, video cards and drives.",
        ),
        "question": (
            "How much RAM can I put in a Mac IIsi?",
            "Is the PowerBook worth buying over a Quadra?",
        ),
    },
    "comp.windows.x": {
        "keywords": ("X Window System", "X11 Motif programming"),
        "description": (
            "Programming and configuring the X Window System: X11 servers, Xlib, "
            "Motif widgets and window managers.",
            "Setting up X terminals and X server display problems on Unix workstations.",
        ),
        "question": (
            "How do I set the DISPLAY variable to run an X client remotely?",
            "Which widget set should I use for an X11 application?",
        ),
    },
    "misc.forsale": {
        "keywords": ("items for sale", "used equipment for sale cheap"),
        "description": (
            "Classified ads offering used items for sale with prices and shipping: "
            "electronics, books, computers.",
            "People selling or looking to buy second-hand goods and asking for best offers.",
        ),
        "question": (
            "Is anyone selling a used stereo or camera?",
            "How much do you want for it, including shipping?",
        ),
    },
    "rec.autos": {
        "keywords": ("car engine maintenance", "buying a new car"),
        "description": (
            "Cars and driving: engines, transmissions, car models, dealers and repairs.",
            "Advice on buying a used car, comparing sedans and sports cars from Ford, "
            "Toyota and others.",
        ),
        "question": (
            "Which car has the best fuel economy?",
            "How often should I change the oil in my car?",
        ),
    },
    "rec.motorcycles": {
        "keywords": ("motorcycle riding", "motorbike helmet"),
        "description": (
            "Riding motorcycles: bikes, helmets, safety gear and stories from the road.",
            "Motorcycle maintenance and choosing a bike such as a Harley, BMW or Honda.",
        ),
        "question": (
            "What is the best first motorcycle for a new rider?",
            "How do I countersteer a motorbike in a turn?",
        ),
    },
    "rec.sport.baseball": {
        "keywords": ("baseball season", "pitching and batting statistics"),
        "description": (
            "Major league baseball: teams, pitchers, hitters, trades and game results.",
            "Baseball statistics and debates about players' batting averages and the Hall of Fame.",
        ),
        "question": (
            "Who will win the pennant this year?",
            "Which pitcher has the lowest ERA in the league?",
        ),
    },
    "rec.sport.hockey": {
        "keywords": ("NHL playoffs", "ice hockey teams"),
        "description": (
            "Ice hockey in the NHL: teams, goalies, playoff series and trades.",
            "Hockey game results, players' scoring and the Stanley Cup.",
        ),
        "question": (
            "Who will win the Stanley Cup?",
            "Which goalie had the best save percentage this season?",
        ),
    },
    "sci.crypt": {
        "keywords": ("encryption key escrow", "public key cryptography"),
        "description": (
            "Cryptography and privacy: encryption algorithms, the Clipper chip, key "
            "escrow and government wiretapping.",
            "Public key encryption with RSA and PGP and the security of ciphers.",
        ),
        "question": (
            "Can the government decrypt messages encrypted with the Clipper chip?",
            "How secure is DES encryption against brute force?",
        ),
    },
    "sci.electronics": {
        "keywords": ("electronic circuits", "power supply design"),
        "description": (
            "Electronics: designing circuits, amplifiers, power supplies and choosing components.",
            "Hobbyist electronics questions about resistors, capacitors, op-amps and soldering.",
        ),
        "question": (
            "How do I build a simple voltage regulator circuit?",
            "What kind of capacitor should I use in this amplifier?",
        ),
    },
    "sci.med": {
        "keywords": ("medical symptoms treatment", "doctor diagnosis"),
        "description": (
            "Medicine and health: diseases, symptoms, treatments, drugs and doctors' advice.",
            "Discussions of medical conditions such as migraines, allergies and "
            "infections and their treatment.",
        ),
        "question": (
            "What are the side effects of this medication?",
            "Should I see a doctor about chronic headaches?",
        ),
    },
    "sci.space": {
        "keywords": ("space shuttle launch", "NASA missions"),
        "description": (
            "Space exploration: NASA, the space shuttle, satellites, rockets and planetary probes.",
            "The space station, orbital mechanics and the cost of launching payloads into orbit.",
        ),
        "question": (
            "When is the next space shuttle launch?",
            "How much would a manned mission to Mars cost?",
        ),
    },
    "soc.religion.christian": {
        "keywords": ("Christian faith", "Bible interpretation"),
        "description": (
            "Christianity: interpreting the Bible, Christian doctrine, churches and prayer.",
            "Discussions among Christians about salvation, sin, Jesus and the teachings "
            "of different denominations.",
        ),
        "question": (
            "What does the Bible say about salvation?",
            "Do Catholics and Protestants disagree about baptism?",
        ),
    },
    "talk.politics.guns": {
        "keywords": ("gun control", "second amendment firearms"),
        "description": (
            "Gun control politics: the right to bear arms, firearm laws, the NRA and gun violence.",
            "Debate on banning assault weapons and handgun ownership in the United States.",
        ),
        "question": (
            "Does gun control reduce crime?",
            "Should citizens be allowed to carry concealed handguns?",
        ),
    },
    "talk.politics.mideast": {
        "keywords": ("Israel Palestine conflict", "Middle East politics"),
        "description": (
            "Middle East politics: Israel, the Palestinians, Arab states, Turkey and Armenia.",
            "Arguments about the occupied territories, human rights and wars in the Middle East.",
        ),
        "question": (
            "What caused the conflict between Israel and the Arab states?",
            "What happened to the Armenians in Turkey?",
        ),
    },
    "talk.politics.misc": {
        "keywords": ("government policy debate", "taxes and the Clinton administration"),
        "description": (
            "American politics: the government, taxes, the Clinton administration, laws "
            "and civil liberties.",
            "Political debate about government spending, welfare and the role of the state.",
        ),
        "question": (
            "Will the president raise taxes?",
            "Should the government spend less on welfare?",
        ),
    },
    "talk.religion.misc": {
        "keywords": ("religion debate", "cults and religious groups"),
        "description": (
            "General religious discussion: cults, the Koresh siege in Waco, morality and belief.",
            "Debates about religions, their scriptures and claims, across faiths.",
        ),
        "question": (
            "Was David Koresh a religious cult leader?",
            "Are all religions based on the same moral ideas?",
        ),
    },
}

# Queries about subjects no post is about: every hit is a false positive.
OFF_TOPIC: dict[str, tuple[str, ...]] = {
    "keywords": (
        "chocolate cake recipe",
        "knitting patterns",
        "wedding dress shopping",
        "houseplant watering",
    ),
    "description": (
        "Recipes for baking bread and desserts at home with step-by-step instructions.",
        "Tips for growing tomatoes and vegetables in a backyard garden.",
        "Fashion trends, makeup tutorials and choosing clothes for the season.",
        "Training a puppy and caring for pet cats and dogs.",
    ),
    "question": (
        "How long should I bake a chocolate cake?",
        "What is the best fertilizer for roses?",
        "How do I teach my dog to sit?",
        "Which yoga poses are good for beginners?",
    ),
}


def family(topic: str) -> str:
    """Group of closely related newsgroups: a hit in the query's family is
    on a neighbouring subject (Mac vs PC hardware, atheism vs religion)."""
    if topic in ("alt.atheism", "soc.religion.christian", "talk.religion.misc"):
        return "religion"
    for prefix in ("comp.", "rec.sport.", "talk.politics."):
        if topic.startswith(prefix):
            return prefix
    if topic in ("rec.autos", "rec.motorcycles"):
        return "vehicles"
    return topic


@dataclass(frozen=True, slots=True)
class Query:
    text: str
    style: str
    topic: str | None
    """Topic whose posts are relevant; None for an off-topic query."""


@dataclass(frozen=True, slots=True)
class Corpus:
    texts: list[str]
    topics: npt.NDArray[np.str_]


@dataclass(frozen=True, slots=True)
class Row:
    """What searches with one threshold return, averaged over queries."""

    recall: float
    precision: float
    """Over the topical queries with at least one hit."""
    family_precision: float
    """Precision counting hits in the query topic's family as relevant."""
    f1: float
    """Per-query F1 (0 without hits), averaged."""
    no_hit: float
    """Fraction of topical queries without any hit."""
    page_relevant: float
    """Relevant results among the first ``limit`` shown."""
    page_shown: float
    """Results shown on the first page (at most ``limit``)."""
    off_any: float
    """Fraction of off-topic queries with at least one hit."""
    off_hits: float
    """Hits per off-topic query."""


def all_queries(harness: Path) -> list[Query]:
    """The queries of this script, then those of ``harness`` (TSV
    ``topic<TAB>query``, style "harness"), then the off-topic ones."""
    queries = [
        Query(text, style, topic)
        for topic, styles in QUERIES.items()
        for style in STYLES
        for text in styles[style]
    ]
    with harness.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                topic, text = line.rstrip("\n").split("\t")
                queries.append(Query(text, "harness", topic))
    queries += [Query(text, style, None) for style in STYLES for text in OFF_TOPIC[style]]
    return queries


def load_corpus(docs: Path, labels: Path, queries: Sequence[Query]) -> Corpus:
    """Read the posts listed in ``labels`` (CSV ``file,topic``) from ``docs``
    and extract their text as ``filenest add`` does. Every topic must have
    queries and every query topic posts, or recall would be undefined."""
    registry = default_registry()
    texts, topics = [], []
    with labels.open(newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            path = docs / record["file"]
            texts.append(registry.extract(path, path.read_bytes()))
            topics.append(record["topic"])
    asked = {q.topic for q in queries if q.topic is not None}
    if set(topics) != asked:
        raise SystemExit(
            f"{labels}: topics without queries: {sorted(set(topics) - asked)}; "
            f"queries about topics without posts: {sorted(asked - set(topics))}"
        )
    return Corpus(texts, np.asarray(topics))


def evaluate(
    sims: FloatMatrix,
    queries: Sequence[Query],
    topics: npt.NDArray[np.str_],
    threshold: float,
    limit: int,
) -> Row:
    """Score the answers of ``queries`` (rows of ``sims``) at ``threshold``."""
    families = np.asarray([family(str(t)) for t in topics])
    recall, precision, family_precision, f1 = [], [], [], []
    no_hit, page_relevant, page_shown, off_hits = [], [], [], []
    for row, query in zip(sims, queries, strict=True):
        hits: BoolArray = row >= threshold
        count = int(hits.sum())
        if query.topic is None:
            off_hits.append(count)
            continue
        relevant: BoolArray = topics == query.topic
        found = int((hits & relevant).sum())
        r = found / int(relevant.sum())
        recall.append(r)
        no_hit.append(count == 0)
        if count:
            p = found / count
            precision.append(p)
            family_precision.append(int((hits & (families == family(query.topic))).sum()) / count)
            f1.append(2 * p * r / (p + r) if found else 0.0)
        else:
            f1.append(0.0)
        first = np.argsort(-row, kind="stable")[:limit]
        shown = first[row[first] >= threshold]
        page_relevant.append(int(relevant[shown].sum()))
        page_shown.append(len(shown))
    return Row(
        recall=_mean(recall),
        precision=_mean(precision),
        family_precision=_mean(family_precision),
        f1=_mean(f1),
        no_hit=_mean(no_hit),
        page_relevant=_mean(page_relevant),
        page_shown=_mean(page_shown),
        off_any=_mean([n > 0 for n in off_hits]),
        off_hits=_mean(off_hits),
    )


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def embed(client: EmbedderClient, texts: Sequence[str], *, query: bool) -> Float32Array:
    """Embed ``texts``, reporting progress on standard error."""
    kind = "queries" if query else "documents"
    print(f"embedding {len(texts)} {kind} ...", file=sys.stderr, flush=True)
    start = time.monotonic()
    out = client.embed_queries(texts) if query else client.embed_documents(texts)
    print(f"  {time.monotonic() - start:.1f} s", file=sys.stderr, flush=True)
    return out


def cosine(a: Float32Array, b: Float32Array) -> FloatMatrix:
    """sim(a_i, b_j) in float64, as the node computes it."""
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    a64 /= np.linalg.norm(a64, axis=1, keepdims=True)
    b64 /= np.linalg.norm(b64, axis=1, keepdims=True)
    result: FloatMatrix = a64 @ b64.T
    return result


def report(
    sims: FloatMatrix,
    queries: Sequence[Query],
    corpus: Corpus,
    *,
    thresholds: Sequence[float],
    limit: int,
    detail: float,
) -> None:
    """Print the Markdown report."""
    topics = corpus.topics
    names = list(dict.fromkeys(q.style for q in queries))
    styles = [[i for i, q in enumerate(queries) if q.style == s] for s in names]

    print("### Similarity of query and post\n")
    print("Percentiles of sim(query, post) by query style. *Relevant*: posts of the")
    print("query's topic; *other*: posts of every other topic; *off-topic best*: the")
    print("best match of each off-topic query.\n")
    print(
        "| style | relevant p10 | p25 | p50 | p75 | p90 | other p50 | other p99 | other p99.9 "
        "| off-topic best: median | max |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for style, rows in zip(names, styles, strict=True):
        relevant, other, best = [], [], []
        for i in rows:
            topic = queries[i].topic
            if topic is None:
                best.append(float(sims[i].max()))
            else:
                relevant.append(sims[i][topics == topic])
                other.append(sims[i][topics != topic])
        rel = np.percentile(np.concatenate(relevant), [10, 25, 50, 75, 90])
        oth = np.percentile(np.concatenate(other), [50, 99, 99.9])
        cells = [f"{c:.3f}" for c in [*rel, *oth]]
        cells += [f"{np.median(best):.3f}", f"{max(best):.3f}"] if best else ["n/a", "n/a"]
        print(f"| {style} | " + " | ".join(cells) + " |")

    print(f"\n### Answers by threshold, all {len(queries)} queries\n")
    print(f"*Page*: the first {limit} results, what a search with limit {limit} shows")
    print("(`filenest search` shows 10, the web UI 20); *no-threshold* is the ranking")
    print("alone (every post matches).\n")
    print(
        "| threshold | recall | precision | family precision | F1 | topical queries "
        f"without hits | relevant on page (of {limit}) | shown on page | off-topic queries "
        "with hits | hits per off-topic query |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t in [-1.0, *thresholds]:
        r = evaluate(sims, queries, topics, t, limit)
        name = "no-threshold" if t == -1 else f"{t:.3f}"
        print(
            f"| {name} | {r.recall:.2f} | {r.precision:.2f} | {r.family_precision:.2f} "
            f"| {r.f1:.2f} | {r.no_hit:.0%} | {r.page_relevant:.1f} | {r.page_shown:.1f} "
            f"| {r.off_any:.0%} | {r.off_hits:.1f} |"
        )

    print("\n### Recall / precision by query style\n")
    print("| threshold | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for t in thresholds:
        cells = []
        for rows in styles:
            r = evaluate(sims[rows], [queries[i] for i in rows], topics, t, limit)
            cells.append(f"{r.recall:.2f} / {r.precision:.2f}")
        print(f"| {t:.3f} | " + " | ".join(cells) + " |")

    print("\nThreshold with the highest F1 (grid step 0.005):\n")
    for style, rows in [("all", list(range(len(queries)))), *zip(names, styles, strict=True)]:
        sub, qs = sims[rows], [queries[i] for i in rows]
        scored = [(evaluate(sub, qs, topics, t, limit), t) for t in GRID]
        best_row, best_t = max(scored, key=lambda s: s[0].f1)
        print(
            f"* {style}: {best_t:.3f} (F1 {best_row.f1:.2f}, recall {best_row.recall:.2f}, "
            f"precision {best_row.precision:.2f})"
        )

    print(f"\n### By topic at threshold {detail:.3f}\n")
    print("| topic | posts | recall | precision | family precision |")
    print("|---|---|---|---|---|")
    for topic in QUERIES:
        rows = [i for i, q in enumerate(queries) if q.topic == topic]
        r = evaluate(sims[rows], [queries[i] for i in rows], topics, detail, limit)
        print(
            f"| {topic} | {int((topics == topic).sum())} | {r.recall:.2f} | "
            f"{r.precision:.2f} | {r.family_precision:.2f} |"
        )


def parse_thresholds(value: str) -> tuple[float, ...]:
    try:
        thresholds = tuple(sorted(float(v) for v in value.split(",")))
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of numbers: {value}") from err
    if not all(-1 <= t <= 1 for t in thresholds):
        raise argparse.ArgumentTypeError(f"thresholds outside [-1, 1]: {value}")
    return thresholds


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--docs",
        type=Path,
        default=REPO / "data" / "docs",
        help="directory of the posts (default %(default)s)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO / "data" / "docs.csv",
        help="CSV file,topic naming the posts (default %(default)s)",
    )
    parser.add_argument(
        "--harness-queries",
        type=Path,
        default=REPO / "harness" / "queries" / "topics.tsv",
        help="TSV topic<TAB>query of further topical queries (default %(default)s)",
    )
    parser.add_argument(
        "--embedder",
        default=os.environ.get("FILENEST_EMBEDDER", DEFAULT_EMBEDDER),
        help="embedding service (env FILENEST_EMBEDDER; default %(default)s)",
    )
    parser.add_argument(
        "--thresholds",
        type=parse_thresholds,
        default=THRESHOLDS,
        help="comma-separated thresholds to report (default %(default)s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="results on a page, as `filenest search --limit` (default %(default)s)",
    )
    parser.add_argument(
        "--detail",
        type=float,
        default=0.3,
        help="threshold of the per-topic table (default %(default)s)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="inputs per embedding request; 1, as the node sends, avoids the "
        "padding effects of batches (default %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error(f"--limit {args.limit}, want >= 1")

    queries = all_queries(args.harness_queries)
    corpus = load_corpus(args.docs, args.labels, queries)
    with EmbedderClient(args.embedder, batch_size=args.batch_size) as client:
        model = client.model_info()
        documents = embed(client, corpus.texts, query=False)
        query_embeddings = embed(client, [q.text for q in queries], query=True)
    sims = cosine(query_embeddings, documents)

    harness = sum(q.style == "harness" for q in queries)
    off_topic = sum(q.topic is None for q in queries)
    print(f"## Threshold sweep: {model.model}\n")
    print(
        f"{len(corpus.texts)} posts in {len(set(corpus.topics.tolist()))} topics from "
        f"`{args.labels.name}`; {len(queries) - harness - off_topic} topical queries "
        f"(2 per style and topic), {harness} from `{args.harness_queries.name}` and "
        f"{off_topic} off-topic queries; documents and queries embedded "
        f"{args.batch_size} per request.\n"
    )
    report(sims, queries, corpus, thresholds=args.thresholds, limit=args.limit, detail=args.detail)


if __name__ == "__main__":
    main()
