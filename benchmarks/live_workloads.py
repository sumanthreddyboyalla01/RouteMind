"""Leakage-checked live evaluation workload generator for RouteMind Phase 4."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Optional

from backend.datasets.quality import normalize_prompt_text
from backend.datasets.schema import DatasetSample, load_dataset_samples
from backend.evaluation.dataset import BenchmarkItem


def build_live_eval_workload(
    n_queries: int = 36,
    seed: int = 7777,
    corpus_path: Path = Path("datasets/processed/corpus.jsonl"),
    dev_path: Path = Path("datasets/benchmarks/dev_v1.jsonl"),
    output_path: Optional[Path] = Path("datasets/benchmarks/live_eval_v4.jsonl"),
) -> tuple[list[BenchmarkItem], dict[str, Any]]:
    """Generate an independent Phase 4 live evaluation corpus disjoint from Phase 1-3 splits."""
    rng = random.Random(seed)

    # Collect existing normalized prompts for strict leakage rejection
    existing_keys: set[str] = set()
    if corpus_path.exists():
        for s in load_dataset_samples(corpus_path):
            existing_keys.add(normalize_prompt_text(s.prompt))
    if dev_path.exists():
        for line in dev_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing_keys.add(normalize_prompt_text(obj["prompt"]))

    items: list[BenchmarkItem] = []
    seen_new: set[str] = set()
    per_cat = max(1, n_queries // 6)

    def _add(item: BenchmarkItem) -> bool:
        key = normalize_prompt_text(item.prompt)
        if key in existing_keys or key in seen_new:
            return False
        seen_new.add(key)
        items.append(item)
        return True

    # 1. Arithmetic (fast verifiable computations)
    idx = 0
    while sum(1 for x in items if x.category == "arithmetic") < per_cat:
        idx += 1
        a = rng.randint(17, 93)
        b = rng.randint(11, 47)
        c = rng.randint(4, 25)
        ans = a * b + c
        prompt = f"Live Task #{idx}: Compute ({a} * {b}) + {c}. Respond with only the integer."
        _add(
            BenchmarkItem(
                id=f"live_arith_{idx:03d}",
                category="arithmetic",
                prompt=prompt,
                reference_answer=ans,
                evaluation_method="numeric",
                difficulty="medium" if a > 50 else "easy",
                max_tokens=48,
                dataset_version="live_eval_v4",
                verification_spec={"tolerance": 0.0, "_phase2_task_category": "arithmetic_reasoning"},
            )
        )

    # 2. Information extraction
    idx = 0
    vendors = ["AuroraCompute", "HeliosGrid", "VortexNet", "CobaltCore", "ZenithCloud", "StratosIO", "KinetixML", "PulseData"]
    while sum(1 for x in items if x.category == "information_extraction") < per_cat:
        idx += 1
        v = rng.choice(vendors)
        inv = f"INV-{rng.randint(2027, 2035)}-{rng.randint(1001, 9999)}"
        amt = f"${rng.randint(120, 990)}.00"
        prompt = (
            f"Billing notice from {v}: reference identifier {inv}, amount due {amt}, "
            f"status pending review. Reply ONLY with the exact reference identifier."
        )
        _add(
            BenchmarkItem(
                id=f"live_ext_{idx:03d}",
                category="information_extraction",
                prompt=prompt,
                reference_answer=inv,
                evaluation_method="normalized_exact_match",
                difficulty="easy",
                max_tokens=32,
                dataset_version="live_eval_v4",
                verification_spec={"_phase2_task_category": "information_extraction"},
            )
        )

    # 3. Text classification
    templates_cls = [
        ("Latency spiked to 9s after updating driver v4.12 and timeouts doubled.", "negative"),
        ("Throughput improved by 40% while peak memory stayed comfortably below 45%.", "positive"),
        ("Routine check completed with zero configuration changes on Monday.", "neutral"),
        ("Model unloaded cleanly and returned inaccurate garbage on trivial math.", "negative"),
        ("Warm reuse cut cold-load delay completely across all 50 consecutive queries.", "positive"),
        ("Server restarted at 03:00 UTC for scheduled OS kernel maintenance.", "neutral"),
        ("Repeated connection refused errors blocked local batch processing overnight.", "negative"),
        ("Streaming TTFT dropped under 180ms with clean exact-match outputs.", "positive"),
    ]
    idx = 0
    while sum(1 for x in items if x.category == "text_classification") < per_cat:
        idx += 1
        txt, lbl = templates_cls[(idx - 1) % len(templates_cls)]
        tag = f"[ticket-{rng.randint(100, 999)}]"
        prompt = (
            f"Classify the operational sentiment of {tag} \"{txt}\" as exactly one of: "
            f"positive, negative, neutral. Reply with only the label."
        )
        _add(
            BenchmarkItem(
                id=f"live_cls_{idx:03d}",
                category="text_classification",
                prompt=prompt,
                reference_answer=lbl,
                evaluation_method="classification",
                difficulty="easy",
                max_tokens=16,
                dataset_version="live_eval_v4",
                verification_spec={
                    "allowed_labels": ["positive", "negative", "neutral"],
                    "_phase2_task_category": "text_classification",
                },
            )
        )

    # 4. Structured JSON generation
    idx = 0
    hosts = ["node-alpha", "node-beta", "node-gamma", "node-delta", "node-epsilon", "node-zeta"]
    while sum(1 for x in items if x.category == "structured_json_generation") < per_cat:
        idx += 1
        host = hosts[(idx - 1) % len(hosts)]
        cores = rng.choice([4, 8, 10, 16])
        mem_gb = rng.choice([8, 16, 32])
        prompt = (
            f"Convert host spec to strict valid JSON with keys \"host\" (string), \"cores\" (int), "
            f"and \"gpu\" (boolean): host is {host}, has {cores} CPU cores, no GPU acceleration, {mem_gb}GB RAM. "
            f"Reply ONLY with the JSON object."
        )
        _add(
            BenchmarkItem(
                id=f"live_json_{idx:03d}",
                category="structured_json_generation",
                prompt=prompt,
                reference_answer={"host": host, "cores": cores, "gpu": False},
                evaluation_method="structured_json_fields",
                difficulty="medium",
                max_tokens=64,
                dataset_version="live_eval_v4",
                verification_spec={
                    "required_keys": ["host", "cores", "gpu"],
                    "expected_types": {"host": "str", "cores": "int", "gpu": "bool"},
                    "expected_values": {"host": host, "cores": cores, "gpu": False},
                    "_phase2_task_category": "structured_json_generation",
                },
            )
        )

    # 5. Logical reasoning / NLI
    idx = 0
    logic_bank = [
        (
            "Every quantized Q4 model fits under 2 GB RAM. Model Zephyr-Tiny is quantized Q4. Does Zephyr-Tiny fit under 2 GB RAM? Reply with only yes or no.",
            "yes",
            ["yes", "no"],
        ),
        (
            "If CPU saturation exceeds 95% or free RAM falls below 1 GB, the scheduler pauses new jobs. Currently CPU is 60% and free RAM is 750 MB. Does the scheduler pause new jobs? Reply with only yes or no.",
            "yes",
            ["yes", "no"],
        ),
        (
            "No streaming client sends requests when Ollama is stopped. Client C sent a streaming request at 09:15. Was Ollama stopped at 09:15? Reply with only yes or no.",
            "no",
            ["yes", "no"],
        ),
        (
            "All models in pool Alpha require GPU VRAM. Host H has zero GPU VRAM. Can any model in pool Alpha run on Host H under strict constraints? Reply with only yes or no.",
            "no",
            ["yes", "no"],
        ),
        (
            "Whenever Model S is slower than Model L, Router picks Model L unless RAM is below 2 GB. Today Model S takes 900ms, Model L takes 400ms, and free RAM is 5 GB. Does Router pick Model L? Reply with only yes or no.",
            "yes",
            ["yes", "no"],
        ),
        (
            "Premise: Exactly two worker threads hold active slots out of capacity two. Hypothesis: A third worker can start immediately without waiting. Relation (entailment or contradiction)? Reply with only one word.",
            "contradiction",
            ["entailment", "contradiction", "neutral"],
        ),
    ]
    while sum(1 for x in items if x.category == "logical_reasoning") < per_cat:
        idx += 1
        p_txt, ref_lbl, allowed = logic_bank[(idx - 1) % len(logic_bank)]
        prompt = f"[Case {idx + 500}] {p_txt}"
        _add(
            BenchmarkItem(
                id=f"live_logic_{idx:03d}",
                category="logical_reasoning",
                prompt=prompt,
                reference_answer=ref_lbl,
                evaluation_method="classification",
                difficulty="medium",
                max_tokens=24,
                dataset_version="live_eval_v4",
                verification_spec={
                    "allowed_labels": allowed,
                    "_phase2_task_category": "logical_reasoning",
                },
            )
        )

    # 6. Reading comprehension / short context QA (stored with Phase 1 BenchmarkItem category compatibility)
    idx = 0
    while sum(1 for x in items if (x.verification_spec or {}).get("_phase2_task_category") == "reading_comprehension") < (n_queries - (5 * per_cat)):
        idx += 1
        city = rng.choice(["Zurich", "Kyoto", "Montreal", "Oslo", "Austin", "Delft", "Munich", "Seoul"])
        port = rng.randint(12000, 19999)
        year = rng.randint(2028, 2034)
        prompt = (
            f"Passage: In {year}, the research cluster deployed in {city} migrated telemetry "
            f"collection cleanly onto loopback port {port} after retiring legacy proxies. "
            f"Question: On which port did telemetry run in {city}? Reply with only the port number."
        )
        _add(
            BenchmarkItem(
                id=f"live_rc_{idx:03d}",
                category="information_extraction",
                prompt=prompt,
                reference_answer=port,
                evaluation_method="numeric",
                difficulty="easy",
                max_tokens=24,
                dataset_version="live_eval_v4",
                verification_spec={"tolerance": 0.0, "_phase2_task_category": "reading_comprehension"},
            )
        )

    # Deterministic shuffle for mixed-task ordering (triggers realistic candidate evaluation diversity)
    rng.shuffle(items)

    # Leakage verification summary
    overlap_count = sum(1 for it in items if normalize_prompt_text(it.prompt) in existing_keys)
    manifest = {
        "dataset_version": "live_eval_v4",
        "seed": seed,
        "count": len(items),
        "overlap_with_phase1_to_3": overlap_count,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            "\n".join(it.model_dump_json() for it in items) + "\n",
            encoding="utf-8",
        )
        manifest["path"] = str(out_p)
        manifest["sha256"] = hashlib.sha256(out_p.read_bytes()).hexdigest()

    return items, manifest
