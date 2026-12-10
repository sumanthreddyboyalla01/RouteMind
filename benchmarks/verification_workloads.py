"""Leakage-checked versioned Phase 5 adaptive verification & recovery benchmark corpus."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from backend.datasets.quality import char_shingles, jaccard_similarity, normalize_prompt_text
from backend.evaluation.dataset import BenchmarkItem

PHASE5_CORPUS_VERSION = "adaptive_v5.0.0"

_PRIOR_FILES = (
    Path("datasets/benchmarks/dev_v1.jsonl"),
    Path("datasets/processed/train.jsonl"),
    Path("datasets/processed/validation.jsonl"),
    Path("datasets/processed/test.jsonl"),
    Path("datasets/benchmarks/live_eval_v4.jsonl"),
)


def _load_prior_normalized() -> tuple[set[str], list[frozenset[int]]]:
    norms: set[str] = set()
    shingles: list[frozenset[int]] = []
    for p in _PRIOR_FILES:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            pr = obj.get("prompt", "")
            n = normalize_prompt_text(pr)
            if n:
                norms.add(n)
                shingles.append(char_shingles(n, 6))
    return norms, shingles


def _build_candidate_pool(seed: int = 5505) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # 1. Arithmetic (18 items: multi-digit multiplication/percent/combo testing verifier & recovery)
    arith_pairs = [
        (24, 16, "*"), (27, 19, "*"), (34, 17, "*"), (43, 18, "*"),
        (56, 14, "*"), (68, 15, "*"), (73, 12, "*"), (84, 13, "*"),
        (92, 11, "*"), (312, 189, "+"), (645, 278, "-"), (918, 439, "-"),
        (144, 12, "/"), (225, 15, "/"), (360, 24, "/"), (28, 25, "*"),
        (47, 16, "*"), (63, 19, "*"),
    ]
    for i, (a, b, op) in enumerate(arith_pairs):
        if op == "*":
            prompt = f"Compute {a} multiplied by {b}. Respond with ONLY the integer."
            ans = float(a * b)
        elif op == "+":
            prompt = f"What is {a} plus {b}? Output only the numeric value."
            ans = float(a + b)
        elif op == "-":
            prompt = f"Calculate {a} minus {b}. Respond with the number only."
            ans = float(a - b)
        else:
            prompt = f"What is {a} divided by {b}? Output the exact numeric result."
            ans = float(a / b)
        rows.append(
            {
                "id": f"v5_arith_{i:02d}",
                "category": "arithmetic",
                "prompt": prompt,
                "reference_answer": int(ans) if ans.is_integer() else round(ans, 4),
                "evaluation_method": "numeric",
                "verification_spec": {"tolerance": 1e-4},
                "difficulty": "medium" if op == "*" and a > 40 else "easy",
                "max_tokens": 48,
                "template_family_id": f"arith_{op}_{i % 3}",
                "source": "synthetic_deterministic",
            }
        )

    # 2. Information extraction with supplied source passages (16 items)
    vendors = ["Northstar Logistics", "Helios Semiconductors", "Boreal Biotech", "Kestrel Analytics", "Canyon Energy", "Verdant Labs", "Summit Foundry", "Aurora Freight"]
    cities = ["Bengaluru", "Austin", "Munich", "Toronto", "Zurich", "Seattle", "Singapore", "Boston"]
    for i in range(16):
        inv_code = f"INV-{7100 + i * 37}"
        vendor = vendors[i % len(vendors)]
        city = cities[(i * 3) % len(cities)]
        src = f"Purchase order issued to {vendor} in {city} referencing code {inv_code} for audit review."
        if i % 2 == 0:
            q = f"Extract ONLY the invoice code from this record: {src}"
            ref = inv_code
            tpl = "ext_inv"
        else:
            q = f"Identify ONLY the city mentioned in this note: {src}"
            ref = city
            tpl = "ext_city"
        rows.append(
            {
                "id": f"v5_ext_{i:02d}",
                "category": "information_extraction",
                "prompt": q,
                "source_text": src,
                "reference_answer": ref,
                "evaluation_method": "normalized_exact_match",
                "verification_spec": {},
                "difficulty": "easy",
                "max_tokens": 40,
                "template_family_id": tpl,
                "source": "synthetic_deterministic",
            }
        )

    # 3. Structured JSON generation (16 items)
    depts = ["Finance", "Security", "Research", "Infrastructure"]
    tiers = ["gold", "silver", "bronze", "platinum"]
    for i in range(16):
        dept = depts[i % len(depts)]
        tier = tiers[(i + 1) % len(tiers)]
        quota = 12 + i * 3
        rows.append(
            {
                "id": f"v5_json_{i:02d}",
                "category": "structured_json_generation",
                "prompt": (
                    f"Convert this specification to valid JSON ONLY with keys \"department\", \"tier\", and \"quota\": "
                    f"Department is {dept}, service tier is {tier}, and numeric quota is {quota}."
                ),
                "source_text": f"Department is {dept}, service tier is {tier}, numeric quota is {quota}.",
                "required_fields": ["department", "tier", "quota"],
                "expected_json_schema": {
                    "required": ["department", "tier", "quota"],
                    "properties": {"department": {"type": "string"}, "tier": {"type": "string"}, "quota": {"type": "integer"}},
                },
                "reference_answer": {"department": dept, "tier": tier, "quota": quota},
                "evaluation_method": "structured_json_fields",
                "verification_spec": {
                    "required_keys": ["department", "tier", "quota"],
                    "field_types": {"department": "str", "tier": "str", "quota": "int"},
                    "expected_values": {"department": dept, "tier": tier, "quota": quota},
                },
                "difficulty": "medium",
                "max_tokens": 80,
                "template_family_id": f"json_spec_{i % 4}",
                "source": "synthetic_deterministic",
            }
        )

    # 4. Text Classification (14 items)
    cls_samples = [
        ("The server upgrade completed early with zero packet loss.", "positive"),
        ("Frequent disk timeouts corrupted our nightly backup job.", "negative"),
        ("Documentation describes standard CLI flags and config options.", "neutral"),
        ("Memory footprint dropped by forty percent after quantization.", "positive"),
        ("Pipeline stalled repeatedly because of authentication failures.", "negative"),
        ("The release notes summarize version two dependencies.", "neutral"),
        ("Latency fell under ten milliseconds across all warmed nodes.", "positive"),
        ("Unexpected kernel panics halted the training cluster.", "negative"),
        ("The script reads CSV files from the local directory.", "neutral"),
        ("Throughput doubled cleanly while respecting RAM limits.", "positive"),
        ("Broken retry backoff flooded the overloaded inference endpoint.", "negative"),
        ("The report lists three hardware counters per batch.", "neutral"),
        ("Users praised the responsive streaming output and clear errors.", "positive"),
        ("Critical configuration typos prevented startup recovery.", "negative"),
    ]
    for i, (sent, lbl) in enumerate(cls_samples):
        rows.append(
            {
                "id": f"v5_cls_{i:02d}",
                "category": "classification",
                "prompt": f"Classify the sentiment as positive, negative, or neutral. Output ONLY one label word: \"{sent}\"",
                "allowed_labels": ["positive", "negative", "neutral"],
                "reference_answer": lbl,
                "evaluation_method": "classification",
                "verification_spec": {"allowed_labels": ["positive", "negative", "neutral"]},
                "difficulty": "easy",
                "max_tokens": 16,
                "template_family_id": f"cls_sent_{lbl}",
                "source": "synthetic_deterministic",
            }
        )

    # 5. Constraint Satisfaction (14 items: ascending sort & exact sum pairs)
    for i in range(14):
        if i < 7:
            vals = sorted([rng.randint(10, 95) for _ in range(4)])
            shuf = list(vals)
            rng.shuffle(shuf)
            rows.append(
                {
                    "id": f"v5_con_{i:02d}",
                    "category": "constraint_satisfaction",
                    "prompt": f"Sort these numbers in strictly ascending order separated by commas: {shuf}. Output ONLY the numbers.",
                    "reference_answer": ", ".join(str(x) for x in vals),
                    "evaluation_method": "normalized_exact_match",
                    "verification_spec": {"acceptable_answers": [" ".join(str(x) for x in vals), ", ".join(str(x) for x in vals)]},
                    "difficulty": "easy",
                    "max_tokens": 32,
                    "template_family_id": "con_sort_asc",
                    "source": "synthetic_deterministic",
                }
            )
        else:
            x = 12 + i * 3
            y = 19 + i * 2
            tot = x + y
            rows.append(
                {
                    "id": f"v5_con_{i:02d}",
                    "category": "constraint_satisfaction",
                    "prompt": (
                        f"Output two distinct positive integers that sum to {tot}, where one integer is {x}. "
                        "Write only the two numbers separated by a comma."
                    ),
                    "reference_answer": f"{x}, {y}",
                    "evaluation_method": "normalized_exact_match",
                    "verification_spec": {"acceptable_answers": [f"{x}, {y}", f"{y}, {x}", f"{x} {y}", f"{y} {x}"]},
                    "difficulty": "medium",
                    "max_tokens": 32,
                    "template_family_id": "con_sum_pair",
                    "source": "synthetic_deterministic",
                }
            )

    # 6. Logical Reasoning & Reading Comprehension (18 items)
    logic_items = [
        ("If all routers cache embeddings and RouteMind is a router, does RouteMind cache embeddings? Answer yes or no only.", "yes", "logic_sil"),
        ("Device Alpha uses less RAM than Device Beta, and Device Beta uses less RAM than Device Gamma. Which device uses the most RAM? Output ONLY one name.", "Device Gamma", "logic_ord"),
        ("A switch runs only when battery is above 20%. Battery is 14%. Will the switch run? Answer yes or no only.", "no", "logic_cond"),
        ("Queue B opens strictly before Queue C and strictly after Queue A. Which queue opens first? Answer Queue A, Queue B, or Queue C only.", "Queue A", "logic_ord2"),
        ("Every cold start loads model weights, and Process P ran without loading model weights. Was Process P a cold start? Answer yes or no only.", "no", "logic_mt"),
        ("If either disk is full or RAM exceeds 95%, requests are blocked. RAM is 97%. Are requests blocked? Answer yes or no only.", "yes", "logic_or"),
        ("Worker 1 finishes before Worker 2. Worker 3 finishes before Worker 1. Who finishes last? Output ONLY the worker name.", "Worker 2", "logic_ord3"),
        ("No cached entry may be malformed, and Response R is malformed. May Response R be cached? Answer yes or no only.", "no", "logic_cache"),
        ("Either Option X or Option Y is valid, and Option X failed validation. Which option remains valid? Output Option Y or Option X only.", "Option Y", "logic_disj"),
    ]
    for i, (q, ans, tfam) in enumerate(logic_items):
        rows.append(
            {
                "id": f"v5_log_{i:02d}",
                "category": "logical_reasoning",
                "prompt": q,
                "reference_answer": ans,
                "allowed_labels": ["yes", "no"] if ans in ("yes", "no") else [],
                "evaluation_method": "classification" if ans in ("yes", "no") else "normalized_exact_match",
                "verification_spec": {"allowed_labels": ["yes", "no"]} if ans in ("yes", "no") else {},
                "difficulty": "medium",
                "max_tokens": 24,
                "template_family_id": tfam,
                "source": "synthetic_deterministic",
            }
        )

    rc_data = [
        ("Passage: Telemetry server node Oak-9 runs port 8443 in Frankfurt and rotates logs every 12 hours.", "Which port does Oak-9 run on? Output the number only.", "8443", "rc_port"),
        ("Passage: Telemetry server node Pine-4 runs port 9090 in Dublin and keeps 7 days of snapshots.", "In which city does Pine-4 run? Output city name only.", "Dublin", "rc_city"),
        ("Passage: The scheduler sets max_concurrent=1 on laptops with under 4 GB VRAM and queue_max=16.", "What is queue_max in the passage? Output the number only.", "16", "rc_num"),
        ("Passage: Model weights in Q4_K_M format require 397 MB for 0.5B parameters and 986 MB for 1.5B.", "How many MB does the 1.5B model require? Output the number only.", "986", "rc_mb"),
        ("Passage: Experimental tag v5.2 enabled exact response caching while disabling semantic reuse.", "Which caching mode was disabled according to the passage? Reply in two words or fewer.", "semantic reuse", "rc_mode"),
        ("Passage: Lead engineer Maya Lin approved audit patch PR-412 on Wednesday.", "Who approved PR-412? Output ONLY the person name.", "Maya Lin", "rc_person"),
        ("Passage: Alert thresholds trigger a warning at 90% RAM usage and critical halt at 95% RAM usage.", "At what percentage does critical halt trigger? Reply with number and percent sign.", "95%", "rc_pct"),
        ("Passage: Cold embeddings add 220 ms latency on CPU, whereas LRU hits average under 2 ms.", "Which operation adds 220 ms latency? Reply briefly.", "cold embeddings", "rc_emb"),
        ("Passage: Benchmark suite batch-9 excluded corrupted sample ID S-88 before training split creation.", "Which sample ID was excluded? Output ONLY the ID.", "S-88", "rc_id"),
    ]
    for i, (src, q, ans, tfam) in enumerate(rc_data):
        rows.append(
            {
                "id": f"v5_rc_{i:02d}",
                "category": "reading_comprehension",
                "prompt": f"{src} Question: {q}",
                "source_text": src,
                "reference_answer": ans,
                "evaluation_method": "normalized_exact_match",
                "verification_spec": {},
                "difficulty": "easy",
                "max_tokens": 32,
                "template_family_id": tfam,
                "source": "synthetic_deterministic",
            }
        )

    # 7. Code syntax checking + unsupported open-ended items (12 + 12 = 24 items -> total 120!)
    coding_specs = [
        ("clamp_value", "Write a Python function named clamp_value(x, lo, hi) returning x bounded within [lo, hi]."),
        ("safe_ratio", "Write a Python function named safe_ratio(a, b) returning 0.0 when b == 0."),
        ("count_evens", "Write a Python function named count_evens(nums) returning how many elements are even."),
        ("reverse_tokens", "Write a Python function named reverse_tokens(text) reversing whitespace-separated words."),
        ("is_sorted_asc", "Write a Python function named is_sorted_asc(arr) returning True if arr is non-decreasing."),
        ("first_unique_char", "Write a Python function named first_unique_char(s) returning index of first unique char or -1."),
        ("sum_positive", "Write a Python function named sum_positive(items) summing strictly positive values."),
        ("flatten_pairs", "Write a Python function named flatten_pairs(pairs) flattening list of 2-tuples."),
        ("median_of_three", "Write a Python function named median_of_three(a, b, c) returning the middle value."),
        ("strip_prefix_ci", "Write a Python function named strip_prefix_ci(text, prefix) removing prefix case-insensitively."),
        ("dot_product", "Write a Python function named dot_product(u, v) computing inner product of equal-length lists."),
        ("max_gap", "Write a Python function named max_gap(nums) returning largest consecutive difference or 0."),
    ]
    for i, (fn_name, prompt) in enumerate(coding_specs):
        rows.append(
            {
                "id": f"v5_code_{i:02d}",
                "category": "basic_coding",
                "prompt": prompt,
                "reference_answer": fn_name,
                "evaluation_method": "code_test_cases",
                "verification_spec": {"function_name": fn_name, "test_cases": [{"args": [1], "expected": None}]},
                "difficulty": "medium",
                "max_tokens": 96,
                "template_family_id": f"code_{fn_name}",
                "source": "synthetic_deterministic",
            }
        )

    open_prompts = [
        "Briefly explain two operational risks of greedy cold model switching in local routing.",
        "Describe one practical benefit of separating format validation from factual verification.",
        "Summarize why bounded output token budgets protect CPU-only inference queues.",
        "Compare in two sentences why warm resident inference beats repeated cold starts.",
        "Explain why cosine embedding similarity alone cannot guarantee safe semantic caching.",
        "Give one reason strict deterministic checks should stay independent from model confidence.",
        "State two considerations when designing a fallback controller under tight system RAM.",
        "Explain why failing requests must never pollute persistent exact response caches.",
        "Describe in one short paragraph how hysteresis prevents router oscillation.",
        "Identify one downside of automatically abstaining on every open-ended user query.",
        "Briefly contrast operational timeouts with semantic task errors in LLM logging.",
        "Summarize why CPU laptops benefit from single-worker queue scheduling.",
    ]
    for i, op_q in enumerate(open_prompts):
        rows.append(
            {
                "id": f"v5_open_{i:02d}",
                "category": "unsupported_open_ended",
                "prompt": op_q,
                "reference_answer": None,
                "evaluation_method": "code_test_cases",  # No automated reference ground truth -> unevaluated by offline rubric!
                "verification_spec": {"expected_verifier_state": "UNCERTAIN"},
                "difficulty": "medium",
                "max_tokens": 64,
                "template_family_id": f"open_{i}",
                "source": "synthetic_open_ended_unverified",
            }
        )

    return rows


def build_phase5_corpus(
    output_dir: Path = Path("datasets/benchmarks"),
    seed: int = 5505,
) -> dict[str, Any]:
    """Construct leakage-free 120-query Phase 5 corpus (40 dev / 80 frozen eval) cleanly."""
    prior_norms, prior_shingles = _load_prior_normalized()
    pool = _build_candidate_pool(seed=seed)

    deduped: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    overlap_prior = 0
    for row in pool:
        n = normalize_prompt_text(row["prompt"])
        if n in seen_norm:
            continue
        if n in prior_norms:
            overlap_prior += 1
            continue
        sh = char_shingles(n, 6)
        if any(jaccard_similarity(sh, ps) >= 0.85 for ps in prior_shingles):
            overlap_prior += 1
            continue
        seen_norm.add(n)
        deduped.append(row)

    # Grouped stratified split by category & template_family_id -> ~1/3 dev (40), ~2/3 eval (80)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in deduped:
        by_cat.setdefault(r["category"], []).append(r)

    dev_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for cat in sorted(by_cat.keys()):
        items = list(by_cat[cat])
        # Group by template_family_id so near-identical template variants never cross dev/eval if grouped
        fams: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            fams.setdefault(it["template_family_id"], []).append(it)
        fam_keys = list(fams.keys())
        rng.shuffle(fam_keys)
        target_dev = max(1, round(len(items) / 3.0))
        cur_dev = 0
        for fk in fam_keys:
            grp = fams[fk]
            if cur_dev + len(grp) <= target_dev or cur_dev == 0:
                for g in grp:
                    g["split"] = "dev"
                dev_rows.extend(grp)
                cur_dev += len(grp)
            else:
                for g in grp:
                    g["split"] = "eval"
                eval_rows.extend(grp)

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "adaptive_v5_corpus.jsonl"
    dev_path = output_dir / "adaptive_v5_dev.jsonl"
    eval_path = output_dir / "adaptive_v5_eval.jsonl"
    manifest_path = output_dir / "adaptive_v5_manifest.json"

    for path, subset in ((corpus_path, deduped), (dev_path, dev_rows), (eval_path, eval_rows)):
        with path.open("w", encoding="utf-8") as fh:
            for item in subset:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    manifest = {
        "corpus_version": PHASE5_CORPUS_VERSION,
        "total_unique": len(deduped),
        "dev_count": len(dev_rows),
        "eval_count": len(eval_rows),
        "overlap_with_phase1_to_4": overlap_prior,
        "categories": {cat: len(items) for cat, items in sorted(by_cat.items())},
        "sha256": {
            "corpus": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
            "dev": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
            "eval": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_phase5_items(jsonl_path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def to_benchmark_item(row: dict[str, Any]) -> BenchmarkItem:
    return BenchmarkItem(
        id=row["id"],
        category=row["category"] if row["category"] in (
            "arithmetic", "logical_reasoning", "text_classification",
            "information_extraction", "structured_json_generation", "basic_coding"
        ) else (
            "text_classification" if row["category"] == "classification"
            else ("logical_reasoning" if row["category"] in ("constraint_satisfaction", "reading_comprehension") else "basic_coding")
        ),
        prompt=row["prompt"],
        reference_answer=row.get("reference_answer"),
        evaluation_method=row["evaluation_method"],
        verification_spec=row.get("verification_spec") or {},
        difficulty=row.get("difficulty", "medium"),
        max_tokens=int(row.get("max_tokens", 64)),
        dataset_version=PHASE5_CORPUS_VERSION,
    )
