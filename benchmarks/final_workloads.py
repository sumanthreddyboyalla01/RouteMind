"""Leakage-checked, template-separated Phase 7 evaluation corpus (`routemind_final_v7`)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from backend.datasets.quality import char_shingles, jaccard_similarity, normalize_prompt_text

PHASE7_CORPUS_VERSION = "routemind_final_v7"

_PRIOR_CORPUS_FILES = (
    Path("datasets/benchmarks/dev_v1.jsonl"),
    Path("datasets/processed/train.jsonl"),
    Path("datasets/processed/validation.jsonl"),
    Path("datasets/processed/test.jsonl"),
    Path("datasets/benchmarks/live_eval_v4.jsonl"),
    Path("datasets/benchmarks/adaptive_v5_corpus.jsonl"),
)


def _load_prior_fingerprints() -> tuple[set[str], list[frozenset[int]]]:
    norms: set[str] = set()
    shingles: list[frozenset[int]] = []
    for path in _PRIOR_CORPUS_FILES:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            n = normalize_prompt_text(str(obj.get("prompt", "")))
            if n:
                norms.add(n)
                shingles.append(char_shingles(n, 6))
    return norms, shingles


def _build_dev_and_eval_candidates(seed: int = 7070) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    # Helper to guarantee template-family split: dev uses family *_dev, eval uses family *_eval with distinct phrasings
    # 1. Arithmetic Reasoning (10 dev + 18 eval = 28)
    for split_name, count, start_idx in (("dev", 10, 0), ("eval", 18, 100)):
        for i in range(count):
            idx = start_idx + i
            a = rng.randint(12, 48)
            b = rng.randint(6, 19)
            c = rng.randint(5, 45)
            if split_name == "dev":
                val = a * b + c
                prompt = f"Evaluate ({a} * {b}) + {c}. Respond strictly with the integer result."
                tpl = "arith_mul_add_dev"
            else:
                if i % 2 == 0:
                    val = (a + c) * b
                    prompt = f"What integer equals ({a} + {c}) multiplied by {b}? Output only the number."
                    tpl = "arith_add_mul_eval"
                else:
                    val = a * b - c
                    prompt = f"Compute {a} times {b} minus {c}. Reply with only the final integer."
                    tpl = "arith_mul_sub_eval"
            items.append({
                "id": f"v7_arith_{split_name}_{i:02d}",
                "split": split_name,
                "category": "arithmetic",
                "prompt": prompt,
                "reference_answer": val,
                "evaluation_method": "numeric",
                "verification_spec": {"tolerance": 1e-4},
                "evaluable_for_accuracy": True,
                "difficulty": "medium" if a > 25 else "easy",
                "max_tokens": 48,
                "template_family_id": tpl,
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 2. Logical Reasoning (9 dev + 18 eval = 27)
    names_pool = [
        ("Kiran", "Meera", "Tarun"), ("Elena", "Marco", "Sonia"), ("Devon", "Priya", "Luca"),
        ("Nadia", "Omar", "Tessa"), ("Hana", "Felix", "Rohan"), ("Clara", "Jude", "Asha"),
        ("Zara", "Liam", "Nikhil"), ("Ravi", "Nora", "Ishan"), ("Maya", "Owen", "Sana"),
        ("Vikram", "Leah", "Caleb"), ("Arjun", "Iris", "Noah"), ("kavya", "Ethan", "Diya"),
        ("Sid", "Eva", "Leo"), ("Ananya", "Theo", "Aria"), ("Kabeer", "Chloe", "Hugo"),
        ("Mina", "Sam", "Yash"), ("Anya", "Max", "Neil"), ("Reva", "Paul", "Gaurav"),
    ]
    for split_name, count, off in (("dev", 9, 0), ("eval", 18, 9)):
        for i in range(count):
            n1, n2, n3 = names_pool[(i + off) % len(names_pool)]
            metric = ("faster", "slower", "older", "taller")[i % 4]
            if split_name == "dev":
                if i % 3 == 0:
                    prompt = f"Rule D-{i+1}: All cluster gateways require TLS. Edge-{i+7} is a cluster gateway. Does Edge-{i+7} require TLS? Answer yes, no, or unknown."
                    ans = "yes"
                elif i % 3 == 1:
                    prompt = f"Rank D-{i+1}: {n1} scored higher than {n2}, and {n2} scored higher than {n3}. Did {n1} score higher than {n3}? Answer yes, no, or unknown."
                    ans = "yes"
                else:
                    prompt = f"Rule D-{i+1}: Some local caches use LRU eviction. Cache-Z{i+1} is a local cache. Does Cache-Z{i+1} definitely use LRU? Answer yes, no, or unknown."
                    ans = "unknown"
                tpl = f"logic_dev_{i % 3}"
            else:
                if i % 3 == 0:
                    prompt = f"Comparison #{i+1}: Given that {n1} runs {metric} than {n2}, and {n3} runs even less {metric} than {n2}, is {n3} more {metric} than {n1}? Reply only yes, no, or unknown."
                    ans = "no"
                elif i % 3 == 1:
                    prompt = f"Policy check #{i+20}: No external node may bypass firewall-alpha-{i+1}. Host-{i+20} is an external node. Can Host-{i+20} bypass firewall-alpha-{i+1}? Reply only yes, no, or unknown."
                    ans = "no"
                else:
                    p1 = 8080 + i * 2
                    p2 = 8081 + i * 2
                    prompt = f"Premise #{i+50}: Either port {p1} is bound or port {p2} is bound, and never both. Port {p1} is confirmed bound. Is port {p2} bound? Reply only yes, no, or unknown."
                    ans = "no"
                tpl = f"logic_eval_{i % 3}"
            items.append({
                "id": f"v7_logic_{split_name}_{i:02d}",
                "split": split_name,
                "category": "logical_reasoning",
                "prompt": prompt,
                "reference_answer": ans,
                "evaluation_method": "classification",
                "verification_spec": {"allowed_labels": ["yes", "no", "unknown"]},
                "evaluable_for_accuracy": True,
                "difficulty": "medium",
                "max_tokens": 24,
                "template_family_id": tpl,
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 3. Natural Language Inference (9 dev + 18 eval = 27)
    dev_nli = [
        ("The telemetry daemon flushed 120 JSON lines to local disk.", "The telemetry daemon failed to write anything.", "contradiction"),
        ("All quantized weights stayed below 1.6 GB resident memory.", "Resident memory remained under 2 GB.", "entailment"),
        ("A worker thread acquired the single-slot scheduler lock.", "The inference run was triggered from a mobile device.", "neutral"),
    ]
    eval_nli = [
        ("Every route decision ran on CPU with zero GPU acceleration.", "An NVIDIA GPU executed the forward pass.", "contradiction"),
        ("The checksum manifest confirmed all six router files match SHA-256.", "At least one router file passed integrity checking.", "entailment"),
        ("Ollama unloaded the 1.5B weights after idle timeout expired.", "A user requested the unload via the React dashboard.", "neutral"),
        ("Both verification retries remained inside the 45-second deadline.", "At least one verification attempt occurred before timeout.", "entailment"),
        ("Exact caching is disabled for requests tagged confidential.", "Confidential requests share cache entries publicly.", "contradiction"),
        ("CPU temperature rose slightly during the 30-query pilot batch.", "The workstation ran on Windows 11 Home edition.", "neutral"),
    ]
    for split_name, count, pool in (("dev", 9, dev_nli), ("eval", 18, eval_nli)):
        for i in range(count):
            prem, hyp, lbl = pool[i % len(pool)]
            tag = f"[NLI-{split_name[0].upper()}{i+1}]"
            items.append({
                "id": f"v7_nli_{split_name}_{i:02d}",
                "split": split_name,
                "category": "nli",
                "prompt": f"{tag} Premise: {prem} Hypothesis: {hyp} Classify the relation strictly as entailment, contradiction, or neutral.",
                "reference_answer": lbl,
                "evaluation_method": "classification",
                "verification_spec": {"allowed_labels": ["entailment", "contradiction", "neutral"]},
                "evaluable_for_accuracy": True,
                "difficulty": "medium",
                "max_tokens": 24,
                "template_family_id": f"nli_{split_name}_{i % len(pool)}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 4. Information Extraction (10 dev + 18 eval = 28) — uses TKT/ORD/BATCH codes distinct from Phase 5 INV-7xxx
    svc_pool = ["Gateway-East", "Vault-Core", "Ingest-02", "Queue-Main", "Proxy-Edge", "Store-Primary"]
    for split_name, count, base in (("dev", 10, 4100), ("eval", 18, 6200)):
        for i in range(count):
            svc = svc_pool[(i + (0 if split_name == "dev" else 2)) % len(svc_pool)]
            code = f"{'TKT' if split_name == 'dev' else 'ORD'}-{base + i * 19}"
            src = f"Operational dispatch from {svc} logged reference token {code} prior to maintenance window."
            prompt = (
                f"Extract only the {'ticket' if split_name == 'dev' else 'order'} reference identifier from: {src}"
            )
            items.append({
                "id": f"v7_ext_{split_name}_{i:02d}",
                "split": split_name,
                "category": "information_extraction",
                "prompt": prompt,
                "reference_answer": code,
                "evaluation_method": "normalized_exact_match",
                "verification_spec": {"source_text": src, "expected_identifier": code},
                "evaluable_for_accuracy": True,
                "difficulty": "easy",
                "max_tokens": 48,
                "template_family_id": f"ext_{split_name}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 5. Structured JSON Generation (9 dev + 18 eval = 27)
    regions = ["ap-south", "eu-west", "us-east", "ca-central", "ap-east"]
    for split_name, count, start_port in (("dev", 9, 8100), ("eval", 18, 9100)):
        for i in range(count):
            reg = regions[i % len(regions)]
            port = start_port + i * 7
            node = f"node-{split_name[0]}{i+1:02d}"
            if split_name == "dev":
                prompt = f'Emit strict JSON only with keys "node_id", "region", and "port": Node {node} operates in {reg} on port {port}.'
                spec = {"required_keys": ["node_id", "region", "port"], "expected_values": {"node_id": node, "region": reg, "port": port}}
            else:
                state = "degraded" if i % 2 == 0 else "healthy"
                prompt = f'Output a single JSON object with keys "worker", "state", and "listen_port": Service {node} reports {state} on port {port}.'
                spec = {"required_keys": ["worker", "state", "listen_port"], "expected_values": {"worker": node, "state": state, "listen_port": port}}
            items.append({
                "id": f"v7_json_{split_name}_{i:02d}",
                "split": split_name,
                "category": "structured_json_generation",
                "prompt": prompt,
                "reference_answer": spec["expected_values"],
                "evaluation_method": "structured_json_fields",
                "verification_spec": spec,
                "evaluable_for_accuracy": True,
                "difficulty": "medium",
                "max_tokens": 96,
                "template_family_id": f"json_{split_name}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 6. Text Classification (9 dev + 18 eval = 27)
    triage_dev = [
        ("PostgreSQL index scan timed out on orders_created_at.", "database"),
        ("TLS handshake reset on outbound socket port 443.", "networking"),
        ("Unauthorized Origin header attempted mutation on POST route.", "security"),
        ("React Recharts legend overflows narrow 390px viewport.", "frontend"),
    ]
    triage_eval = [
        ("SQLite write lock contention blocked audit flush.", "database"),
        ("DNS resolution latency spiked over 800ms on local loopback.", "networking"),
        ("Cross-site script tag filtered before rendering markdown.", "security"),
        ("Tailwind responsive sidebar drawer failed to collapse cleanly.", "frontend"),
        ("Composite B-tree index reduced table lookup to 2ms.", "database"),
        ("CORS preflight denied untrusted external web origin.", "security"),
    ]
    for split_name, count, pool in (("dev", 9, triage_dev), ("eval", 18, triage_eval)):
        for i in range(count):
            txt, lbl = pool[i % len(pool)]
            prompt = f"[Triage-{split_name[0].upper()}{i+1}] Categorize this incident strictly into database, networking, security, or frontend: {txt}"
            items.append({
                "id": f"v7_cls_{split_name}_{i:02d}",
                "split": split_name,
                "category": "text_classification",
                "prompt": prompt,
                "reference_answer": lbl,
                "evaluation_method": "classification",
                "verification_spec": {"allowed_labels": ["database", "networking", "security", "frontend"]},
                "evaluable_for_accuracy": True,
                "difficulty": "easy",
                "max_tokens": 24,
                "template_family_id": f"cls_{split_name}_{i % len(pool)}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 7. Reading Comprehension (9 dev + 18 eval = 27)
    for split_name, count, base_yr in (("dev", 9, 2021), ("eval", 18, 2024)):
        for i in range(count):
            yr = base_yr + (i % 4)
            cap = 128 + i * 32
            proto = ("GRPC-2", "HTTP-3", "SSE-v1")[i % 3]
            passage = (
                f"Architecture Note {split_name[0].upper()}-{i+1}: In {yr}, subsystem Delta adopted {proto} "
                f"with a strict batch queue ceiling of {cap} items before triggering backpressure."
            )
            if split_name == "dev":
                prompt = f"Read carefully: {passage} What protocol did subsystem Delta adopt? Answer with only the protocol token."
                ans = proto
            else:
                prompt = f"Passage: {passage} What exact queue ceiling number triggers backpressure? Reply only with the integer."
                ans = str(cap)
            items.append({
                "id": f"v7_rc_{split_name}_{i:02d}",
                "split": split_name,
                "category": "reading_comprehension",
                "prompt": prompt,
                "reference_answer": ans,
                "evaluation_method": "normalized_exact_match" if split_name == "dev" else "numeric",
                "verification_spec": {"source_text": passage} if split_name == "dev" else {"tolerance": 1e-4, "source_text": passage},
                "evaluable_for_accuracy": True,
                "difficulty": "easy",
                "max_tokens": 32,
                "template_family_id": f"rc_{split_name}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 8. Constraint Satisfaction (9 dev + 18 eval = 27)
    for split_name, count in (("dev", 9), ("eval", 18)):
        for i in range(count):
            nums = rng.sample(range(11, 98), 4)
            sorted_nums = sorted(nums)
            if split_name == "dev":
                ans = ", ".join(str(x) for x in sorted_nums)
                prompt = f"Arrange these four integers strictly ascending separated by ', ': {', '.join(str(x) for x in nums)}. Output only the list."
                ev_m = "normalized_exact_match"
                spec = {"sorted_list": sorted_nums}
            else:
                desc_nums = list(reversed(sorted_nums))
                ans = ", ".join(str(x) for x in desc_nums)
                prompt = f"Sort these values from largest to smallest separated by ', ': {', '.join(str(x) for x in nums)}. Return only the numbers."
                ev_m = "normalized_exact_match"
                spec = {"sorted_desc": desc_nums}
            items.append({
                "id": f"v7_const_{split_name}_{i:02d}",
                "split": split_name,
                "category": "constraint_satisfaction",
                "prompt": prompt,
                "reference_answer": ans,
                "evaluation_method": ev_m,
                "verification_spec": spec,
                "evaluable_for_accuracy": True,
                "difficulty": "medium",
                "max_tokens": 48,
                "template_family_id": f"const_{split_name}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 9. Multi-Step Reasoning (10 dev + 18 eval = 28)
    for split_name, count in (("dev", 10), ("eval", 18)):
        for i in range(count):
            rate = rng.randint(15, 40)
            hrs = rng.randint(2, 6)
            extra = rng.randint(10, 50)
            if split_name == "dev":
                ans = rate * hrs + extra
                prompt = f"A local CPU node processes {rate} tokens/sec for {hrs} seconds after completing a {extra}-token cache warmup. How many total tokens were processed? Reply integer only."
            else:
                batch_sz = rng.randint(4, 12)
                ans = (rate * hrs) - extra
                prompt = f"Problem #{i+1}: Each GPU/CPU batch holds {batch_sz} items, generating {rate} logs per minute for {hrs} minutes, with {extra} invalid logs discarded. How many valid logs remain? Integer only."
            items.append({
                "id": f"v7_multi_{split_name}_{i:02d}",
                "split": split_name,
                "category": "multi_step_reasoning",
                "prompt": prompt,
                "reference_answer": ans,
                "evaluation_method": "numeric",
                "verification_spec": {"tolerance": 1e-4},
                "evaluable_for_accuracy": True,
                "difficulty": "hard",
                "max_tokens": 64,
                "template_family_id": f"multi_{split_name}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 10. Code Understanding (9 dev + 18 eval = 27) — static trace outputs, ZERO host code execution
    for split_name, count, start_x in (("dev", 9, 2), ("eval", 18, 12)):
        for i in range(count):
            x = start_x + i
            y = 3 + (i % 7) + (1 if split_name == "eval" else 0)
            if split_name == "dev":
                out_val = x * x + y
                prompt = f"Trace mentally (do not explain): For `def f(x, y): return x*x + y`, what integer does `f({x}, {y})` return? Output integer only."
            else:
                out_val = (x + y) * 2
                prompt = f"Static Python trace #{i+1}: `vals = [{x}, {y}]; print(sum(vals) * 2)`. Output only the printed integer."
            items.append({
                "id": f"v7_code_{split_name}_{i:02d}",
                "split": split_name,
                "category": "code_understanding",
                "prompt": prompt,
                "reference_answer": out_val,
                "evaluation_method": "numeric",
                "verification_spec": {"tolerance": 1e-4},
                "evaluable_for_accuracy": True,
                "difficulty": "medium",
                "max_tokens": 48,
                "template_family_id": f"code_{split_name}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    # 11. Unsupported Open-Ended Tasks (9 dev + 18 eval = 27) — explicitly flagged evaluable_for_accuracy=False
    open_dev = [
        "Briefly explain one architectural risk of running two LLM schedulers against a single CPU Ollama daemon.",
        "Summarize why naive semantic response caching can cause subtle financial or numeric bugs.",
        "Describe one practical trade-off between aggressive LRU cache size and available workstation RAM.",
    ]
    open_eval = [
        "Explain why request-level deadlining should measure end-to-end latency rather than reset per retry.",
        "Discuss why small parameter counts do not always guarantee faster wall-clock LLM inference.",
        "Describe how process-tree private memory differs from shared system RSS on Windows workstations.",
        "Explain why a deterministic JSON syntax validator cannot certify factual accuracy.",
        "State one reason why static baseline comparisons must use identical tokenization budgets.",
        "Summarize the trade-off between verified-buffered SSE responses and immediate token streaming.",
    ]
    for split_name, count, pool in (("dev", 9, open_dev), ("eval", 18, open_eval)):
        for i in range(count):
            base_q = pool[i % len(pool)]
            prompt = f"[{split_name.upper()}-{i+1}] {base_q}"
            items.append({
                "id": f"v7_open_{split_name}_{i:02d}",
                "split": split_name,
                "category": "unsupported_open_ended",
                "prompt": prompt,
                "reference_answer": None,
                "evaluation_method": "exact_match",
                "verification_spec": {},
                "evaluable_for_accuracy": False,
                "difficulty": "hard",
                "max_tokens": 96,
                "template_family_id": f"open_{split_name}_{i % len(pool)}",
                "source": "synthetic_deterministic_v7",
                "source_license": "MIT (RouteMind)",
            })

    return items


def build_phase7_corpus(
    output_dir: Path = Path("datasets/benchmarks"),
    seed: int = 7070,
) -> dict[str, Any]:
    """Generate, validate leakage/duplicates, and freeze `routemind_final_v7` dev & eval JSONLs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prior_norms, prior_shingles = _load_prior_fingerprints()

    raw_items = _build_dev_and_eval_candidates(seed=seed)
    seen_norms: set[str] = set()
    dev_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    cross_overlaps = 0
    internal_dups = 0
    near_dups_cross_split = 0

    dev_shingles: list[frozenset[int]] = []
    for item in raw_items:
        norm = normalize_prompt_text(item["prompt"])
        if norm in seen_norms:
            internal_dups += 1
            continue
        if norm in prior_norms:
            cross_overlaps += 1
            continue
        sh = char_shingles(norm, 6)
        # Check high-similarity overlap against Phases 1-6 corpora (>=0.88 threshold)
        if any(jaccard_similarity(sh, psh) >= 0.88 for psh in prior_shingles):
            cross_overlaps += 1
            continue
        if item["split"] == "dev":
            dev_shingles.append(sh)
            dev_items.append(item)
        else:
            if any(jaccard_similarity(sh, dsh) >= 0.88 for dsh in dev_shingles):
                near_dups_cross_split += 1
            eval_items.append(item)
        seen_norms.add(norm)

    # Shuffle order reproducibly inside each split
    random.Random(seed + 1).shuffle(dev_items)
    random.Random(seed + 2).shuffle(eval_items)
    all_items = dev_items + eval_items

    corpus_p = output_dir / "routemind_final_v7_corpus.jsonl"
    dev_p = output_dir / "routemind_final_v7_dev.jsonl"
    eval_p = output_dir / "routemind_final_v7_eval.jsonl"
    manifest_p = output_dir / "routemind_final_v7_manifest.json"

    corpus_p.write_text("\n".join(json.dumps(x) for x in all_items) + "\n", encoding="utf-8")
    dev_p.write_text("\n".join(json.dumps(x) for x in dev_items) + "\n", encoding="utf-8")
    eval_p.write_text("\n".join(json.dumps(x) for x in eval_items) + "\n", encoding="utf-8")

    manifest = {
        "corpus_version": PHASE7_CORPUS_VERSION,
        "total_unique": len(all_items),
        "dev_count": len(dev_items),
        "eval_count": len(eval_items),
        "dev_evaluable_objective": sum(1 for x in dev_items if x["evaluable_for_accuracy"]),
        "eval_evaluable_objective": sum(1 for x in eval_items if x["evaluable_for_accuracy"]),
        "internal_duplicates_removed": internal_dups,
        "overlap_with_phase1_to_6": cross_overlaps,
        "near_dup_dev_eval": near_dups_cross_split,
        "categories": dict(sorted(Counter(x["category"] for x in all_items).items())),
        "dev_categories": dict(sorted(Counter(x["category"] for x in dev_items).items())),
        "eval_categories": dict(sorted(Counter(x["category"] for x in eval_items).items())),
        "sha256": {
            "corpus": hashlib.sha256(corpus_p.read_bytes()).hexdigest(),
            "dev": hashlib.sha256(dev_p.read_bytes()).hexdigest(),
            "eval": hashlib.sha256(eval_p.read_bytes()).hexdigest(),
        },
        "seed": seed,
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_phase7_items(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    print(json.dumps(build_phase7_corpus(), indent=2))
