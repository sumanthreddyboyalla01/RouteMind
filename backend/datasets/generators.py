"""Deterministic, independently verified problem generators for RouteMind Phase 2.

Every generated sample computes its reference answer via exact Python arithmetic,
boolean evaluation, schema construction, constraint solving, or trusted snippet
execution. Outputs are explicitly tagged as synthetic_deterministic_generator.
"""

from __future__ import annotations

import math
import random
from typing import Any

from backend.datasets.schema import DatasetSample
from backend.evaluation.dataset import DifficultyLevel, EvaluationMethod

SYNTH_SOURCE = "synthetic_deterministic_generator"
SYNTH_LICENSE = "MIT-RouteMind-Generated"
SYNTH_VERSION = "gen_v2.0.0"


def _make_synth_sample(
    sample_id: str,
    dataset_version: str,
    task_category: str,
    task_subcategory: str,
    prompt: str,
    reference_answer: Any,
    evaluation_method: EvaluationMethod,
    difficulty: DifficultyLevel,
    diff_method: str,
    max_tokens: int,
    template_family_id: str,
    verification_spec: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> DatasetSample:
    meta: dict[str, Any] = {"verification_spec": verification_spec or {}, "is_synthetic": True}
    if extra_meta:
        meta.update(extra_meta)
    return DatasetSample(
        sample_id=sample_id,
        dataset_version=dataset_version,
        source=SYNTH_SOURCE,
        source_version=SYNTH_VERSION,
        source_license=SYNTH_LICENSE,
        source_sample_id=sample_id,
        task_category=task_category,
        task_subcategory=task_subcategory,
        prompt=prompt,
        reference_answer=reference_answer,
        evaluation_method=evaluation_method,
        difficulty_annotation=difficulty,
        difficulty_annotation_method=diff_method,
        prompt_length=len(prompt),
        maximum_output_tokens=max_tokens,
        template_family_id=template_family_id,
        duplicate_group_id=f"synth_dg_{sample_id}",
        split="unassigned",
        metadata=meta,
    )


def generate_arithmetic_samples(
    count: int, dataset_version: str, rng: random.Random
) -> list[DatasetSample]:
    """Generate deterministic arithmetic_reasoning samples across 6 distinct template families."""
    samples: list[DatasetSample] = []
    for i in range(count):
        fam = i % 6
        sid = f"syn_arith_{i + 1:03d}"
        if fam == 0:
            a, b, c = rng.randint(12, 99), rng.randint(11, 49), rng.randint(5, 85)
            ans = a * b - c
            prompt = f"Compute ({a} * {b}) - {c}. Reply with only the final integer."
            diff: DifficultyLevel = "easy"
            tf = "arith_mul_sub_v1"
        elif fam == 1:
            base, exp, add_v, mod_v = rng.randint(3, 9), rng.randint(3, 4), rng.randint(5, 45), rng.randint(7, 19)
            ans = (base**exp + add_v) % mod_v
            prompt = f"What is the remainder when {base}^{exp} + {add_v} is divided by {mod_v}? Reply with only the integer."
            diff = "hard"
            tf = "arith_mod_pow_v1"
        elif fam == 2:
            pct = rng.choice([10, 12, 15, 20, 25, 30, 35, 40])
            whole = rng.randint(4, 40) * 20
            ans = (pct * whole) // 100
            prompt = f"What is {pct}% of {whole}? Reply with only the final number."
            diff = "easy"
            tf = "arith_pct_of_v1"
        elif fam == 3:
            w, h, border = rng.randint(6, 22), rng.randint(5, 18), rng.randint(1, 3)
            ans = (w + 2 * border) * (h + 2 * border) - (w * h)
            prompt = (
                f"A rectangular courtyard is {w} meters long and {h} meters wide. "
                f"A uniform {border}-meter wide walkway surrounds the outside edge. "
                "What is the area of the walkway alone in square meters? Reply with only the number."
            )
            diff = "hard"
            tf = "arith_border_area_v1"
        elif fam == 4:
            x, y = rng.randint(4, 24) * 3, rng.randint(4, 24) * 5
            ans = math.gcd(x, y)
            prompt = f"What is the greatest common divisor (GCD) of {x} and {y}? Reply with only the integer."
            diff = "medium"
            tf = "arith_gcd_v1"
        else:
            d, denom = rng.randint(8, 35) * 12, rng.choice([4, 6, 8, 12])
            extra = rng.randint(10, 60)
            ans = (d // denom) + extra
            prompt = f"Evaluate ({d} / {denom}) + {extra}. Reply with only the final number."
            diff = "medium"
            tf = "arith_div_add_v1"

        samples.append(
            _make_synth_sample(
                sid, dataset_version, "arithmetic_reasoning", tf,
                prompt, ans, "numeric", diff, "template_complexity_rule_v1",
                64, tf, {"tolerance": 1e-6},
            )
        )
    return samples


def generate_logical_samples(
    count: int, dataset_version: str, rng: random.Random
) -> list[DatasetSample]:
    """Generate deterministic formal logical_reasoning samples across 6 template families."""
    samples: list[DatasetSample] = []
    entities = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Omega", "Nova"]
    for i in range(count):
        fam = i % 6
        sid = f"syn_logic_{i + 1:03d}"
        if fam == 0:
            v1, v2, v3 = rng.choice([("p", "q", "r"), ("a", "b", "c"), ("x", "y", "z"), ("u", "v", "w")])
            p, q, r = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
            mode_f = rng.randint(0, 3)
            if mode_f == 0:
                val = (p and (not q)) or r
                expr = f"({v1} AND (NOT {v2})) OR {v3}"
            elif mode_f == 1:
                val = (p or q) and (not r)
                expr = f"({v1} OR {v2}) AND (NOT {v3})"
            elif mode_f == 2:
                val = (not p) or (q and r)
                expr = f"(NOT {v1}) OR ({v2} AND {v3})"
            else:
                val = (p != q) or r
                expr = f"({v1} XOR {v2}) OR {v3}"
            ans = "true" if val else "false"
            prompt = (
                f"[Case #{i+1}] Given {v1} = {p}, {v2} = {q}, {v3} = {r}, evaluate: {expr}. "
                "Reply with only 'true' or 'false'."
            )
            samples.append(
                _make_synth_sample(
                    sid, dataset_version, "logical_reasoning", "bool_eval_v1",
                    prompt, ans, "classification", "easy", "logic_depth_rule_v1",
                    32, f"logic_bool_eval_{mode_f}_v1", {"allowed_labels": ["true", "false"]},
                )
            )
        elif fam == 1:
            total = rng.randint(35, 90)
            a = rng.randint(15, total - 10)
            b = rng.randint(15, total - 10)
            both = rng.randint(max(2, a + b - total + 1), min(a, b) - 1)
            ans = total - (a + b - both)
            prompt = (
                f"In a cohort of {total} developers, {a} use Linux, {b} use Docker, "
                f"and {both} use both Linux and Docker. How many developers use neither? "
                "Reply with only the integer."
            )
            samples.append(
                _make_synth_sample(
                    sid, dataset_version, "logical_reasoning", "inclusion_exclusion_v1",
                    prompt, ans, "numeric", "medium", "logic_depth_rule_v1",
                    48, "logic_set_card_v1", {"tolerance": 1e-6},
                )
            )
        elif fam == 2:
            names = rng.sample(entities, 4)
            # Strict descending order names[0] > names[1] > names[2] > names[3]
            idx_q = rng.choice([0, 3])
            q_word = "highest" if idx_q == 0 else "lowest"
            prompt = (
                f"Four nodes ({', '.join(names)}) have distinct priority scores. "
                f"{names[0]} scores higher than {names[1]}. "
                f"{names[2]} scores lower than {names[1]}. "
                f"{names[3]} scores lower than {names[2]}. "
                f"Which node has the {q_word} priority score? Reply with only the node name."
            )
            samples.append(
                _make_synth_sample(
                    sid, dataset_version, "logical_reasoning", "transitive_order_v1",
                    prompt, names[idx_q], "normalized_exact_match", "medium", "logic_depth_rule_v1",
                    32, "logic_order_4_v1", {},
                )
            )
        elif fam == 3:
            v1, v2 = rng.choice([("p", "q"), ("a", "b"), ("m", "n"), ("x", "y")])
            p, q = rng.choice([True, False]), rng.choice([True, False])
            imp = (not p) or q
            ans = "true" if imp else "false"
            prompt = (
                f"[Case #{i+1}] Evaluate the logical implication ({v1} IMPLIES {v2}) when {v1} = {p} and {v2} = {q}. "
                "Reply with only 'true' or 'false'."
            )
            samples.append(
                _make_synth_sample(
                    sid, dataset_version, "logical_reasoning", "implication_v1",
                    prompt, ans, "classification", "easy", "logic_depth_rule_v1",
                    32, "logic_implication_v1", {"allowed_labels": ["true", "false"]},
                )
            )
        elif fam == 4:
            # Modus tollens / modus ponens
            mode = rng.choice(["ponens", "tollens"])
            cond_items = rng.choice([
                ("CPU temperature exceeds 90C", "thermal throttling activates"),
                ("memory usage exceeds 95%", "the watchdog pauses scheduling"),
                ("the checksum fails", "the deployment is aborted"),
                ("disk latency exceeds 50ms", "write buffering engages"),
                ("the TLS cert expires", "handshake validation rejects"),
            ])
            if mode == "ponens":
                prompt = (
                    f"[Case #{i+1}] Rule: If {cond_items[0]}, then {cond_items[1]}. "
                    f"Observation: {cond_items[0].capitalize()}. "
                    f"Question: Does {cond_items[1].replace('activates', 'activate').replace('pauses', 'pause').replace('is aborted', 'get aborted').replace('engages', 'engage').replace('rejects', 'reject')}? "
                    "Reply with only 'yes' or 'no'."
                )
                ans = "yes"
            else:
                prompt = (
                    f"[Case #{i+1}] Rule: If {cond_items[0]}, then {cond_items[1]}. "
                    f"Observation: It is false that {cond_items[1]}. "
                    f"Question: Did {cond_items[0]}? Reply with only 'yes' or 'no'."
                )
                ans = "no"
            samples.append(
                _make_synth_sample(
                    sid, dataset_version, "logical_reasoning", "propositional_rule_v1",
                    prompt, ans, "classification", "medium", "logic_depth_rule_v1",
                    32, f"logic_rule_{mode}_v1", {"allowed_labels": ["yes", "no"]},
                )
            )
        else:
            # Truth-teller / Liar puzzle with varied container names
            c1, c2 = rng.sample(["Box A", "Box B", "Vault 1", "Vault 2", "Door X", "Door Y", "Gate P", "Gate Q"], 2)
            truth_box = rng.choice([c1, c2])
            if truth_box == c1:
                prompt = (
                    f"Two containers ({c1} and {c2}) have labels. Exactly ONE label is true. "
                    f"{c1}'s label says: '{c2} is unsafe.' "
                    f"{c2}'s label says: 'Both labels are false.' "
                    f"Which container is safe? Reply with only '{c1}' or '{c2}'."
                )
            else:
                prompt = (
                    f"Two containers ({c1} and {c2}) have labels. Exactly ONE label is true. "
                    f"{c1}'s label says: 'Both labels are false.' "
                    f"{c2}'s label says: '{c2} is safe.' "
                    f"Which container is safe? Reply with only '{c1}' or '{c2}'."
                )
            samples.append(
                _make_synth_sample(
                    sid, dataset_version, "logical_reasoning", "truth_liar_v1",
                    prompt, truth_box, "classification", "hard", "logic_depth_rule_v1",
                    32, f"logic_liar_v1",
                    {"allowed_labels": [c1, c2]},
                )
            )
    return samples


def generate_classification_samples(
    count: int, dataset_version: str, rng: random.Random
) -> list[DatasetSample]:
    """Generate deterministic text_classification samples across 8 diverse template families."""
    families = [
        {
            "tf": "cls_deploy_sentiment_v1",
            "sub": "sentiment",
            "labels": ["positive", "negative", "neutral"],
            "diff": "easy",
            "instruction": "Classify the sentiment of the log note as 'positive', 'negative', or 'neutral'. Reply with only one label.",
            "items": [
                ("positive", "Service {svc} rolled out cleanly and cut P95 latency by {pct}%."),
                ("positive", "Throughput on {svc} doubled after enabling quantized batching."),
                ("negative", "Worker {svc} crashed repeatedly with out-of-memory errors during startup."),
                ("negative", "Inference timeouts on {svc} broke downstream SLA targets for 40 minutes."),
                ("neutral", "Configuration for {svc} specifies {n} retries and a {sec}s timeout."),
                ("neutral", "Release {ver} of {svc} updated internal logging timestamps to UTC."),
            ],
        },
        {
            "tf": "cls_ticket_triage_v1",
            "sub": "support_triage",
            "labels": ["billing", "technical_support", "feature_request"],
            "diff": "medium",
            "instruction": "Classify the support message as 'billing', 'technical_support', or 'feature_request'. Reply with only one label.",
            "items": [
                ("billing", "Invoice #{inv} shows a duplicate charge of ${amt} on our corporate card."),
                ("billing", "Please update our tax ID and resend the receipt for {svc} subscription."),
                ("technical_support", "Running {svc} {ver} fails with HTTP 503 when local port {port} is queried."),
                ("technical_support", "Memory usage on {svc} spikes to 99% immediately after model initialization."),
                ("feature_request", "Could you add Parquet export support to the {svc} CLI in a future version?"),
                ("feature_request", "It would help our team if {svc} supported custom JSONL output schemas."),
            ],
        },
        {
            "tf": "cls_incident_severity_v1",
            "sub": "incident_severity",
            "labels": ["low", "medium", "critical"],
            "diff": "medium",
            "instruction": "Classify the operational incident severity as 'low', 'medium', or 'critical'. Reply with only one label.",
            "items": [
                ("low", "Minor typo discovered in the developer README for {svc} {ver}."),
                ("low", "Non-blocking deprecation warning printed during {svc} unit test teardown."),
                ("medium", "Staging runner {svc} experienced intermittent {sec}s delays during nightly CI."),
                ("medium", "Cache hit ratio on {svc} dropped by {pct}% without causing request failures."),
                ("critical", "Primary inference cluster {svc} is unreachable and all user requests are failing."),
                ("critical", "Uncontrolled memory leak on {svc} triggered host kernel panic across production."),
            ],
        },
        {
            "tf": "cls_issue_domain_v1",
            "sub": "engineering_domain",
            "labels": ["performance", "security", "documentation"],
            "diff": "hard",
            "instruction": "Classify the engineering issue domain as 'performance', 'security', or 'documentation'. Reply with only one label.",
            "items": [
                ("performance", "Scanning all OS processes in {svc} added {sec}s latency per telemetry snapshot."),
                ("performance", "Cold-loading a 4B model on CPU pushed P95 response latency above {sec}s."),
                ("security", "Audit found unsanitized model-generated Python code passed to host exec() in {svc}."),
                ("security", "Container spec for {svc} exposed a world-writable volume and hardcoded token."),
                ("documentation", "CLI usage guide for {svc} lists an obsolete flag name not present in {ver}."),
                ("documentation", "Architecture diagram in {svc} omits the newly added checkpoint module."),
            ],
        },
        {
            "tf": "cls_customer_intent_v1",
            "sub": "customer_intent",
            "labels": ["inquiry", "cancellation", "upgrade"],
            "diff": "easy",
            "instruction": "Classify the user intent as 'inquiry', 'cancellation', or 'upgrade'. Reply with only one label.",
            "items": [
                ("inquiry", "Does {svc} {ver} support Windows 11 CPU-only environments without CUDA?"),
                ("inquiry", "What is the default context window configured for {svc} benchmarks?"),
                ("cancellation", "Please terminate our {svc} workspace plan before next Monday's renewal."),
                ("cancellation", "Cancel my recurring account #{inv} effective at the end of this cycle."),
                ("upgrade", "We want to expand from {n} seats to the enterprise tier for {svc}."),
                ("upgrade", "Please move account #{inv} to the higher concurrency quota tier today."),
            ],
        },
        {
            "tf": "cls_contrastive_sentiment_v1",
            "sub": "contrastive_sentiment",
            "labels": ["positive", "negative", "neutral"],
            "diff": "hard",
            "instruction": "Classify the overall sentiment of this review as 'positive', 'negative', or 'neutral'. Reply with only one label.",
            "items": [
                ("negative", "Although the UI of {svc} looks polished, the backend times out on every request and cannot be used."),
                ("negative", "Setup was quick, yet {svc} {ver} corrupts checkpoint files and loses hours of progress."),
                ("positive", "Initial configuration of {svc} took {n} minutes, but afterwards latency dropped by {pct}% reliably."),
                ("positive", "Despite modest laptop hardware, {svc} ran smoothly with zero errors across {n} runs."),
                ("neutral", "While {svc} {ver} uses JSONL by default, users may select CSV output via a flag."),
                ("neutral", "{svc} supports both warm-start and cold-start modes depending on the CLI option."),
            ],
        },
        {
            "tf": "cls_http_outcome_v1",
            "sub": "http_triage",
            "labels": ["client_error", "server_error", "timeout"],
            "diff": "medium",
            "instruction": "Classify the HTTP failure mode as 'client_error', 'server_error', or 'timeout'. Reply with only one label.",
            "items": [
                ("client_error", "Request to {svc} failed with HTTP 404 because model tag was not found."),
                ("client_error", "Endpoint on {svc} rejected malformed JSON payload with HTTP 400."),
                ("server_error", "Local daemon {svc} returned HTTP 502 Bad Gateway during worker restart."),
                ("server_error", "Internal runtime panic in {svc} produced HTTP 500 on /api/generate."),
                ("timeout", "Connection to {svc} on port {port} exceeded {sec}s read deadline before first token."),
                ("timeout", "Streaming response from {svc} stalled mid-generation until socket deadline expired."),
            ],
        },
        {
            "tf": "cls_data_split_risk_v1",
            "sub": "ml_qa_triage",
            "labels": ["leakage_risk", "valid_split", "schema_error"],
            "diff": "hard",
            "instruction": "Classify the dataset audit finding as 'leakage_risk', 'valid_split', or 'schema_error'. Reply with only one label.",
            "items": [
                ("leakage_risk", "Near-duplicate variants from template {svc} appeared in both training and test sets."),
                ("leakage_risk", "Two questions sharing the same reading passage were split across validation and test."),
                ("valid_split", "All template families and duplicate groups remain strictly disjoint across {n} splits."),
                ("valid_split", "Grouped splitting preserved zero overlap with the held-out {svc} dev corpus."),
                ("schema_error", "Record #{inv} is missing required field prompt_length and failed validation."),
                ("schema_error", "Classification item in {svc} lacks allowed_labels in verification_spec."),
            ],
        },
    ]

    svcs = [f"svc-{k}" for k in range(1, 25)] + ["routemind", "ollama-worker", "telemetry-agent", "eval-runner", "checkpoint-svc", "model-loader"]
    samples: list[DatasetSample] = []
    for i in range(count):
        fam = families[i % len(families)]
        label, tmpl = fam["items"][(i // len(families)) % len(fam["items"])]
        text = tmpl.format(
            svc=rng.choice(svcs),
            pct=rng.randint(10, 85),
            n=rng.randint(2, 24),
            sec=rng.randint(5, 300),
            ver=f"v{rng.randint(1,6)}.{rng.randint(0,15)}.{rng.randint(0,25)}",
            inv=rng.randint(1000, 99999),
            amt=rng.randint(25, 950),
            port=rng.choice([8000, 8080, 8443, 9090, 11434, 11435]),
        )
        prompt = f"{fam['instruction']}\nText: [Ticket-{i+1}] {text}"
        samples.append(
            _make_synth_sample(
                f"syn_cls_{i + 1:03d}",
                dataset_version,
                "text_classification",
                fam["sub"],
                prompt,
                label,
                "classification",
                fam["diff"],
                "classification_family_rule_v1",
                32,
                fam["tf"],
                {"allowed_labels": fam["labels"]},
            )
        )
    return samples


def generate_extraction_samples(
    count: int, dataset_version: str, rng: random.Random
) -> list[DatasetSample]:
    """Generate deterministic information_extraction samples across 8 template families."""
    first_names = ["Elena", "Kenji", "Priya", "Carlos", "Maya", "Liam", "Noah", "Zara", "Aarav", "Sofia"]
    last_names = ["Vance", "Sato", "Nair", "Ortega", "Lin", "Patel", "Chen", "Kowalski", "Silva", "Tanaka"]
    orgs = ["Northstar Systems", "Cascade Compute", "Vertex Labs", "Helios AI", "Redwood Infra", "Kestrel Data"]
    models = ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "phi3:mini", "llama3.2:1b", "gemma2:2b"]
    err_codes = ["ERR_OOM_GUARD", "ERR_CONN_RESET", "ERR_TIMEOUT_READ", "ERR_MODEL_404", "ERR_HASH_MISMATCH"]

    samples: list[DatasetSample] = []
    for i in range(count):
        fam = i % 8
        sid = f"syn_ext_{i + 1:03d}"
        if fam == 0:
            user = f"{rng.choice(first_names).lower()}.{rng.choice(last_names).lower()}{rng.randint(1,99)}"
            dom = rng.choice(["routemind.dev", "compute-lab.org", "infra-ops.io", "bench-team.net"])
            email = f"{user}@{dom}"
            prompt = f"Extract only the email address from the text below.\nText: Escalate build alerts to {email} within {rng.randint(2,12)} hours."
            samples.append(_make_synth_sample(sid, dataset_version, "information_extraction", "email", prompt, email, "normalized_exact_match", "easy", "extraction_slot_rule_v1", 48, "ext_email_v1"))
        elif fam == 1:
            yr, mo, dy = rng.randint(2024, 2027), rng.randint(1, 12), rng.randint(1, 28)
            iso_date = f"{yr:04d}-{mo:02d}-{dy:02d}"
            prompt = f"Extract only the ISO date (YYYY-MM-DD) from the text below.\nText: Cluster snapshot archived on {iso_date} at {rng.randint(10,23)}:00 UTC."
            samples.append(_make_synth_sample(sid, dataset_version, "information_extraction", "iso_date", prompt, iso_date, "exact_match", "easy", "extraction_slot_rule_v1", 32, "ext_date_v1"))
        elif fam == 2:
            port = rng.randint(8000, 19999)
            prompt = f"Extract only the port number from the text below.\nText: Local worker node-{rng.randint(1,9)} listens on 127.0.0.1:{port}."
            samples.append(_make_synth_sample(sid, dataset_version, "information_extraction", "port", prompt, port, "numeric", "easy", "extraction_slot_rule_v1", 32, "ext_port_v1", {"tolerance": 1e-6}))
        elif fam == 3:
            ver = f"v{rng.randint(1,5)}.{rng.randint(0,12)}.{rng.randint(0,20)}"
            prompt = f"Extract only the version tag (including leading 'v') from the text below.\nText: Artifact checksum verified for release {ver} on Windows 11."
            samples.append(_make_synth_sample(sid, dataset_version, "information_extraction", "version", prompt, ver, "normalized_exact_match", "easy", "extraction_slot_rule_v1", 32, "ext_version_v1"))
        elif fam == 4:
            person = f"{rng.choice(first_names)} {rng.choice(last_names)}"
            org = rng.choice(orgs)
            prompt = f"Extract only the organization name from the text below.\nText: {person} joined {org} as Principal Systems Architect in {rng.randint(2019,2026)}."
            samples.append(_make_synth_sample(sid, dataset_version, "information_extraction", "organization", prompt, org, "normalized_exact_match", "medium", "extraction_slot_rule_v1", 48, "ext_org_v1"))
        elif fam == 5:
            ram_gb = rng.choice([8, 16, 24, 32, 48, 64, 128])
            prompt = f"Extract only the RAM size in GB as a number from the text below.\nText: Workstation-{rng.randint(10,99)} includes {rng.choice([8,10,12,16])} CPU cores, {ram_gb} GB DDR5 RAM, and a 1 TB SSD."
            samples.append(_make_synth_sample(sid, dataset_version, "information_extraction", "ram_gb", prompt, ram_gb, "numeric", "medium", "extraction_slot_rule_v1", 32, "ext_ram_v1", {"tolerance": 1e-6}))
        elif fam == 6:
            code = f"{rng.choice(err_codes)}_{rng.randint(10,99)}"
            prompt = f"Extract only the error code from the log entry below.\nLog: [worker-{rng.randint(1,8)}] aborted batch {rng.randint(100,999)} with error {code} after retry."
            samples.append(_make_synth_sample(sid, dataset_version, "information_extraction", "error_code", prompt, code, "normalized_exact_match", "medium", "extraction_slot_rule_v1", 48, "ext_err_code_v1"))
        else:
            m1, m2, m3 = rng.sample(models, 3)
            prompt = (
                "Extract only the fallback model identifier from the policy description below.\n"
                f"Policy: Route trivial queries to {m1}, standard queries to {m2}, and escalate to {m3} on verification failure."
            )
            samples.append(_make_synth_sample(sid, dataset_version, "information_extraction", "fallback_model", prompt, m3, "normalized_exact_match", "hard", "extraction_slot_rule_v1", 48, "ext_fallback_model_v1"))
    return samples


def generate_json_samples(
    count: int, dataset_version: str, rng: random.Random
) -> list[DatasetSample]:
    """Generate deterministic structured_json_generation samples across 8 schema families."""
    names = ["Ada Lovelace", "Alan Turing", "Grace Hopper", "Kenji Sato", "Priya Nair", "Linus Torvalds"]
    roles = ["Mathematician", "Systems Engineer", "Compiler Architect", "ML Researcher"]
    models = ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b"]

    samples: list[DatasetSample] = []
    for i in range(count):
        fam = i % 8
        sid = f"syn_json_{i + 1:03d}"
        if fam == 0:
            n, r = rng.choice(names), rng.choice(roles)
            ref = {"name": n, "role": r}
            prompt = f'Return ONLY a valid JSON object with keys "name" and "role" from: Name: {n}, Role: {r}.'
            spec = {"required_keys": ["name", "role"], "expected_types": {"name": "str", "role": "str"}, "expected_values": ref}
            diff: DifficultyLevel = "easy"
            tf = "json_person_role_v1"
        elif fam == 1:
            srv = f"node-{rng.randint(1,20):02d}"
            port = rng.choice([8080, 8443, 11434, 9000])
            active = rng.choice([True, False])
            ref = {"server": srv, "port": port, "active": active}
            prompt = f'Return ONLY a valid JSON object with keys "server" (string), "port" (integer), and "active" (boolean) for: Server: {srv}, Port: {port}, Active: {str(active).lower()}.'
            spec = {"required_keys": ["server", "port", "active"], "expected_types": {"server": "str", "port": "int", "active": "bool"}, "expected_values": ref}
            diff = "easy"
            tf = "json_server_status_v1"
        elif fam == 2:
            m = rng.choice(models)
            mt = rng.randint(48, 512)
            ref = {"model": m, "max_tokens": mt}
            prompt = f'[Cfg-{i+1}] Return ONLY a valid JSON object with keys "model" (string) and "max_tokens" (integer) for: Model: {m}, MaxTokens: {mt}.'
            spec = {"required_keys": ["model", "max_tokens"], "expected_types": {"model": "str", "max_tokens": "int"}, "expected_values": ref}
            diff = "easy"
            tf = "json_model_cfg_v1"
        elif fam == 3:
            oid = rng.randint(1000, 9999)
            cust = rng.choice(names)
            items_cnt = rng.randint(2, 9)
            total = round(rng.uniform(15.0, 199.0), 2)
            ref = {"order_id": oid, "customer": cust, "item_count": items_cnt, "total_usd": total}
            prompt = f'Return ONLY a valid JSON object with keys "order_id" (integer), "customer" (string), "item_count" (integer), and "total_usd" (number) from: Order #{oid} by {cust} includes {items_cnt} items totaling ${total:.2f}.'
            spec = {"required_keys": ["order_id", "customer", "item_count", "total_usd"], "expected_types": {"order_id": "int", "customer": "str", "item_count": "int", "total_usd": "number"}, "expected_values": ref}
            diff = "medium"
            tf = "json_order_summary_v1"
        elif fam == 4:
            method = rng.choice(["GET", "POST"])
            ep = rng.choice(["/api/tags", "/api/generate", "/api/ps"])
            code = rng.choice([404, 500, 502, 503])
            retries = rng.randint(1, 5)
            ref = {"method": method, "endpoint": ep, "status_code": code, "retries": retries}
            prompt = f'Return ONLY a valid JSON object with keys "method" (string), "endpoint" (string), "status_code" (integer), and "retries" (integer) from: {method} {ep} failed with status {code} after {retries} retries.'
            spec = {"required_keys": ["method", "endpoint", "status_code", "retries"], "expected_types": {"method": "str", "endpoint": "str", "status_code": "int", "retries": "int"}, "expected_values": ref}
            diff = "medium"
            tf = "json_http_error_v1"
        elif fam == 5:
            conn = rng.randint(5, 20)
            read_t = rng.choice([60, 90, 120, 180])
            verify = rng.choice([True, False])
            ref = {"connect": conn, "read": read_t, "verify_ssl": verify}
            prompt = f'Return ONLY a valid JSON object with keys "connect" (integer), "read" (integer), and "verify_ssl" (boolean) from: Timeout config: connect={conn}, read={read_t}, verify_ssl={str(verify).lower()}.'
            spec = {"required_keys": ["connect", "read", "verify_ssl"], "expected_types": {"connect": "int", "read": "int", "verify_ssl": "bool"}, "expected_values": ref}
            diff = "medium"
            tf = "json_timeout_cfg_v1"
        elif fam == 6:
            rid = f"exp_{rng.randint(10,99)}"
            m = rng.choice(models)
            cnt = rng.randint(20, 300)
            acc = round(rng.uniform(0.55, 0.98), 2)
            p95 = round(rng.uniform(120.0, 950.0), 1)
            ref = {"run_id": rid, "model": m, "item_count": cnt, "accuracy": acc, "p95_latency_ms": p95}
            prompt = f'Return ONLY a valid JSON object with keys "run_id" (string), "model" (string), "item_count" (integer), "accuracy" (number), and "p95_latency_ms" (number) from: Benchmark run {rid} evaluated {m} on {cnt} items with accuracy {acc:.2f} and p95 latency {p95:.1f} ms.'
            spec = {"required_keys": ["run_id", "model", "item_count", "accuracy", "p95_latency_ms"], "expected_types": {"run_id": "str", "model": "str", "item_count": "int", "accuracy": "number", "p95_latency_ms": "number"}, "expected_values": ref}
            diff = "hard"
            tf = "json_bench_summary_v1"
        else:
            sev = rng.choice(["low", "medium", "high"])
            svc = rng.choice(["router-api", "hw-guard", "eval-worker"])
            reg = rng.choice(["local", "edge-1", "lab-win"])
            ack = rng.choice([True, False])
            ref = {"severity": sev, "service": svc, "region": reg, "acknowledged": ack}
            prompt = f'Return ONLY a valid JSON object with keys "severity" (string), "service" (string), "region" (string), and "acknowledged" (boolean) from: Alert severity={sev}, service={svc}, region={reg}, acknowledged={str(ack).lower()}.'
            spec = {"required_keys": ["severity", "service", "region", "acknowledged"], "expected_types": {"severity": "str", "service": "str", "region": "str", "acknowledged": "bool"}, "expected_values": ref}
            diff = "hard"
            tf = "json_incident_alert_v1"

        samples.append(
            _make_synth_sample(
                sid, dataset_version, "structured_json_generation", tf,
                prompt, ref, "structured_json_fields", diff,
                "json_field_count_rule_v1", 128, tf, spec,
            )
        )
    return samples


def generate_constraint_samples(
    count: int, dataset_version: str, rng: random.Random
) -> list[DatasetSample]:
    """Generate deterministic constraint_satisfaction problems verified by Python solvers."""
    samples: list[DatasetSample] = []
    letters = ["A", "B", "C", "D"]
    for i in range(count):
        fam = i % 6
        sid = f"syn_csp_{i + 1:03d}"
        if fam == 0:
            # 4-task strict precedence chain with varied label sets
            task_set = rng.choice([["A", "B", "C", "D"], ["P", "Q", "R", "S"], ["J1", "J2", "J3", "J4"], ["M1", "M2", "M3", "M4"]])
            order = list(task_set)
            rng.shuffle(order)
            pos = rng.choice([2, 3])
            pos_word = "second" if pos == 2 else "third"
            prompt = (
                f"Four tasks {', '.join(task_set)} run sequentially. "
                f"{order[0]} must finish before {order[1]} starts. "
                f"{order[2]} must start after {order[1]} finishes. "
                f"{order[3]} must start after {order[2]} finishes. "
                f"Which task runs {pos_word}? Reply with only the task identifier."
            )
            samples.append(_make_synth_sample(sid, dataset_version, "constraint_satisfaction", "precedence_order_v1", prompt, order[pos - 1], "normalized_exact_match", "medium", "csp_variable_count_rule_v1", 32, "csp_task_order_v1"))
        elif fam == 1:
            # Unique integer satisfying modular + range constraints
            mod_a, mod_b = rng.choice([(3, 5), (4, 7), (5, 6), (3, 7)])
            candidates = list(range(10, 60))
            rem_a = rng.randint(1, mod_a - 1)
            rem_b = rng.randint(1, mod_b - 1)
            matches = [x for x in candidates if x % mod_a == rem_a and x % mod_b == rem_b]
            # Restrict window so exactly ONE integer matches
            target = matches[0]
            low = max(10, target - rng.randint(1, 5))
            high = min(59, target + rng.randint(1, 5))
            exact_matches = [x for x in range(low, high + 1) if x % mod_a == rem_a and x % mod_b == rem_b]
            assert len(exact_matches) == 1
            prompt = (
                f"Find the unique integer x between {low} and {high} (inclusive) such that "
                f"x mod {mod_a} == {rem_a} and x mod {mod_b} == {rem_b}. "
                "Reply with only the integer."
            )
            samples.append(_make_synth_sample(sid, dataset_version, "constraint_satisfaction", "modular_bounds_v1", prompt, exact_matches[0], "numeric", "hard", "csp_variable_count_rule_v1", 48, "csp_mod_window_v1", {"tolerance": 1e-6}))
        elif fam == 2:
            # Memory budget feasibility: pick largest model <= budget
            budget = rng.randint(800, 4800)
            s1 = rng.randint(300, 750)
            s2 = rng.randint(1100, 1700)
            s3 = rng.randint(2100, 2900)
            s4 = rng.randint(3600, 4600)
            models_mb = [("Model-S", s1), ("Model-M", s2), ("Model-L", s3), ("Model-XL", s4)]
            feasible = [m for m, sz in models_mb if sz <= budget]
            best_m = feasible[-1]
            opts_str = ", ".join(f"{m} ({sz} MB)" for m, sz in models_mb)
            prompt = (
                f"Available RAM is {budget} MB. Candidate models require: {opts_str}. "
                "Select the largest candidate model that fits strictly within available RAM. "
                "Reply with only the model name (e.g., 'Model-M')."
            )
            samples.append(_make_synth_sample(sid, dataset_version, "constraint_satisfaction", "memory_fit_v1", prompt, best_m, "normalized_exact_match", "easy", "csp_variable_count_rule_v1", 32, "csp_ram_budget_v1"))
        elif fam == 3:
            # Pair sum constraint on small list
            nums = sorted(rng.sample(range(2, 25), 5))
            a, b = rng.sample(nums, 2)
            target = a + b
            # Ensure unique pair sum
            pairs = [(x, y) for idx, x in enumerate(nums) for y in nums[idx + 1 :] if x + y == target]
            while len(pairs) != 1:
                nums = sorted(rng.sample(range(2, 30), 5))
                a, b = rng.sample(nums, 2)
                target = a + b
                pairs = [(x, y) for idx, x in enumerate(nums) for y in nums[idx + 1 :] if x + y == target]
            ans = max(pairs[0])
            prompt = (
                f"From the set {nums}, choose the unique pair of distinct numbers whose sum is {target}. "
                "What is the larger number in that pair? Reply with only the integer."
            )
            samples.append(_make_synth_sample(sid, dataset_version, "constraint_satisfaction", "unique_pair_sum_v1", prompt, ans, "numeric", "medium", "csp_variable_count_rule_v1", 48, "csp_pair_sum_v1", {"tolerance": 1e-6}))
        elif fam == 4:
            # Schedule conflict with varied start hours
            base_h = rng.randint(6, 12)
            slots = [(base_h, base_h + 2), (base_h + 1, base_h + 3), (base_h + 2, base_h + 4), (base_h + 5, base_h + 7)]
            b_off = rng.randint(0, 3)
            blocked = (base_h + b_off, base_h + b_off + 1)
            feasible_slots = [s for s in slots if not (s[0] < blocked[1] and blocked[0] < s[1])]
            ans = len(feasible_slots)
            prompt = (
                f"Candidate maintenance windows are {slots} (in 24h hours). "
                f"A critical job runs during {blocked} and cannot overlap. "
                "How many candidate windows do NOT overlap with the critical job? Reply with only the integer."
            )
            samples.append(_make_synth_sample(sid, dataset_version, "constraint_satisfaction", "interval_conflict_v1", prompt, ans, "numeric", "medium", "csp_variable_count_rule_v1", 48, "csp_interval_v1", {"tolerance": 1e-6}))
        else:
            # Two-constraint selection among 4 randomized items (latency <= L and accuracy >= A)
            l1 = rng.randint(60, 110)
            l2 = l1 + rng.randint(30, 60)
            l3 = l2 + rng.randint(40, 80)
            l4 = l3 + rng.randint(50, 90)
            a1 = rng.randint(70, 76)
            a2 = a1 + rng.randint(5, 8)
            a3 = a2 + rng.randint(4, 7)
            a4 = a3 + rng.randint(3, 6)
            cands = [("C1", l1, a1), ("C2", l2, a2), ("C3", l3, a3), ("C4", l4, a4)]
            pick_idx = rng.choice([1, 2])
            max_lat = cands[pick_idx + 1][1] - 5
            min_acc = cands[pick_idx][2]
            valid = [name for name, lat, acc in cands if lat <= max_lat and acc >= min_acc]
            best = valid[0]
            desc = "; ".join(f"{n}: latency={l}ms, accuracy={a}%" for n, l, a in cands)
            prompt = (
                f"Candidates: {desc}. "
                f"Select the lowest-latency candidate that satisfies latency <= {max_lat}ms AND accuracy >= {min_acc}%. "
                "Reply with only the candidate ID (e.g., 'C2')."
            )
            samples.append(_make_synth_sample(sid, dataset_version, "constraint_satisfaction", "multi_constraint_route_v1", prompt, best, "normalized_exact_match", "hard", "csp_variable_count_rule_v1", 32, "csp_sla_select_v1"))
    return samples


def generate_multistep_samples(
    count: int, dataset_version: str, rng: random.Random
) -> list[DatasetSample]:
    """Generate deterministic multi_step_problem_solving samples across 6 template families."""
    samples: list[DatasetSample] = []
    for i in range(count):
        fam = i % 6
        sid = f"syn_multi_{i + 1:03d}"
        if fam == 0:
            price = rng.choice([60, 80, 100, 120, 160, 200])
            disc = rng.choice([10, 20, 25])
            tax = rng.choice([5, 8, 10])
            ans = round(price * (1.0 - disc / 100.0) * (1.0 + tax / 100.0), 4)
            prompt = (
                f"An item priced at ${price} receives a {disc}% discount, and then a {tax}% tax "
                "is applied to the discounted price. What is the final total in dollars? Reply with only the number."
            )
            diff: DifficultyLevel = "medium"
            tf = "multi_discount_tax_v1"
        elif fam == 1:
            workers1 = rng.choice([4, 5, 6])
            mins1 = rng.choice([6, 8, 10])
            items1 = workers1 * mins1 * rng.randint(2, 5)
            workers2 = workers1 * 2
            items2 = items1 * rng.choice([2, 3])
            rate_per_worker = items1 / (workers1 * mins1)
            ans = round(items2 / (workers2 * rate_per_worker), 4)
            prompt = (
                f"{workers1} identical workers process {items1} queries in {mins1} minutes. "
                f"At the same per-worker rate, how many minutes will {workers2} workers take to process {items2} queries? "
                "Reply with only the number."
            )
            diff = "hard"
            tf = "multi_worker_scaling_v1"
        elif fam == 2:
            s1, t1 = rng.choice([40, 50, 60]), rng.choice([2, 3])
            s2, t2 = rng.choice([70, 80, 90]), rng.choice([1, 2])
            ans = s1 * t1 + s2 * t2
            prompt = (
                f"A courier drives at {s1} km/h for {t1} hours, then increases speed to {s2} km/h for {t2} hours. "
                "What is the total distance traveled in kilometers? Reply with only the number."
            )
            diff = "easy"
            tf = "multi_two_leg_travel_v1"
        elif fam == 3:
            init_stock = rng.randint(40, 90)
            sold_per_day = rng.randint(5, 10)
            days = rng.randint(3, 5)
            restock = rng.randint(15, 45)
            ans = init_stock - (sold_per_day * days) + restock
            prompt = (
                f"A warehouse starts with {init_stock} units, ships {sold_per_day} units per day for {days} days, "
                f"and then receives a restock of {restock} units. How many units are in stock now? Reply with only the integer."
            )
            diff = "easy"
            tf = "multi_inventory_v1"
        elif fam == 4:
            # Two pipes filling together with varied integer/pair multipliers
            k = rng.randint(1, 5)
            a_base, b_base = rng.choice([(4, 4), (6, 3), (10, 15), (12, 6), (12, 4), (8, 8)])
            a, b = a_base * k, b_base * k
            ans = round(1.0 / (1.0 / a + 1.0 / b), 4)
            prompt = (
                f"Pump A fills a reservoir in {a} hours and Pump B fills it in {b} hours. "
                "Working together, how many hours do they take to fill the reservoir? Reply with only the number."
            )
            diff = "hard"
            tf = "multi_pipe_rate_v1"
        else:
            batches = rng.randint(3, 8)
            per_batch = rng.randint(12, 30)
            failed = rng.randint(2, 10)
            ms_each = rng.choice([50, 100, 150, 200])
            ans = ((batches * per_batch) - failed) * ms_each
            prompt = (
                f"An evaluation executes {batches} batches of {per_batch} requests each. "
                f"{failed} requests fail and are excluded; each successful request takes {ms_each} ms. "
                "What is the total compute time in milliseconds across successful requests? Reply with only the integer."
            )
            diff = "medium"
            tf = "multi_batch_compute_v1"

        samples.append(
            _make_synth_sample(
                sid, dataset_version, "multi_step_problem_solving", tf,
                prompt, ans, "numeric", diff, "multistep_formula_rule_v1",
                64, tf, {"tolerance": 1e-4},
            )
        )
    return samples


def generate_code_understanding_samples(
    count: int, dataset_version: str, rng: random.Random
) -> list[DatasetSample]:
    """Generate deterministic code_understanding (safe output prediction) samples across 8 families."""
    samples: list[DatasetSample] = []
    for i in range(count):
        fam = i % 8
        sid = f"syn_code_{i + 1:03d}"
        if fam == 0:
            nums = [rng.randint(1, 9) for _ in range(5)]
            k = rng.choice([2, 3, 4])
            ans = sum(x for x in nums if x % 2 == 0) + k
            code = f"nums = {nums}\ntotal = sum(x for x in nums if x % 2 == 0) + {k}\nprint(total)"
            eval_m: EvaluationMethod = "numeric"
            diff: DifficultyLevel = "easy"
            tf = "code_filter_sum_v1"
        elif fam == 1:
            word = rng.choice([
                "RouteMind", "Inference", "Quantized", "Telemetry", "Allocator",
                "Benchmark", "Scheduler", "Validator", "Checkpoint", "Execution",
                "Architecture", "Throughput", "Orchestrator", "Optimization", "Deterministic",
            ]) + str(rng.randint(1, 9))
            ch = rng.choice(["e", "i", "o", "a", "t", "n", "r"])
            ans = word.lower().count(ch)
            code = f's = "{word}"\nprint(s.lower().count("{ch}"))'
            eval_m = "numeric"
            diff = "easy"
            tf = "code_str_count_v1"
        elif fam == 2:
            vals = [rng.randint(2, 15) for _ in range(6)]
            start, stop = rng.choice([(1, 4), (0, 3), (2, 5)])
            ans = sum(vals[start:stop])
            code = f"arr = {vals}\nprint(sum(arr[{start}:{stop}]))"
            eval_m = "numeric"
            diff = "easy"
            tf = "code_slice_sum_v1"
        elif fam == 3:
            pairs = [("a", rng.randint(1, 5)), ("b", rng.randint(6, 12)), ("c", rng.randint(2, 8))]
            d = dict(pairs)
            key = rng.choice(["b", "d"])
            default = rng.randint(10, 20)
            ans = d.get(key, default)
            code = f'd = {d}\nprint(d.get("{key}", {default}))'
            eval_m = "numeric"
            diff = "medium"
            tf = "code_dict_get_v1"
        elif fam == 4:
            n = rng.randint(4, 14)
            a, b = 0, 1
            for _ in range(n):
                a, b = b, a + b
            ans = a
            fn_name = rng.choice(["fib", "fibonacci", "seq_fib"])
            code = (
                f"def {fn_name}(n):\n"
                "    a, b = 0, 1\n"
                "    for _ in range(n):\n"
                "        a, b = b, a + b\n"
                "    return a\n"
                f"print({fn_name}({n}))"
            )
            eval_m = "numeric"
            diff = "medium"
            tf = "code_fib_loop_v1"
        elif fam == 5:
            x, y = rng.randint(3, 12), rng.randint(2, 9)
            thresh = rng.randint(5, 10)
            ans = (x * 2 if x > thresh else x + 3) + y
            code = (
                f"x, y = {x}, {y}\n"
                f"res = (x * 2 if x > {thresh} else x + 3) + y\n"
                "print(res)"
            )
            eval_m = "numeric"
            diff = "medium"
            tf = "code_ternary_v1"
        elif fam == 6:
            p1, p2, p3 = rng.sample(["alpha", "beta", "gamma", "cpu", "ram", "vram", "warm", "cold", "eval", "fast", "safe", "core"], 3)
            text = f"{p1}-{p2}-{p3}"
            ans = "-".join(reversed(text.split("-")))
            code = f's = "{text}"\nprint("-".join(reversed(s.split("-"))))'
            eval_m = "normalized_exact_match"
            diff = "hard"
            tf = "code_split_rev_v1"
        else:
            nums = sorted(rng.sample(range(1, 30), 5))
            target = rng.choice([nums[1], nums[3], 99])
            lo, hi, steps = 0, len(nums) - 1, 0
            found = -1
            while lo <= hi:
                steps += 1
                mid = (lo + hi) // 2
                if nums[mid] == target:
                    found = mid
                    break
                if nums[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
            ans = found
            code = (
                "def bsearch(arr, target):\n"
                "    lo, hi = 0, len(arr) - 1\n"
                "    while lo <= hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] == target:\n"
                "            return mid\n"
                "        elif arr[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid - 1\n"
                "    return -1\n"
                f"print(bsearch({nums}, {target}))"
            )
            eval_m = "numeric"
            diff = "hard"
            tf = "code_bsearch_trace_v1"

        prompt = (
            "What exact output does the following Python code print? "
            "Reply with only the exact printed value.\n"
            f"```python\n{code}\n```"
        )
        ver_spec = {"tolerance": 1e-6} if eval_m == "numeric" else {}
        samples.append(
            _make_synth_sample(
                sid, dataset_version, "code_understanding", tf,
                prompt, ans, eval_m, diff,
                "code_trace_complexity_rule_v1", 48, tf, ver_spec,
            )
        )
    return samples


def generate_all_synthetic_samples(
    dataset_version: str,
    seed: int = 20261209,
) -> list[DatasetSample]:
    """Generate deterministic, verified synthetic samples across 8 categories."""
    rng = random.Random(seed)
    all_samples: list[DatasetSample] = []
    all_samples.extend(generate_arithmetic_samples(45, dataset_version, rng))
    all_samples.extend(generate_logical_samples(55, dataset_version, rng))
    all_samples.extend(generate_classification_samples(105, dataset_version, rng))
    all_samples.extend(generate_extraction_samples(105, dataset_version, rng))
    all_samples.extend(generate_json_samples(105, dataset_version, rng))
    all_samples.extend(generate_constraint_samples(105, dataset_version, rng))
    all_samples.extend(generate_multistep_samples(55, dataset_version, rng))
    all_samples.extend(generate_code_understanding_samples(105, dataset_version, rng))
    return all_samples
