"""Ungated public dataset loaders with provenance caching for RouteMind Phase 2."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from backend.datasets.schema import DatasetSample
from backend.evaluation.dataset import DifficultyLevel

logger = logging.getLogger(__name__)

PUBLIC_DATASET_SPECS: dict[str, dict[str, str]] = {
    "openai/gsm8k": {
        "config": "main",
        "split": "test",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/openai/gsm8k",
        "sha": "740312add8",
    },
    "stanfordnlp/snli": {
        "config": "plain_text",
        "split": "validation",
        "license": "CC-BY-SA-4.0",
        "url": "https://huggingface.co/datasets/stanfordnlp/snli",
        "sha": "cdb5c3d5ee",
    },
    "rajpurkar/squad": {
        "config": "plain_text",
        "split": "validation",
        "license": "CC-BY-SA-4.0",
        "url": "https://huggingface.co/datasets/rajpurkar/squad",
        "sha": "7b6d24c440",
    },
    "tau/commonsense_qa": {
        "config": "default",
        "split": "validation",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/tau/commonsense_qa",
        "sha": "94630fe30d",
    },
}

_GSM8K_FINAL_RE = re.compile(r"####\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*$")
_GSM8K_STEP_RE = re.compile(r"<<.*?>>")


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def fetch_or_load_raw_rows(
    dataset_name: str,
    raw_dir: Path,
    target_rows: int,
    refresh: bool = False,
    timeout_s: float = 20.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch rows from Hugging Face Datasets Server (ungated) or load cached JSONL."""
    spec = PUBLIC_DATASET_SPECS[dataset_name]
    slug = dataset_name.replace("/", "__")
    cache_path = raw_dir / f"{slug}_{spec['split']}.jsonl"
    meta_path = raw_dir / f"{slug}_{spec['split']}.meta.json"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and meta_path.exists() and not refresh:
        rows: list[dict[str, Any]] = []
        with cache_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        if len(rows) >= target_rows:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return rows[:target_rows], meta

    rows = []
    # For large datasets like SQuAD, sample across strided offsets so multiple articles/contexts appear
    batch_size = 100
    stride = 300 if dataset_name == "rajpurkar/squad" else 100
    offset = 0
    with httpx.Client(timeout=timeout_s) as client:
        while len(rows) < target_rows:
            length = min(batch_size, target_rows - len(rows))
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset={dataset_name}&config={spec['config']}"
                f"&split={spec['split']}&offset={offset}&length={length}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("rows", [])
            if not batch:
                break
            for item in batch:
                rows.append({"row_idx": item.get("row_idx"), "row": item.get("row", {})})
            offset += stride
            if len(batch) < length:
                break

    with cache_path.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "dataset": dataset_name,
        "config": spec["config"],
        "split": spec["split"],
        "license": spec["license"],
        "url": spec["url"],
        "sha": spec["sha"],
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": len(rows),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return rows[:target_rows], meta


def _gsm8k_difficulty(answer_text: str) -> DifficultyLevel:
    steps = len(_GSM8K_STEP_RE.findall(answer_text))
    if steps <= 2:
        return "easy"
    if steps <= 4:
        return "medium"
    return "hard"


def build_gsm8k_samples(
    raw_dir: Path,
    dataset_version: str,
    arithmetic_count: int = 60,
    multistep_count: int = 50,
    refresh: bool = False,
) -> tuple[list[DatasetSample], dict[str, Any]]:
    """Build arithmetic_reasoning and multi_step_problem_solving samples from GSM8K."""
    needed = arithmetic_count + multistep_count + 20
    rows, meta = fetch_or_load_raw_rows("openai/gsm8k", raw_dir, needed, refresh=refresh)
    spec = PUBLIC_DATASET_SPECS["openai/gsm8k"]

    samples: list[DatasetSample] = []
    arith_taken = 0
    multi_taken = 0

    for entry in rows:
        row_idx = entry.get("row_idx")
        row = entry.get("row") or {}
        question = str(row.get("question", "")).strip()
        answer_raw = str(row.get("answer", "")).strip()
        match = _GSM8K_FINAL_RE.search(answer_raw)
        if not question or not match:
            continue
        num_str = match.group(1).replace(",", "")
        try:
            ref_val: int | float = int(num_str) if "." not in num_str else float(num_str)
        except ValueError:
            continue

        if arith_taken < arithmetic_count:
            cat = "arithmetic_reasoning"
            subcat = "gsm8k_word_math"
            arith_taken += 1
            sample_id = f"gsm8k_arith_{arith_taken:03d}"
            max_toks = 128
        elif multi_taken < multistep_count:
            cat = "multi_step_problem_solving"
            subcat = "gsm8k_multistep"
            multi_taken += 1
            sample_id = f"gsm8k_multi_{multi_taken:03d}"
            max_toks = 128
        else:
            break

        prompt = f"{question}\nReply with only the final number."
        diff = _gsm8k_difficulty(answer_raw)
        samples.append(
            DatasetSample(
                sample_id=sample_id,
                dataset_version=dataset_version,
                source="openai/gsm8k",
                source_version=f"{spec['split']}@{spec['sha']}",
                source_license=spec["license"],
                source_sample_id=f"gsm8k:{spec['split']}:{row_idx}",
                task_category=cat,
                task_subcategory=subcat,
                prompt=prompt,
                reference_answer=ref_val,
                evaluation_method="numeric",
                difficulty_annotation=diff,
                difficulty_annotation_method="gsm8k_step_count_rule_v1",
                prompt_length=len(prompt),
                maximum_output_tokens=max_toks,
                template_family_id=f"gsm8k_{row_idx}",
                duplicate_group_id=f"gsm8k_dg_{row_idx}",
                split="unassigned",
                metadata={"verification_spec": {"tolerance": 1e-4}},
            )
        )
    return samples, meta


def build_snli_samples(
    raw_dir: Path,
    dataset_version: str,
    count: int = 100,
    refresh: bool = False,
) -> tuple[list[DatasetSample], dict[str, Any]]:
    """Build natural_language_inference samples from SNLI validation split."""
    rows, meta = fetch_or_load_raw_rows("stanfordnlp/snli", raw_dir, count + 60, refresh=refresh)
    spec = PUBLIC_DATASET_SPECS["stanfordnlp/snli"]
    label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}

    samples: list[DatasetSample] = []
    for entry in rows:
        if len(samples) >= count:
            break
        row_idx = entry.get("row_idx")
        row = entry.get("row") or {}
        label_idx = row.get("label")
        if label_idx not in label_map:
            continue
        premise = str(row.get("premise", "")).strip()
        hypothesis = str(row.get("hypothesis", "")).strip()
        if not premise or not hypothesis:
            continue

        prompt = (
            "Determine the natural language inference relation between the premise and "
            "hypothesis. Reply with only one label: 'entailment', 'neutral', or 'contradiction'.\n"
            f"Premise: {premise}\n"
            f"Hypothesis: {hypothesis}"
        )
        total_len = len(premise) + len(hypothesis)
        diff: DifficultyLevel = "easy" if total_len < 120 else ("medium" if total_len < 200 else "hard")
        prem_hash = _short_hash(premise.lower())
        samples.append(
            DatasetSample(
                sample_id=f"snli_nli_{len(samples) + 1:03d}",
                dataset_version=dataset_version,
                source="stanfordnlp/snli",
                source_version=f"{spec['split']}@{spec['sha']}",
                source_license=spec["license"],
                source_sample_id=f"snli:{spec['split']}:{row_idx}",
                task_category="natural_language_inference",
                task_subcategory="snli_3class",
                prompt=prompt,
                reference_answer=label_map[label_idx],
                evaluation_method="classification",
                difficulty_annotation=diff,
                difficulty_annotation_method="snli_length_rule_v1",
                prompt_length=len(prompt),
                maximum_output_tokens=64,
                template_family_id=f"snli_prem_{prem_hash}",
                duplicate_group_id=f"snli_dg_{row_idx}",
                split="unassigned",
                metadata={
                    "verification_spec": {
                        "allowed_labels": ["entailment", "neutral", "contradiction"]
                    }
                },
            )
        )
    return samples, meta


def build_squad_samples(
    raw_dir: Path,
    dataset_version: str,
    count: int = 100,
    refresh: bool = False,
) -> tuple[list[DatasetSample], dict[str, Any]]:
    """Build reading_comprehension samples across diverse SQuAD validation contexts."""
    rows, meta = fetch_or_load_raw_rows("rajpurkar/squad", raw_dir, count * 8, refresh=refresh)
    spec = PUBLIC_DATASET_SPECS["rajpurkar/squad"]

    samples: list[DatasetSample] = []
    per_context_counts: dict[str, int] = {}
    for entry in rows:
        if len(samples) >= count:
            break
        row = entry.get("row") or {}
        src_id = str(row.get("id", entry.get("row_idx")))
        context = str(row.get("context", "")).strip()
        question = str(row.get("question", "")).strip()
        answers_obj = row.get("answers") or {}
        ans_texts = [str(a).strip() for a in (answers_obj.get("text") or []) if str(a).strip()]
        if not context or not question or not ans_texts:
            continue
        if len(context) > 950:
            continue
        primary_ans = ans_texts[0]
        if len(primary_ans) > 45:
            continue
        ctx_hash = _short_hash(context)
        if per_context_counts.get(ctx_hash, 0) >= 3:
            continue
        per_context_counts[ctx_hash] = per_context_counts.get(ctx_hash, 0) + 1

        prompt = (
            "Answer the question using only a short phrase from the context. "
            "Reply with only the answer phrase.\n"
            f"Context: {context}\n"
            f"Question: {question}"
        )
        diff: DifficultyLevel = (
            "easy" if len(context) < 450 else ("medium" if len(context) < 700 else "hard")
        )
        unique_acceptable = sorted(set(ans_texts))
        samples.append(
            DatasetSample(
                sample_id=f"squad_rc_{len(samples) + 1:03d}",
                dataset_version=dataset_version,
                source="rajpurkar/squad",
                source_version=f"{spec['split']}@{spec['sha']}",
                source_license=spec["license"],
                source_sample_id=f"squad:{spec['split']}:{src_id}",
                task_category="reading_comprehension",
                task_subcategory="extractive_qa",
                prompt=prompt,
                reference_answer=primary_ans,
                evaluation_method="normalized_exact_match",
                difficulty_annotation=diff,
                difficulty_annotation_method="squad_context_length_rule_v1",
                prompt_length=len(prompt),
                maximum_output_tokens=64,
                template_family_id=f"squad_ctx_{ctx_hash}",
                duplicate_group_id=f"squad_dg_{src_id}",
                split="unassigned",
                metadata={
                    "verification_spec": {"acceptable_answers": unique_acceptable},
                    "title": row.get("title"),
                },
            )
        )
    return samples, meta


def build_commonsenseqa_samples(
    raw_dir: Path,
    dataset_version: str,
    count: int = 50,
    refresh: bool = False,
) -> tuple[list[DatasetSample], dict[str, Any]]:
    """Build logical_reasoning (commonsense QA) samples from tau/commonsense_qa."""
    rows, meta = fetch_or_load_raw_rows("tau/commonsense_qa", raw_dir, count + 20, refresh=refresh)
    spec = PUBLIC_DATASET_SPECS["tau/commonsense_qa"]

    samples: list[DatasetSample] = []
    for entry in rows:
        if len(samples) >= count:
            break
        row = entry.get("row") or {}
        src_id = str(row.get("id", entry.get("row_idx")))
        question = str(row.get("question", "")).strip()
        concept = str(row.get("question_concept", "general")).strip().lower()
        answer_key = str(row.get("answerKey", "")).strip().upper()
        choices = row.get("choices") or {}
        labels = [str(l).strip().upper() for l in (choices.get("label") or [])]
        texts = [str(t).strip() for t in (choices.get("text") or [])]
        if not question or answer_key not in {"A", "B", "C", "D", "E"} or len(labels) != len(texts):
            continue

        choice_lines = "\n".join(f"{lbl}) {txt}" for lbl, txt in zip(labels, texts))
        prompt = (
            "Choose the best option (A, B, C, D, or E). Reply with only the single letter.\n"
            f"Question: {question}\n"
            f"{choice_lines}"
        )
        diff: DifficultyLevel = "easy" if len(question) < 85 else ("medium" if len(question) < 130 else "hard")
        samples.append(
            DatasetSample(
                sample_id=f"csqa_logic_{len(samples) + 1:03d}",
                dataset_version=dataset_version,
                source="tau/commonsense_qa",
                source_version=f"{spec['split']}@{spec['sha']}",
                source_license=spec["license"],
                source_sample_id=f"commonsense_qa:{spec['split']}:{src_id}",
                task_category="logical_reasoning",
                task_subcategory="commonsense_qa",
                prompt=prompt,
                reference_answer=answer_key,
                evaluation_method="classification",
                difficulty_annotation=diff,
                difficulty_annotation_method="csqa_question_length_rule_v1",
                prompt_length=len(prompt),
                maximum_output_tokens=32,
                template_family_id=f"csqa_concept_{_short_hash(concept)}",
                duplicate_group_id=f"csqa_dg_{src_id}",
                split="unassigned",
                metadata={
                    "verification_spec": {"allowed_labels": ["A", "B", "C", "D", "E"]},
                    "question_concept": concept,
                },
            )
        )
    return samples, meta


def load_all_public_samples(
    raw_dir: Path,
    dataset_version: str,
    refresh: bool = False,
) -> tuple[list[DatasetSample], list[dict[str, Any]]]:
    """Load verified public subsets across GSM8K, SNLI, SQuAD, and CommonsenseQA."""
    all_samples: list[DatasetSample] = []
    metas: list[dict[str, Any]] = []

    for builder in (
        lambda: build_gsm8k_samples(raw_dir, dataset_version, 60, 50, refresh=refresh),
        lambda: build_snli_samples(raw_dir, dataset_version, 100, refresh=refresh),
        lambda: build_squad_samples(raw_dir, dataset_version, 100, refresh=refresh),
        lambda: build_commonsenseqa_samples(raw_dir, dataset_version, 50, refresh=refresh),
    ):
        try:
            s_list, meta = builder()
            all_samples.extend(s_list)
            metas.append(meta)
        except Exception as exc:
            logger.warning("Public dataset builder failed: %s", exc)

    return all_samples, metas
