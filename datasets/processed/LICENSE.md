# Processed Corpus License Notice (`datasets/processed/`)

Files in this directory (`corpus.jsonl`, `train.jsonl`, `validation.jsonl`, `test.jsonl`, `model_performance.jsonl`, `routing_targets.jsonl`, `dataset_manifest.json`) incorporate modified/filtered text excerpts from:

1. **`rajpurkar/squad`** (`validation@7b6d24c440`, Rajpurkar et al., *SQuAD: 100,000+ Questions for Machine Comprehension of Text*, EMNLP 2016) — **CC-BY-SA-4.0** (https://creativecommons.org/licenses/by-sa/4.0/)
2. **`stanfordnlp/snli`** (`validation@cdb5c3d5ee`, Bowman et al., *A large annotated corpus for learning natural language inference*, EMNLP 2015) — **CC-BY-SA-4.0** (https://creativecommons.org/licenses/by-sa/4.0/)
3. **`openai/gsm8k`** (`test@740312add8`) — **MIT**
4. **`tau/commonsense_qa`** (`validation@94630fe30d`) — **MIT**
5. **RouteMind deterministic synthetic generator (`gen_v2.0.0`)** — **MIT**

Because modified extracts from `rajpurkar/squad` and `stanfordnlp/snli` are distributed in this directory, this compiled `datasets/processed/*.jsonl` dataset collection is shared under **CC-BY-SA-4.0** with full upstream attribution above. All original RouteMind code and synthetic benchmarks (`datasets/benchmarks/`) remain licensed under the repository MIT License (`../../LICENSE`).
