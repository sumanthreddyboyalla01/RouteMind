# RouteMind — Technical Interview Preparation Guide (30 Deep-Dive Q&A)

1. **Why is model routing needed for local LLMs?**  
   Running large quantized models (`4B+`, e.g., `qwen3.5:4b`) on `16 GB` CPU laptops hit `98.4%` system RAM and `34.2s` latency in Phase 1, while always running tiny models (`0.5B`) dropped objective accuracy to `10.0%` on `routemind_final_v7_eval`. Routing dynamically matches query complexity and host headroom to candidate models.

2. **Why aren't smaller parameter models always faster end-to-end?**  
   In Phase 3 corpus profiling (`n=1,017`), `qwen2.5:0.5b` averaged `2,059.8 ms` vs `1,052.2 ms` for `qwen2.5:1.5b` even at higher tokens/sec (`50.4` vs `33.9 tok/s`), because weak instruction-following caused verbose generations hitting `max_output_tokens` caps cleanly solved only when formatting constraints or retries guide output length.

3. **How does the candidate-conditioned neural network architecture work?**  
   Rather than fixed-class classification (`output = argmax(model)`), `MultiTaskRouter` encodes `[query_features || hardware_features || candidate_features]` (`424`-d) for *each* candidate `m_j` independently. Adding a new candidate doesn't change the output head dimensions; it only feeds a new candidate feature vector.

4. **Why train a multi-task neural router instead of only classification?**  
   Quality alone ignores CPU reality. Jointly training shared representations (`424 → 64`) for correctness probability, `log(latency_ms)`, and `private_ram_mb` enables utility scoring (`P(correct) - α·lat - β·ram`) and feasibility pruning before inference starts.

5. **What does the quality head actually predict, and what is the common misconception?**  
   On frozen Phase 3 held-out tests (`150` queries / `300` rows), `ROC-AUC = 0.7851` and accuracy `71.0%` measure **whether candidate `(query, model)` will pass evaluation**—not the model's general chat accuracy across arbitrary queries.

6. **Why regress `log(latency_ms)` instead of raw milliseconds?**  
   Inference latency is heavily right-skewed (`340 ms` median vs `21s` tail timeouts). Minimizing Huber loss on `log(latency_ms)` balances relative error cleanly across orders of magnitude (`149.3 ms` test MedAE) instead of overfitting rare outliers.

7. **How is memory predicted, and why private bytes instead of RSS?**  
   Shared DLLs and Ollama child threads cause naive RSS sums to double-count shared pages. RouteMind measures **process-tree private working set (`private_mb`)** across Ollama server + runner descendants (`133.48 MB` MAE in v1).

8. **Why were masked losses required during multi-task training?**  
   Timed-out, refused, or malformed runs can produce missing correctness or incomplete telemetry. Loss masking ensures absent latency/memory/correctness targets contribute `0` gradient rather than corrupting regression heads with artificial zeros.

9. **How was the `2,034`-observation training dataset constructed?**  
   `routemind_v2.0.0` paired `1,017` unique queries across `10` categories (`GSM8K`, `CommonsenseQA`, `SQuAD`, `SNLI`, + deterministic synthetic problems) against real local Ollama executions (`qwen2.5:0.5b` & `1.5b`, counterbalanced warm/cold telemetry).

10. **How did you prevent training-test and prompt-template data leakage?**  
    Performed normalized deduplication, 6-gram Jaccard near-duplicate clustering, and **grouped splitting by `template_family_id` & `duplicate_group_id`** so near-identical variants stay in one split; verified `0` overlaps with Phase 1 `dev_v1` and Phase 7 `routemind_final_v7`, and fit all scaling/priors strictly on `train`.

11. **How does probability calibration work, and did temperature scaling help?**  
    Post-hoc scalar temperature scaling (`T`) optimizes validation NLL (`calibration.json`). Empirically on Phase 3 held-out data, temperature scaling slightly worsened ECE compared to raw validation-checkpointed logits—preserved transparently in `router/v1` without cherry-picking.

12. **How do you compare routing strategies using a 3D Pareto frontier?**  
    Policy `A` dominates `B` only if `A` is better-or-equal on accuracy (max), mean latency (min), and mean private RAM (min), and strictly better on at least one. Phase 7 (`n=99`) retained `always_0.5b`, `small_first_same_retry`, `switching_aware_v2`, `neural_residency_fallback`, and `always_1.5b` on the non-dominated frontier while exposing `resident_first` and `query_length_heuristic` as dominated.

13. **Why did naive switching fail in Phase 4, and how does `switching_aware_v2` fix it?**  
    Unloading `0.5B` and loading `1.5B` takes `2.7–3.7s` on CPU—far longer than running `0.5B` directly. Early `switching_aware` collapsed to `1.5B` on Query 1 because `+0.15` predicted prob beat utility switching penalties. `switching_aware_v2` adds RAM (`<6 GB`) and probability-margin gates (`p_05b >= 0.55` or `Δp < 0.08/0.14`), keeping `87/99` queries on `0.5B` (`-45.3%` RAM vs `1.5B`).

14. **How does hardware-aware scheduling prevent thrashing?**  
    `HardwareStateManager` caches psutil + Ollama residency snapshots with `2.0s` TTL (`295.45 ms` uncached overhead) and forces fresh verification before loading a new model, coordinated cleanly with `ModelResidencyManager` hysteresis and switching locks.

15. **What is `ResourceGuard` and why is it non-overridable from the UI?**  
    `ResourceGuard` enforces hard OS safety limits (`min_available_ram_mb >= 2048`, `max_ram_percent <= 90%`, `critical_ram_percent = 95%`), refusing model loads (`qwen3.5:4b` policy-blocked `HTTP 403`) and aborting runaway batches safely. Endpoints reject any attempt to weaken these invariants via Settings.

16. **How do queueing and backpressure work in single-worker mode?**  
    Because running parallel LLM workers on a 10-core CPU degrades everyone's latency via cache/memory contention, `ResourceAwareScheduler` enforces a bounded queue (`workers=1`, FIFO fairness) with explicit queue-wait telemetry (`4` concurrent requests waited avg `134.36 ms`, `0` failures).

17. **Why enforce a single monotonic `RequestDeadline` across retries?**  
    Resetting timeouts between queue wait, load, Attempt 1, and Attempt 2 causes unbounded tail latency. Every internal stage checks `deadline.remaining_seconds()` from `time.monotonic()` captured at HTTP ingress.

18. **Why offer both Verified-Buffered and Interactive SSE streaming?**  
    Interactive SSE yields raw `generation.token` events immediately (`TTFT ~45ms`), whereas Verified-Buffered SSE holds final delivery until `VerificationEngine` and `FallbackController` validate/recover formatting cleanly—preventing half-streamed wrong answers from reaching callers before verification.

19. **How is request cancellation implemented cleanly?**  
    HTTP disconnects or `POST /inference/cancel/{request_id}` trigger `AbortController` / cooperative cancellation flags inside `InferenceOrchestrator`, cancelling active Ollama streams and cleanly releasing scheduler/residency locks in `finally` blocks (tested under Playwright & `TestClient`).

20. **What can `VerificationEngine` verify deterministically—and what can't it verify?**  
    It deterministically checks safe AST arithmetic (`eval` forbidden), JSON syntax/schema/required fields, prose-aware entity source-grounding (`routemind_verif_v2`), static Python AST syntax (no host execution!), classification label membership, and constraint ordering. Open-world factual claims explicitly return `UNCERTAIN`/`UNSUPPORTED`.

21. **How are recovery budgets bounded (`FallbackController`)?**  
    Hard limits (`max_attempts=2`, `max_model_transitions <= 1` or `0` in `small_first_same_retry`) plus remaining deadline time prevent retry loops; failed HTTP/runtime errors never trigger wasteful retries, and `SmallFirstSameRetry` delivered `+8/0` recoveries with zero switching tax.

22. **Why keep semantic response caching DISABLED by default despite `0/64` false reuse?**  
    Even after adding 16 adversarial trap classes (numbers, dates, negation, units, currency, deictic ambiguity), binomial 95% Wilson CI over `n=64` traps allows up to **`5.66%`** false reuse probability on unseen paraphrases—too risky for silent default cache hits.

23. **How are exact response cache keys designed for correctness and multi-tenant isolation?**  
    Canonical SHA-256 over normalized query, context fingerprint, `model_id`, `model_digest`, `max_tokens`, `num_ctx`, `temperature`, `seed`, `policy_name`, `router_artifact_version`, `VERIFICATION_VERSION`, and `namespace`. Only `VERIFIED` non-private answers are admitted (`persist_response_content=False` by default).

24. **How does RouteMind protect local privacy and localhost browser security?**  
    Telemetry hashes queries/responses by default (redacted exports), binds strictly to `127.0.0.1`, blocks DNS-rebinding `Host` headers (`403`), blocks cross-origin/`Origin: null` state-changing requests (`403`), strips dynamic path traversal, and disables `allow_pickle` on runtime NumPy loading.

25. **Why distinguish raw p-values from Holm-Bonferroni adjusted p-values in Phase 7?**  
    Comparing 7 strategies creates multiple-testing false-positive risk. `neural_residency_fallback` vs `always_0.5b` (`+18.9 pp`) remained confirmative (`p_raw = 7.6e-5`, `p_holm = 0.000305`), whereas `switching_aware_v2` vs `0.5b` (`p_raw = 0.0391`) rose to `p_holm = 0.1172` and must be reported strictly as exploratory.

26. **Explain the Phase 7 non-inferiority result for `neural_residency_fallback` vs `switching_aware_v2`.**  
    Pre-registered margin was `Δ ≥ −5.0 pp` vs `always_1.5b`. For `switching_aware_v2` (`CI = [-31.11, -11.11] pp`), the entire interval sits below `-5.0 pp`, establishing loss beyond margin. For `neural_residency_fallback` (`CI = [-17.78, -2.22] pp`), non-inferiority is *not established* (`-17.78 < -5.0`), yet loss strictly worse than `-5.0 pp` across the full CI is not conclusively proven either (`-2.22 > -5.0`).

27. **Why compare against static `always_0.5b`, `always_1.5b`, `resident_first`, and `query_length_heuristic`?**  
    Without strong static baselines, routers look artificially helpful. Testing against `always_1.5b` caught H3's failure honestly, while beating `query_length_heuristic` (`28.9%` vs `15.6%` at comparable switches `17` vs `18`) validated neural signal over naive length rules.

28. **Why did static `1.5B` beat adaptive policies on the hardest final benchmark (`38.9%`)?**  
    On dense multi-step reasoning and trace comprehension (`routemind_final_v7_eval`), `qwen2.5:0.5b` hit a hard capability floor (`10.0%`). Verification retries can fix syntax/formatting slips (`+8/0`), not absent reasoning circuits—leaving static `1.5B` dominant when accuracy is the sole objective.

29. **Why run `Uvicorn` with `--workers 1`, and how did you handle Windows OS blocks cleanly?**  
    Multiple Python workers spawn duplicate orchestrators and schedulers that thrash one shared CPU Ollama runner. Single-worker + async executor ensures serialized CPU scheduling (`50/50` requests ok). Under Windows Application Control (`regex._regex.pyd` & native `rollup`), `@rollup/wasm-node` and custom `_DirectTorchMiniLM` preserved security untouched.

30. **What architectural changes are needed for GPU serving and multi-user public deployment? *(Not yet implemented)***  
    Multi-GPU deployment requires VRAM KV-cache fragmentation tracking (`nvidia-ml-py`/`pynvml`), continuous-batching backends (`vLLM` / `SGLang`) where multiple weights stay resident across GPUs (`0` switching tax), plus TLS termination, JWT/OAuth RBAC, per-tenant cache/rate quotas, and container sandboxing before any untrusted code execution or external exposure.
