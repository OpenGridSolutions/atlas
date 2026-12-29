# Sidecar models: one small model next to the loaded one (PLAN)

Status: steps 1 to 4 are built (2026-12-28); what was measured on the GPU
is in §8. Decisions of 2026-12-28 are marked **decided**.

## 1. Goal

One node holds one model (docs/design/cluster-master.md §2). During the day
the client needs Qwen4 together with OCR, embeddings or reranking, and
switching the whole node back and forth costs more than it gives.

**Decided:**

- A main model can be switched in **with sidecars** or **without**. Without,
  nothing else may run next to it and it has its whole context window.
- With sidecars, ONE sidecar at a time can be switched in next to it through
  the model switch endpoint. The main model stays loaded.
- Sidecars for Qwen4: `datalab-to/chandra-ocr-2`, `Qwen/Qwen3-Embedding-8B`,
  `Qwen/Qwen3-Reranker-8B` (not the VL variants) and `openai/whisper-large-v3`.
- Nothing is loaded without a request for it. A sidecar is unloaded when the
  client switches in another sidecar, or when a main model is switched in.
- `MODEL.toml` says which models can be sidecars and which main models
  allow them (§6).
- On a cluster every node does the same.

## 2. What stands in the way today

Read in the code, 2026-12-28. One process, one CUDA context, and many places
that assume one generating model:

| # | What | Where | Effect with two models |
|---|---|---|---|
| A | One default CUDA stream for every backend handle; decode graphs are captured on it | `spark-runtime/src/cuda_backend.rs`, `model/trait_impl/decode_a.rs` | The sidecar's kernels are recorded into the other model's decode graph |
| B | One process-wide allocation tracker; an unload frees everything recorded | `cuda_backend/alloc_tracker.rs`, `scheduler/hotswap_ctl.rs` | A switch of the main model frees buffers of the sidecar |
| C | Sampling settings are process globals: CJK mask, loop watchdog and its parameters, hard-stop tokens, token masks | `scheduler/helpers.rs`, `scheduler/cjk_mask.rs`, set in `serve_phases/tokenizer_runtime.rs` | The model loaded last sets them for both. Qwen4 masks CJK and runs the loop watchdog, Chandra must do neither |
| D | One shared cuBLASLt workspace, used asynchronously on the caller's stream (production sets `ATLAS_CUBLAS_GEMM=1`) | `spark-runtime/src/cublaslt.rs` | Two streams computing at once race on it |
| E | KV statistics, scheduler load and "last step" time are single globals | `spark-runtime/src/kv_stats.rs`, `scheduler/mod.rs` | Wrong growth reserve, wrong admission estimate, and the stall detector (which ends the process) sees the wrong scheduler |
| F | One active NVMe tier, one spill directory that is wiped at start | `kv_tier.rs`, `spark-runtime/src/kv_spill.rs` | The sidecar writes into, or wipes, the main model's store |
| G | Handlers know one runtime: tokenizer, window, request channel, "is this model loaded" | `main_modules/app_state.rs`, `api/lazy_swap.rs`, `api/ocr.rs`, `ocr/pipeline.rs`, `api/convert/*` | `/v1/ocr` cannot reach a second model and is refused with 409 |
| H | A switch waits for all work and refuses new work, OCR included | `switch.rs`, `main_modules/middleware.rs` | To settle: what a switch of the main model does with the sidecar (§5) |
| I | The KV pool is a fixed set of allocations sized at load | `spark-runtime/src/kv_cache/paged_impl.rs`, `spark-model/src/factory/kv_budget.rs` | No memory for a second model unless it is taken out of the pool |
| J | One CUDA context | – | A device fault in one model ends both. Inherent; accepted |

The embedding sidecar (`main_modules/text_sidecar.rs`, off in production)
already runs a second model in the process, but it only prefills, shares the
default stream and is never unloaded. It is the pattern for building a
second model, not for running one.

## 3. Memory: a reserve chosen with the mode

The KV pool is a fixed set of allocations sized when the model is loaded.
The mode is chosen at that moment too, so the two fit:

- **Without sidecars:** the pool as today, the whole window.
- **With sidecars:** the pool is sized smaller by a reserve for the largest
  sidecar the model allows. The reserve is ordinary free device memory; a
  sidecar is loaded into it and frees it again when it goes.

Changing the mode means loading the main model again (8 to 25 s measured
for Qwen4). Switching sidecars within the mode does not touch it.

Estimated reserve: Chandra needs 10 GB weights plus KV pool, buffers and
state pools, 16 to 18 GB; the 8B embedding and reranker models have a
14 GB payload each. With sidecars Qwen4 has about 3.5 M tokens of KV
instead of 4.7 M, four sessions of up to about 870 k tokens. The reserve is
measured per sidecar in step 3 and written into its `MODEL.toml`.

An earlier draft lent the tail of the pool to the sidecar while the main
model kept running. With a mode chosen at load it is not needed: more code
in the KV pool, and a loan that can be refused while a session holds the
tail. **Decided:** loading the main model again on a mode change is
accepted.

## 4. Steps

Each step is one PR, leaves production behaviour unchanged until step 3, and
has its own check on the GPU.

1. **Per-scheduler state instead of globals (C, E, F).** Sampling settings
   move into the parameters the scheduler already rebinds on a switch; KV
   statistics, load and step time are kept per scheduler; the NVMe tier and
   the spill directory are passed in. Check: all tests; on the GPU the
   existing checks (`concurrent_repeat_check`, `concurrent_join_check`,
   OCR bench) give the same results as before; CJK mask and watchdog still
   act for Qwen4.
2. **A second model that cannot disturb the first (A, B, D).** Private
   stream, allocations owned by the sidecar for the life of its thread, a
   workspace per stream for cuBLASLt. Check: the embedding sidecar path as a
   test bed — an embedding model resident next to Qwen4, both under load,
   answers identical to each alone.
3. **Sidecar runtime (G).** A second `scheduler::run` for a sidecar model
   with its own request channel, tokenizer, window and readiness. `/v1/ocr`
   and `/convert` go to Chandra when it is the sidecar, `/v1/embeddings`
   and `/v1/rerank` to theirs. The mode and its reserve (§3). Check: each
   of the three sidecars next to a Qwen4 load, answers of both identical to
   each alone; throughput of each alone and together, measured; the
   reserve each needs, measured.
4. **Switching, reporting, cluster (H).** §5; mode and sidecar in
   `/health`, `/internal/state`, `/v1/models`, `/cluster/state`; the master
   persists mode and sidecar, switches them on every node and does not
   route a sidecar's requests to a node without it. Check: the switch
   scenarios of §5 on both nodes.
5. **Documentation and client contract.** `docs/MODELS_AND_ENDPOINTS.md`,
   `docs/design/cluster-master.md`, `docs/design/memory-model.md`,
   `Settings.md`.

Steps 1 and 2 are the larger part of the work and are worth having on their
own: they remove the process globals that already make the embedding sidecar
unsafe.

## 5. Switching

All through `POST /admin/models/switch` on the master, for all nodes.

| Request | Loaded before | Result |
|---|---|---|
| `{"model": "<main>", "sidecars": true}` | anything | main model in sidecar mode, no sidecar yet (the same model in the same mode is not reloaded; a sidecar next to it is unloaded) |
| `{"model": "<main>"}` | anything | main model alone; a sidecar that was in is unloaded |
| `{"model": "<sidecar>"}` | main in sidecar mode that allows it | the sidecar next to the main model; another sidecar is unloaded first; the main model is not touched |
| `{"model": "<sidecar>"}` | main without sidecar mode, or one that does not allow it | the model becomes the MAIN model, as today (Chandra alone at full speed) |
| `{"model": "<sidecar>", "role": "main"}` | main in sidecar mode | the model becomes the main model without first leaving the mode (**decided**) |

- A switch waits for the work it affects: a sidecar switch for the
  requests of the sidecar that goes out only — the main model keeps serving
  through it — a main switch for everything.
- Two kinds of sidecar follow the same rule. OCR, embedding and rerank
  models get a scheduler of their own (`main_modules/gen_sidecar.rs`);
  Whisper lives in its slot (`api/audio.rs`) and is loaded next to the main
  model instead of in its place.
- A request for a model that is neither the main model nor the loaded
  sidecar gets 409 `model_not_loaded`, as today.
- Mode and sidecar are part of the desired state the master persists and
  restores after a restart.

## 6. Declaration

```toml
# main model (qwen4-35b-a3b/MODEL.toml)
[serving]
sidecars = ["datalab-to/chandra-ocr-2", "Qwen/Qwen3-Embedding-8B", "Qwen/Qwen3-Reranker-8B"]

# sidecar (chandra-ocr-2/MODEL.toml)
[serving.sidecar]
sessions = 2        # what it runs with as a sidecar
reserve_gib = 22    # measured in step 3
```

A model without `sidecars` allows none; a model without `[serving.sidecar]`
cannot be one. The main model's reserve is the largest `reserve_gib` of its
list. `build_serving.rs` rejects unknown keys, so the parser, the generated
table and its test change with it; a listed sidecar without a
`[serving.sidecar]` section fails the build.

## 7. Risks

- **Silent corruption from shared GPU state** (A, B, D). The mechanisms to
  avoid it exist; what is missed shows as wrong output, not as an error.
  Hence step 2 with its own check before any generating sidecar runs.
- **One model's settings acting on the other** (C). Many readers in the
  decode path change in step 1.
- **Throughput.** Both models share one GPU. What OCR costs Qwen4 and the
  reverse is not known and is measured in step 3.
- **One context, one fate** (J).

## 8. What is built, and how it is checked

| Step | Code | Check |
|---|---|---|
| 1 | `scheduler/sampling_state.rs`, `SchedulerVitals`, `SchedulerRole`, `kv_tier::bind_scheduler`, `kv_stats::Unreported` | unit tests; on the GPU `tests/concurrent_repeat_check.py`, `tests/concurrent_join_check.py`, CJK probe |
| 2 | sidecar stream, `SidecarAllocs` for the life of the thread, cuBLASLt workspace per stream | `tests/sidecar_isolation_check.py` |
| 3 | `main_modules/gen_sidecar.rs`, `api/sidecar_switch.rs`, `AppState::serving_for`, `[serving].sidecars` / `[serving.sidecar]` | `tests/sidecar_switch_check.py` |
| 4 | `cluster/desired.rs` (`Target`), `Master::switch_cluster_sidecar`, `monitor::next_step`, restore at boot | unit tests against local HTTP workers (`cluster/master_tests.rs`) |

`tests/sidecar_switch_check.py` loads every sidecar model alone for a
reference, then next to the main model: alone, under a main-model load,
and checks the refusals and that no memory stays behind.

On a cluster a request for the sidecar's model goes to any node that
serves the main model. A node that has not caught up with the sidecar yet
answers 409 `model_not_loaded`, and the master passes that on; the
monitor brings the sidecar in on its next round.
