# PERF-1 Results — data-pipeline measurement & optimization (Serie-1 v2)

Work package: measure the Serie-1 v2 input/training pipeline, fix the proven
bottleneck with a compact array/memmap cache, and validate it with exact
parity + benchmarks. Plan (Andreas): `SERIE1_PERFORMANCE_PLAN.md`. Context:
`SERIE1_RESULTS.md`, `SERIE1_RENDERING_FEASIBILITY.md`. Ran 2026-12-28/29 on
the Nobara PC (RX 7900 XTX, ROCm) + the Hermes server.

## TL;DR

- The warm input path was dominated by per-row `torch.tensor(<110k-int tuple>)`
  **batch assembly (~84%)** plus per-row **pickle read (~16%)**; GPU compute
  was trivial (~0.2 ms/batch forward).
- A compact **array/memmap cache** (uint8 RGB CHW images + little-endian
  float64 numeric/targets, read-only memmap) removes BOTH per-row costs with
  **EXACT batch-parity** to the legacy path (bit-for-bit).
- Measured: warm input-path **~634–643× faster**; full-cohort array caches
  built for both arms (24 688 rows each, ~2.74 GB/arm).
- End-to-end (Schritt 3, **CPU** context): derived whole-epoch speedup
  **~2.16×**, because once the input is ~free the (CPU) compute dominates. On
  the GPU the balance differs — see Interpretation.
- Model **quality is unchanged** (parity ⇒ identical predictions/MSE); the
  reported validation_mse difference is a 2-epoch underfit artifact.
- **Separate semantic package (Schritt 1, §5):** the EMA numeric dense input is
  now ACTUALLY train-only z-scored (the spec field
  `normalization="train-only-zscore"` was always declared but never applied). A
  NEW semantic version — NOT comparable to the raw-EMA Serie-1.
- **Follow-up 1E–1H (§6):** measurement fixed + the array path wired into the
  existing trainer + a normalized cache rebuilt; the bounded real-GPU training
  probe (1G) RAN but GATED at Stage 1 (parity is noise-level vs the exact-0.0 bar
  + a GPU-evidence gap). 1H deliberately NOT started; decision pending.

## 1. Measurement (PERF-1A/B) — where the time went

Bounded probe on the RX 7900 XTX (sample 128, batch 32):

- **warm:** `batch_assembly` ~84 %, `cache_read_deserialize` ~16 %, forward
  ~0 %. Projected input ~108 s/epoch.
- **cold (render-once):** `rasterize_png_encode` ~46 % + `causal_window`
  ~46 %. Amortized via the render cache (not the per-epoch cost).
- **compute-only:** GPU forward ~0.2 ms/batch ⇒ GPU compute trivial; the
  pipeline (not the GPU) is the bottleneck.
- **Cohort discrepancy CONFIRMED:** `results.json` stores RAW split counts
  (18528 train) but the fit consumed the ELIGIBLE subset after `min_history=50`
  (recount 18496 train + 6192 val = 24688; Δ_train −32). Reported, **not
  repaired** (artifacts frozen).
- **Probe follow-up (not fixed here):** the GPU-evidence gate requires
  `gpu_measurement=="measured"` for cuda runs but the tooling never collects
  it ⇒ cuda runs seal as `failed` despite valid data. A PERF-1A/B tooling
  refinement, deliberately left out of this throughput package.

## 2. Optimization (PERF-1C) — compact array/memmap cache

Additive module `src/market_trader/v2_array_cache.py`:
`build_array_cache` / `open_array_cache` (read-only) / `ArrayCache.read_batch`
+ `batch_tensors`. uint8 `[N,C,H,W]` images, little-endian float64
numeric+targets, read-only memmap, full-identity manifest (sha256 over the
whole body — a changed INNER candle ⇒ different identity), atomic publish
(manifest last; abort ⇒ directory empty), zero-byte memmap avoided for
dim=0, payloads **REGENERATED via the verified `v2_row_input`** (historical
pickles never adopted).

Verification (independent, Parent-Agent): 32 + 16 tests exit 0; **EXACT**
batch-parity vs `cnn_v2_training._batch_tensors` AND
`performance_probe.build_batch` over 3 arm specs (candles / candles+ema50 /
multi-EMA), partial chunk, order-sensitive (duplicates/reorder), whole-cohort
— `torch.equal` + raw bytes + `float.hex()`. **Purely additive** (`git diff`
on cnn_v2_training / image_pixels_v2 / numeric_input / chart_images_v2 /
serie1_ablation empty); regression 214 passed / 4 skipped. No semantic change
(/255 scaling, float32, float64 preserved).

## 3. Benchmarks

### Input-path A/B (sample 128, device cpu)
legacy 0.698 s vs array 0.0011 s per pass ⇒ **~643×**; self-validating parity
EXACT. Array build (one-time render) ≈ legacy render-once cost (no added cost).

### Full-cohort array-cache build (Schritt 2, Nobara PC)

| arm | rows | build | size | identity |
|---|---|---|---|---|
| candles | 24 688 | 2889 s (~48 min) | 2.736 GB | `sha256:b30722a2a982…` |
| candles+ema50 | 24 688 | 3229 s (~54 min) | 2.737 GB | `sha256:4ec13fc45646…` |

Both manifests `complete`; `min_history=50`; regenerated via `v2_row_input`.

### Whole-epoch A/B (Schritt 3, candles+ema50, device cpu, 2 epochs)
- Measured input pass: legacy 148.373 s → array 0.234 s = **634.5×**.
- Real bounded legacy fit+eval: 275.32 s/epoch (CPU); derived compute/epoch
  126.95 s.
- Derived array whole-epoch: 127.18 s ⇒ **~2.16× end-to-end** (CPU context).
  Basis: proven exact batch-parity ⇒ identical compute;
  `array_epoch = measured array input + measured compute` (PROJECTED from
  measured pieces; no separate array trainer was run).
- validation_mse 4.28e-6 vs zero-return baseline 1.92e-6 (2-epoch underfit; a
  PERFORMANCE result, not model quality).

## 4. Interpretation (honest)

- The **INPUT path is ~600× faster** (measured, parity-exact). That is the
  validated win.
- The **end-to-end speedup is context-dependent.** Schritt 3 ran on CPU, where
  compute (~127 s/epoch) dominates once the input is ~free ⇒ only ~2.16×. On
  the **GPU** (the real sweep environment) compute is far cheaper (~0.2
  ms/batch forward), so removing the input bottleneck should yield a much
  larger whole-run speedup — but that GPU-context whole-epoch A/B was **not**
  measured here (Schritt 3 used device=cpu). Treat the GPU-context number as
  a projection, not a measurement.
- **Model quality is unchanged:** exact batch-parity means identical inputs ⇒
  identical predictions/MSE. The array cache is a pure throughput optimization;
  it does not alter the research question, the targets, or the model.
- The 2-epoch validation_mse (4.28e-6 > baseline) merely reflects underfitting
  at 2 epochs — unrelated to the optimization.

## 5. Semantic correction (Schritt 1, 2026-12-29) — EMA numeric is now ACTUALLY train-only z-scored

The v2 spec has declared `normalization="train-only-zscore"` since Phase 1 (it
is part of every arm's `input_signature`), but NO module ever applied it — the
model consumed RAW price-scale EMA values (~tens of thousands). Schritt 1 makes
the behavior match the declaration. This is a deliberate SEPARATE semantic
package (Andreas-approved, "neue Version/Nachweise"), kept out of the throughput
work above.

**What changed (surgical).** New `fit_numeric_zscore(candles, train_rows,
periods, *, spec)` + frozen `NumericZScoreStats` in `cnn_v2_training.py`: per
EMA period, mean and **population std (ddof=0)** are fitted in float64
(`math.fsum`, deterministic) over the **ELIGIBLE TRAIN rows ONLY** and applied
with those same TRAIN stats to EVERY row's numeric (train AND validation) at
packaging time — so validation rows can never influence the stats (**no leakage
by construction**). Applied at `V2Cache.row` egress + the array-cache rebuild;
the RAW producers (`numeric_input.ema_features`, `_ema_vector`, `v2_row_input`)
stay raw by contract. Fails closed: train std == 0, empty eligible-train set, or
any declared normalization mode other than `"train-only-zscore"` raise instead of
dividing by zero / silently passing raw values. The EMA-free arm
(`numeric_input_dim == 0`) is untouched (never fits). Images (/255), targets
(raw forward returns), eligibility, splits, loss/lr/seeds/batch/order/horizon are
unchanged. On-disk render caches keep RAW entries, so pre-correction caches stay
readable and normalize deterministically on read.

**Verification (independent, Parent-Agent).** Scope confined to
`cnn_v2_training.py`, `v2_array_cache.py`, `test_v2_array_cache.py` (+ new
`tests/test_v2_numeric_zscore.py`, `tests/fixtures/frozen_boundary_sha256.json`);
frozen v1 modules + Serie-1 artifacts absent from the diff. In-scope suites:
**159 passed / 5 skipped, exit 0**. RED-first honored. Frozen boundary enforced
by a sha256 baseline + permanent canary tests (all 10 Serie-1 cohort artifacts
byte-identical before/after). Array-cache payloads proven bit-identical to the
legacy `V2Cache.row` egress (`float.hex`) + stats recorded in the manifest
provenance. Re-specced test: `test_v2_array_cache::test_multi_ema_numeric_payload_exact`
(now expects the normalized payload, still bit-exact). Two full-suite failures
(`test_experiment_jobs::test_bounded_owner_stops_hung…`,
`test_ap93_worker::test_fixed_controller…`) are **pre-existing/flaky and
unrelated** (control modules Schritt 1 does not touch; they reproduce on the
clean tree per a git-stash baseline check).

**Comparability & artifacts (important).**

- This is a **NEW SEMANTIC VERSION** of the v2 numeric input. Corrected runs are
  **NOT comparable** to the completed raw-EMA Serie-1 results.
- Previously built **array caches holding raw-EMA numerics are STALE** w.r.t.
  training semantics and would need rebuilding — a separate commissioned step.
  (Pickle **render** caches store raw entries and normalize on read, so they
  remain valid.)
- Deviation noted: `performance_probe.ReadOnlyRenderCache` still serves the
  historical RAW pickle entries un-normalized (it measures warm-render-cache
  read latency — a completed measurement tool, not a training input path); left
  untouched deliberately. A follow-up decision may be wanted if the probe is
  reused for training-relevant measurement.

## 6. PERF-1E/1F/1G — measurement fix, trainer wiring, bounded real-training probe (2026-12-29)

Andreas' follow-up plan (`SERIE1_PERFORMANCE_PLAN.md`, stages 1E–1H), executed
with the Parent-Agent defining/reviewing and a Qwen sub-agent implementing; every
package independently verified (tests re-run with real exit codes, diff reviewed,
frozen boundary checked). Graphify refreshed after each code change.

### PERF-1E — measurement-tool fixes (code + synthetic tests)
`performance_probe.py` / `serie1_performance_probe.py` /
`serie1_whole_epoch_ab.py`: monotonic CPU timing; REAL CUDA events + boundary
sync for GPU spans (warmup synced before measuring; no per-row syncs); inference
under `no_grad` marked not-a-training-step; genuine GPU-proof collection so
`completed` is reachable WITH evidence yet fail-closed WITHOUT it (missing proof
⇒ `failed` + non-zero exit; fabricated/mocked blobs rejected); setup costs
reported separately; a bounded `fit_numeric_zscore` profiler that DISCARDS its
diagnostic stats (never training stats) + emits a STOP verdict on untenable
extrapolation. Verified: targeted suites exit 0 (128 passed); CLI refuses cuda on
a CPU host (exit 2, no fallback); `cnn_v2_training` untouched by E.

### PERF-1F — array path wired into the EXISTING trainer (code + tests)
`_batch_tensors(..., backend=)` single entry point threaded through fit / epochal
validation / final evaluation / report; runner switch
`SERIE1_INPUT_BACKEND=legacy|array` (default `legacy`) +
`SERIE1_ARRAY_CACHE_ROOT`; missing/stale cache ⇒ `SystemExit`, NO silent fallback
or auto-build. Cache trust verified NON-CIRCULARLY (eligibility/splits/order
re-derived from SOURCE + z-score stats RE-FIT over eligible TRAIN rows, compared
bit-exactly — never echoing the manifest). Old raw-EMA manifests REJECTED
technically via a new manifest field `numeric_semantic_version` (even when payload
checksums reseal cleanly). Both backends share identical corrected semantics;
batch parity bit-exact (`torch.equal` + raw bytes; real dual-backend fit →
bit-identical weights). Frozen v1 untouched; F suite 21 passed / exit 0.

### Normalized cache rebuild (supersedes the stale raw-EMA caches)
Fresh z-scored array cache for `candles+ema50` rebuilt under the corrected
semantics: 24 688 rows, ~2.74 GB, identity `sha256:f6c6d3e35ac6e12c2…`, manifest
`numeric_semantic_version=v2-numeric-train-zscore-2026-12`, provenance
`train-only-zscore / population_std_ddof0 / eligible-train-only`. Built into a NEW
root (`array-caches-zscore/`); the earlier raw-EMA caches are left untouched (and
are now rejected as stale by 1F). Only the `candles+ema50` arm was rebuilt; the
`candles` arm still holds only the stale raw-EMA cache.

### PERF-1G — bounded real-training probe: RAN on GPU, GATED at Stage 1 (exit 3)
Additive harness `perf1g_probe.py` / `serie1_perf1g_probe.py` (26 tests, exit 0):
staged (Stage 1 = one real fwd+bwd+opt step per backend, then ≤4 + a short
validation pass), caps enforced fail-closed, identical initial state across both
backends via the trainer's OWN seeded construction (`CnnV2Model(spec, seed)` +
fresh Adam + MSELoss) with RNG restored before each compared measurement. Run on
the RX 7900 XTX (torch 2.9.1+rocm6.3, device=cuda), arm `candles+ema50`, seed 0,
batch 32, caps wall≤900 s / RSS≤4 GiB / VRAM≤4 GiB / output≤256 MiB, parity
tolerance default **0.0 (exact)**.

- **Setup + trust PASSED (strong):** array-cache trust verified NON-CIRCULARLY —
  24 688 rows, splits 18 496 train / 6 192 valid / 0 excluded, semantic version
  correct, normalization stats **bit-exact vs an independent re-fit**, row order
  (24 688 positions) + spec/source identities checked; legacy construction ok.
  Setup total ~174 s, dominated by the full-cohort stats re-fit (~153 s ≈ 2.5 min)
  — consistent with PERF-1E's caveat that real (longer) histories cost more than
  the ~6 s synthetic estimate.
- **STOPPED at the Stage-1 gate (`status: failed`, exit 3)** for two reasons:
  1. **legacy↔array parity is NOT bit-exact on GPU.** Deltas are tiny — images
     batch max-abs-error ~**5.96e-8** (= one float32 ulp at 1.0), weight-delta
     max-abs-error up to ~**6.8e-7**. This is **float-rounding / GPU level, not a
     semantic divergence** (PERF-1C/1F were bit-exact on CPU; the likely cause is
     build-time-baked vs read-time-applied normalization, and/or ROCm kernel
     non-determinism). But the gate tolerance was **exact 0.0**, so it fired.
  2. **GPU evidence was not collected** (`gpu_evidence.collected=false`) — the
     seal requires genuine collected evidence for `completed` on a cuda request.

**Interpretation & next step (decision pending with Andreas — LATER SUPERSEDED by
the G-R addendum below: the cause was proven to be a `/255` conversion-ORDER/device
difference and fixed minimally, NOT „noise", and NO tolerance was loosened).** The exact-0.0
parity bar — inherited from CPU bit-exactness — is too strict for a GPU
cross-path comparison; the observed deltas are noise. Before a clean G rerun:
(a) isolate GPU non-determinism vs an assembly/normalization-order difference via
a same-backend self-parity check; (b) resolve the harness's GPU-evidence
collection; (c) fix a JUSTIFIED parity tolerance appropriate for GPU (e.g. ~1e-5
absolute — catches any real divergence ≫ while allowing float noise) decided
BEFORE the rerun. The tolerance was **not** silently loosened, and **PERF-1H was
deliberately NOT started** (G did not pass its gate). Report saved privately:
`var/market-trader/experiments/perf1g-probe-20261229T152732Z/perf1g_probe.json`.

### G-R addendum (Reparatur vor Wiederholung) — 29. Dezember 2026

Andreas' Nachtrag `SERIE1_PERFORMANCE_PLAN.md` § „PERF-1G-R" verlangt Reparatur
vor Wiederholung und untersagt zwei Dinge: das Abhaken der kleinen Abweichungen
als „harmloses GPU-Rauschen" UND ein pauschales Toleranz-Lockern (kein `1e-5`)
bzw. einen H-Start, um das Gate zu umgehen. Die o.a. Hypothese („Deltas sind
Rauschen; Toleranz auf ~1e-5") wurde **nicht** übernommen. Stattdessen:

- **G-R1 — Harness gehärtet** (`perf1g_probe.py`, `serie1_perf1g_probe.py`):
  beide Stage-1-Records + der Paritätsvergleich werden jetzt VOR der
  Gate-Entscheidung serialisiert; `_run_stage1` gibt Probleme zurück statt vor der
  Rückgabe zu werfen; echte GPU-Belege werden nach Stufe 1 aus den **ausgeführten**
  Records gesammelt (nicht erst nach Stufe 2 / nicht aus einem unbenutzten Modell);
  Paritätsfehler / erreichte Stufen / Beleg-Erfassungsstatus werden separiert
  gemeldet. Das frühere `collected=false` war damit eine **Ablauf-/Reporting-Folge**
  des frühen Abbruchs — **kein** unabhängiger Hardware-/Sammlungsdefekt. Suite grün
  (Kern 39 passed; Toleranz bleibt exakt 0.0; Gates/Caps unverändert).
- **G-R2 — Ursache auf echtem GPU bewiesen** (Diagnosen-Runner, Bericht
  `var/market-trader/experiments/perf1g-r2-diagnose-20261229T201830Z/`): die drei
  `/255`-Konvertierungs-Reihenfolgen getrennt gemessen — **Legacy rechnet auf dem
  Gerät** (Image-Hash `fec5ea5b`), das **frühere Array tat float32+/255 auf der CPU
  vor dem Transfer** (`df982833`); **Geräte-Div ist bit-identisch zu Legacy**
  (pairwise 0.0); nur `cpu-div-then-transfer` weicht um **genau 5.96e-8 (1 float-ULP)**
  ab. Jeder Modus intern deterministisch, **beide Backends voll selbst-wiederholbar**
  ⇒ **weder ROCm-Nondeterminismus noch ein EMA-/Skalierungsfehler**; Numerics/Targets
  waren bereits bit-identisch.
- **G-R3 — minimaler, bewiesener Fix** (`v2_array_cache.py`,
  `ArrayCache.batch_tensors`): der Nicht-CPU-Zweig transferred jetzt **roh-uint8
  zuerst aufs Gerät und rechnet dann float32+/255 auf dem Gerät** (die
  bit-identische Reihenfolge wie Legacy); per-Batch-Transfers bleiben. Cache-Bytes /
  Numerics / Targets / Skalierung / Dtype / Trainer unverändert; **Toleranz bleibt
  exakt 0.0**. Verifiziert: Suiten exit 0 + echter GPU-Mikronachweis auf der XTX
  (`test_cuda_batch_images_bit_identical_to_legacy` PASSED; Fail-Closed-Negativtests
  lösen die Gates weiter aus).
- **G-R4 — begrenzte Wiederholung** (Bericht
  `var/market-trader/experiments/perf1g-r4-rerun-20261229T205541Z/`; der alte
  Fehlschlag-Bericht `…152732Z` blieb unangetastet): **Stufe-1-Parität BESTAND auf
  echtem cuda EXAKT** — alle Batch-Tensor- **und** Gewichts-Fehler **0.0**, Toleranz
  0.0, beide Backends ausgeführt, **echte GPU-Belege gesammelt**. Danach stoppte
  der Probe fail-closed an einem **Projektions-Gate** (lineares Hochrechnen eines
  Einzelschritts auf eine **volle** Train-Epoche): **Legacy ≈ 2361,8 s (> 900 s
  Wall-Budget)** → Stopp vor Stufe 2/Seal. **Weder Cap erhöht noch das Gate umgebogen.**

**Entscheid (Andreas, Option a):** Stufe-1-exakte-Parität + echte GPU-Belege +
saubere Schritte beider Backends erfüllen den Validierungszweck von PERF-1G → **G
im Kern validiert**; dokumentiert + Pause. **PERF-1H bleibt gesperrt** bis zu einer
expliziten Budget-/Scope-Freigabe. Hinweis für ein späteres H/Budget: eine volle
Legacy-Epoche proiectiert auf diesem Setup auf **~39 Min** (Realwert aus dem
Projektions-Gate — **keine** Durchsatz-Aussage des begrenzten Probes). Der PC wurde
nach der Dokumentation wieder **abgeschaltet** (kein Idle).

### G-S addendum (Scope-Gate + vollständiger Mehrschritt-Nachweis) — 30. Dezember 2026

Andreas' Nachtrag `SERIE1_PERFORMANCE_PLAN.md` § „PERF-1G-S" (Vorrang vor den
älteren Folgen; G-R nicht erneut implementieren). Ziel: das über-skoperte
Projektions-Gate geradelegen + den Mehrschritt-/Validierungsnachweis vollständig
erbringen — VOR H.

- **G-S1 — Projektions-Gate auf den tatsächlichen Probeumfang begrenzt**
  (`perf1g_probe.py`): Das Gate rechnet nicht mehr einen Schritt auf eine VOLLE
  Epoche gegen das kurze Budget (der R4-Über-scope-Stopp: ~2361,8 s > 900 s bei
  exakter Parität). Stattdessen bewertet die neue
  `evaluate_outstanding_scope_feasibility()` die **ausstehende begrenzte
  Restarbeit** (beide Backends × tatsächlich verbleibende feste Train-Batches ≤4
  + kurze Validierung mit Teilbatch + Warmup + Abschluss-Schätzung + Reserve)
  gegen das **verbleibende** Budget (abzüglich bereits verstrichener Setup-Zeit,
  einmal abgezogen; keine Doppelzahlung von CPU-Setup- und GPU-Span-Zeiten). Die
  Volle-Epoche-Zahl bleibt nur als klar gekennzeichnetes **Non-Abort-Diagnostic**
  erhalten (eigene H-Budget-Perspektive). Harte Supervisor-Caps + Paritäts-/
  Geräte-/Trust-Gates + Toleranz **unverändert**; keine stillen Budget-Erhöhungen
  / Retries. Unabhängig verifiziert: Scope auf Probe-Dateien, frozen Module
  leerer Diff, Suite 48 passed / exit 0 (RED/GREEN inkl. R4-Replay). 
- **G-S2 — Mehrschritt-/Validierungsnachweis VOLLSTÄNDIG** (Bericht
  `var/market-trader/experiments/perf1g-gs2-20261230T115847Z/`; der R4-Abbruch
  `…205541Z` blieb unverändert erhalten, nicht umetikettiert): Der Lauf erreichte
  **`completed`, Exit 0** (`stages_reached: setup→stage1→stage2→completed`).
  - Stage-1-Parität weiterhin **exakt** (overall max-abs-error 0.0, Toleranz 0.0). 
  - Scope-Gate ließ durch: Restarbeit **69,4 s**, Slack **485,8 s**,
    `stage2_allowed=true`. 
  - **Stage 2 tatsächlich ausgeführt:** je Backend **4 aufeinanderfolgende
    Updates** (Batch 32) + kurze Validierung **127 Zeilen** mit echtem Teilbatch
    (Chunks [32,32,32,31]). **Beide Backends erzeugen bit-identische Gewichte:**
    gleicher `initial_state_checksum` UND **gleicher
    `final_weight_delta_checksum b2604cd2…`**; identische Losses pro Schritt;
    `validation_mse` beider Backends **0.05368582…**, `validation_mse_abs_diff`
    **0.0**, weight-delta **0.0**. 
  - **Echte GPU-Belege** gesammelt; Ressourcen **innerhalb der Caps** (Peak-RSS
    1974 < 4096 MiB, GPU-Peak 671 < 4096 MiB, Lauf ~6 Min < 900 s). 
  - Timing-Kontext (uncached Legacy-Pfad wie im G-Harness): Legacy input-assembly
    ~3,9 s/Schritt vs Array ~0,0005 s/Schritt; Validierung Legacy 17,9 s vs Array
    0,016 s. Das bestätigt die Input-Beschleunigung; die ~39-Min-Zahl bleibt aber
    eine Extrapolation des **uncached** Pfads (G-S3 klärt die Warm-Referenz für H). 

**Damit ist PERF-1G VOLLSTÄNDIG validiert** (nicht mehr nur „im Kern"): Stage-1-
exakte Parität **und** der Mehrschritt-/Validierungsnachweis mit bit-identischen
Updates auf echtem GPU. Nächster Schritt vor H: **G-S3** (faire Warm-Legacy-vs-
Warm-Array-Referenz) → daraus das H-Budget zur Freigabe. 

### G-S3 (Warm-Referenz für H) — bestanden; PERF-1G-S komplett — 30. Dezember 2026

Der kleine echte **Cache-Adapter-Check** auf cuda (`--cache-adapter-check
--cache-state warm --legacy-render-cache …/render-cache/candles+ema50`, bounded
kleine Auswahl inkl. Teilbatch, **keine** volle Epoche/H, `is_full_epoch_or_h:
false`) wurde nach unabhängiger Verifikation **+** einem gezielten Bugfix
**bestanden** (Exit 0):

- **Umweg (transparent):** Der erste Lauf brach mit Exit 1 ab — Root-Cause war ein
  reiner **Seal-Bug** (`KeyError: 'torch_cuda_available'` in
  `seal_adapter_check_report`; dem Adapter-Check-Bericht fehlte der von der
  Seal-Lesion gelesene Schlüssel). **Weder** Cache-Coverage **noch** GPU-
  Nondeterminismus — der Check-Körper lief, nur das Versiegeln crashte. Behoben
  (Report-`environment` vollständig + defensive `.get()`-Sealung, die bei
  fehlendem Flag **weiterhin fail-closed** bleibt) + RED/GREEN-Regressionstest;
  Suite 69 passed / exit 0. Danach neu gefahren → `completed`. Bericht privat:
  `var/market-trader/experiments/perf1g-s3-adapter-rerun/`.
- **Warm-Legacy nutzt den geprüften Render-Cache:** `hits 291 · misses 0 ·
  renders 0 · writes 0`, `builds_cache: false` — keine stillen Re-Renders /
  Fallbacks / Auto-Builds. RAW-Pickle-Einträge **genau einmal** mit den
  source-fitted eligible-TRAIN-Stats normalisiert (Double-Norm-Detektor aktiv,
  nicht geflaggt). 
- **Warm-Legacy ↔ Warm-Array = bit-identische Inputs** auf GPU (images/numerics/
  targets einzeln bit-identisch, inkl. echter Teil-Batch-Validierung); Array über
  verifizierte Memmap-Cache + **nicht-zirkuläre** Trust (Stats bit-exakt vs Refit,
  Semantic-Version ok, 24688 Reihenfolgen verifiziert). Echte GPU-Belege;
  Ressourcen in Caps (Peak-RSS 1680 < 4096 MiB). 

**Damit ist PERF-1G-S komplett** (G-S1 Scope-Gate-Fix + G-S2 vollständiger
Mehrschritt-Nachweis + G-S3 faire Warm-Referenz). **Offene Lücke fürs H-Budget:**
verifiziert sind die warmen **Inputs**, aber eine **warme Trainings-Schritt-Zeit**
liegt noch nicht vor (der Adapter-Check prüft Inputs, keine Trainingsschritte;
G-S2 maß Legacy *uncached* ~3,9 s/Schritt). Vor H entweder ein kleiner warmer
Trainings-Kalibrierungs-Probe ODER ein konservatives Budget mit eingebauter
Kalibrierung — dann explizite Freigabe. 

### PERF-1H — echtes GPU-Epochen-Ausbau: Implementierung + `calibrate-only`-Befund — 30. Dezember 2026

Der maßgebliche H-Vertrag ist [PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md)
(H1 echter Runner über den vorhandenen `fit_v2_model`+`v2_evaluate`; H2 fixe
Kalibrierung + Budgetgate; H3 Bericht `market-trader.serie1-perf1h-ab.v1` mit
fixem Paritätsvertrag **Toleranz 0.0**; H4 RED-Tests). Getrennte Freigaben:
Implementierung/Tests einerseits, realer Lauf (Pfade/Hardware/Modus/Caps)
andererseits. 

**Implementierung H1–H4 (Qwen, unabhängig verifiziert):** neue Dateien
`perf1h_ab.py` / `serie1_perf1h_ab.py` / `test_perf1h_ab.py`; an
`cnn_v2_training.py` nur ein additives keyword-only `phase_observer=None`
(`None` ⇒ Pfad behaviourally identisch, bewiesen). Scope/Frozen sauber, Toleranz
exakt 0.0 (kein Lockerungs-Knob), echte Wiederverwendung von
`WarmLegacyRenderCache`/`fit_v2_model`/`v2_evaluate`, `--mode` Pflicht/kein
Auto-Run-on-Import. Eigene Testläufe: `test_perf1h_ab` **37 passed / exit 0** +
Begleitsuiten alle exit 0. Graphify aktualisiert (4676 Nodes; geänderte Dateien
neu indexiert). 

**Realer `calibrate-only`-Lauf auf cuda (Nobara, 30.12.; Caps 1800 s / 4096 RSS /
4096 VRAM / 256 MiB Output; candles+ema50 · Seed 0 · Batch 32 · min_history 50):**
Setup + Cache-Trust non-zirkulär **bit-exakt vs Refit**, Kohorte **bestätigt
18496 Train / 6192 Val** (578 Train-/194 Val-Batches, letzter Val-Chunk 16),
Render-Cache **560 Hits / 0 Misses / 0 Renders / 0 Writes**, Normalisierung
single-pass auditiert. Das **Budgetgate passt locker**: benötigt ~444 s vs
Restbudget ~1467 s (`fits_remaining_budget=true`, `stage_epochs_allowed=true`).
Projektion pro Epoche aus 4 gemessenen warmen Schritten: **Legacy ~228 s vs Array
~28 s (~8×)** — aber **nur Projektion**, keine gemessene volle Epoche, noch kein
Speedup-Faktum. 

**Befund (fail-closed, nicht umgangen):** Der Abschluss stoppte mit **Exit 4**
(`status=failed`, `h_acceptance_passed=false`) — die echte-GPU-Beleg-Auswertung
fand `event_timed_operations=0` („must be ≥ 1"). Root-Cause präzise:
`_collect_gpu_evidence_for_h` zählt `event_timed_operations` **ausschließlich aus
`phase_spans` wirklich ausgeführter Epoche-Records**; `calibrate-only` fährt
bewusst keine Epochen ⇒ Zähler 0 ⇒ das (eigentlich für `paired-epoch` bestimmte)
Evidenz-Siegel verweigert. Die Kalibrierungsschritte nutzten zwar echte
`cuda.Event`+Synchronize, fließen aber nicht in diesen Zähler. Also
**falsch-negativ für den nie-abzunehmenden Modus**; alles Substanzielle bestand.
Code-seitig ist **`paired-epoch` nicht betroffen** (echte Epochen füllen
`phase_spans` ⇒ Evidenz > 0; auf GPU noch nicht empirisch bestätigt). Bericht
privat: `var/market-trader/experiments/perf1h-calibrate/perf1h_ab.json`. 

**Offen (Entscheidung Andreas):** (a) `calibrate-only`-Evidenz-Zähler minimal
fixen (+RED/GREEN-Test; `paired-epoch`-/Paritäts-/Caps-Siegel **unverändert**) +
prüfen, dass der `paired-epoch`-Evidenz-Pfad sound ist → `calibrate-only` neu
sauber → reale Epochen; oder (b) direkt `paired-epoch` (code-seitig vom Defekt
unberührt; explizite Freigabe nötig). Kein Commit/Push ohne separate Freigabe. 

**Fortsetzung — H0-Fix verifiziert + `paired-epoch`-Volllauf abgebrochen — 30. Dezember 2026:**

Der offene Punkt wurde via **Auftrag H0** ([PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md) §H0)
gelöst: modusspezifischer, wahrheitsgemäßer GPU-Nachweis in `perf1h_ab.py`
(die Kalibrier-Mess-Spannen + echten Geräte-Zuordnungen des ausgeführten Modells /
der verwendeten Tensoren werden erfasst, bevor die Wegwerf-Zustände entsorgt werden;
Belege **phase-getrennt** `calibration` / `paired_epoch`; `event_timed_operations`
nur aus tatsächlich abgeschlossenen Event-Spannen, nie aus Konstanten/Anforderung;
Reihenfolge Kalibrier-Beleg → Budgetgate → echte Epochen erzwungen). **Unabhängig
verifiziert:** Scope auf `perf1h_ab.py`+Test (Trainer `cnn_v2_training.py`
**unverändert**, Diff-Stat identisch), Toleranz exakt 0.0 doppelt
regression-gesichert, eigene Testläufe `test_perf1h_ab` **51 passed / exit 0** +
Begleitsuiten alle exit 0; Graphify aktualisiert (4724 Nodes). Es blieben
CPU-/Mock-Tests — der echte positive GPU-Nachweis sollte erst im Live-Lauf kommen. 

Danach fuhr der **real freigegebene `paired-epoch`-Volllauf** auf cuda (identische
Pfade/Recipe/Caps: 1800 s / 4096 MiB RSS / 4096 MiB VRAM / 256 MiB Output). Der
Supervisor stoppte ihn **korrekt fail-closed per SIGKILL (Exit −9)**: der reale
Volllauf riss den **RSS-Cap um ~3 %** (**Peak 4216,6 MiB > Cap 4096,0 MiB**). Kein
Paritäts-/Beleg-/Gate-Defekt — nichts korruptiert, historischen Bericht unberührt;
`collected=false` ist laut Bericht ausdrücklich nur **Abort-Folge, kein GPU-Defekt**.
Aus den Artefakten ist die Peak-**Phase nicht lokalisierbar** (Harness loggt
start/end-only; das Kind wurde vor dem Schreiben von Phasen-Records getötet).
Kontext: `calibrate-only` peakte bei 1946 MiB (4 Schritte); eine Volle Epoche
(578 Train-/194 Val-Batches je Backend + gespeicherte Zustände/Prognosen) bringt
~+2,3 GB Working-Set dazu. Ob das inhärent oder im Harness vermeidbar ist, belegt
erst ein profilierter Lauf. Bericht privat:
`var/market-trader/experiments/perf1h-paired/perf1h_ab.json`. **Noch offen
(Entscheidung Andreas; Cap-Erhöhung nur mit explizitem OK):** (A) RSS-Cap dezent +
dokumentiert anheben (z.B. → 6144 MiB; VRAM-Cap bleibt 4096 — GPU-Peak in G-S2 nur
~671 MiB) für schnellste echte Epochenzeiten; oder (B) speicher-profilitieren und
dann auf ≤ 4096 MiB trimmen / einen begründeten konkreten Cap setzen. 

**Auflösung via Auftrag H-M ([PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md) §H-M) — 30. Dezember 2026:** Die offene (A)/(B)-Frage wurde nicht als pauschale Cap-Erhöhung beantwortet, sondern über **Erst-Instrumentierung, dann evidenzbasierte Entscheidung**. **H-M1–M3 umgesetzt + unabhängig verifiziert:** atomare `progress.json`-Phasenmarker (Phase/Backend/Status, nur erreichte Arbeit, während des Laufs geflusht); ein `DurablePhaseObserver` **komponiert** den bestehenden `PhaseRecorder` (mit `progress_journal=None` bleibt der Pfad byte-identisch); ein Supervisor-**MemoryTelemetrySampler** beobachtet **nur den erfassten eigenen Child-PID** (starttime-Reuse-Schutz) und schreibt sekündlich `VmRSS/VmHWM/RssAnon/RssFile/RssShmem` + Host-`MemAvailable` aus `/proc/<pid>/status` nach `memory.jsonl` (`smaps_rollup` optional; fehlende Felder **`unavailable` statt 0**, Anon nie aus einer RSS-Differenz abgeleitet). Der **Abbruchbericht erhält Teil-Evidenz** (letzter Fortschritt + Speicher-Maxima/letzte beobachtete Phase/Backend) statt sie zu ersetzen; `status=aborted`/Nichtnull-Exit/`h_acceptance_passed=false` bleiben. Der geteilte Supervisor-Helfer `performance_probe.py` bekam **nur ein additives, verhaltensneutrales `observer=None`** (bei `None` identischer Pfad + Rückgabe-Dict; **Cap-/Wall-Enforcement-Logik unverändert**, nur ein entkoppelter `pre_kill`-Snapshot davor). Grenzen eingehalten: Toleranz exakt **0.0**, Trainer/frozen/historische Berichte (`perf1h-calibrate`, `perf1h-paired`) **unangetastet**, **kein Cap erhöht** (kein 6144), kein spekulativer Refactor. Eigene Testläufe (echte Exitcodes): `test_perf1h_ab` **64 passed**, `test_performance_probe` **77 passed / 1 skipped**, `test_perf1g_probe` **69 passed** — alle **exit 0**; Graphify aktualisiert (4812 Nodes). Es bleiben **CPU-/synthetische Tests** — der echte Speicher-/GPU-Nachweis entsteht erst im Live-Lauf. 

**Verfeinerung via Auftrag H-MR ([PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md) §H-MR) — 30. Dezember 2026:** Vor dem echten H-M4-Diagnoselauf wurden **zwei Lücken** der H-M-Telemetrie geschlossen (kein Telemetrie-Neubau; Caps / Toleranz **0.0** / Trainer / frozen unverändert, **kein 6144-Cap**): 
(1) **Kill-Priorität** — `_pre_kill_snapshot` ist im Pflicht-Modus (`observer_required`) ein No-Op, sodass zwischen festgestellter Cap-Verletzung und SIGKILL des eigenen Child-Prozessverbands **keine blockierende Diagnose-Arbeit** (Callback/Lock/Join/`proc`-Read/Flush/fsync) liegt; der Supervisor-Tick prüft `poll_failure()` **nach** den Cap-Prüfungen und setzt `telemetry_failure` nur wenn noch leer → **Cap bleibt primärer Abbruchgrund**, Telemetrie-Fehler nur ergänzend. 
(2) **Pflichttelemetrie auf *Job*-ebene fail-closed** — der Supervisor-Vertrag ist **opt-in** (`observer_required=False` als verhaltensneutraler Default); im Pflicht-Modus wird der **Child-Start verweigert**, wenn Observer/`poll_failure()` fehlen, und ein PID-Bind-/Write-/8-MiB-Teilbudget-Fehler bricht den **eigenen laufenden Job** ab; `run_ab` prüft die Diagnose **nach** Child-Exit **und** nach Finalisierung **vor** dem Erfolgssiegel (`diagnosis_complete=False` kann nie als `completed` versiegelt werden; `failed`/`aborted` + stabiler Nichtnull-Exit + `h_acceptance_passed=false`). `poll_failure()` ist ein Plain-Read ohne I/O/Lock; fehlendes `smaps_rollup`/optionale PSS-Felder bleiben `unavailable` (kein künstlicher Fehler). Der geteilte Helfer `performance_probe.py` blieb additiv/verhaltensneutral (zusätzlicher `telemetry_failure`-Key **nur** im Pflicht-Modus). **Unabhängig verifiziert:** Scope sauber, Kill-Priorität + Tick-Reihenfolge im Code bestätigt, Toleranz exakt 0.0, historische Berichte unangetastet; eigene Testläufe (echte Exitcodes) `test_perf1h_ab` **78 passed**, `test_performance_probe` **77 passed / 1 skipped**, `test_perf1g_probe` **69 passed**, `--k hmr` **14 passed** — alle **exit 0**; Graphify aktualisiert (4864 Nodes). Es bleiben **CPU-/synthetische Tests** (RED gegen den Pre-Fix-Supervisor wurde demonstriert) — der echte GPU-/RAM-Nachweis entsteht erst im H-M4-Lauf. 

**H-M4-Diagnoseversuch AUSGEFÜHRT (genau EIN freigegebener Lauf) — 31. Dezember 2026:** Auf dem Nobara-GPU-Ziel (getestete Basis `4efec87`, sha256-gebunden an den Server-Stand; echtes Gerät AMD Radeon XTX 24,5 GiB; ~27 GB Host-RAM frei; keine konkurrierenden Jobs; alle Pfade verifiziert) lief der instrumentierte `paired-epoch`-Versuch mit unveränderten Caps (1800 s / 4096 RSS / 4096 VRAM / 256 MiB Output; Telemetrie-Teilbudget 8 MiB zählt mit). Ergebnis: **abgebrochen am RSS-Cap** (Enforcement via Supervisor-VmHWM-Poll, unverändert; beobachteter Peak ~4215 MiB > 4096), `status=aborted` / Exit −9 / `h_acceptance_passed=false`, **kein** Speedup/Parität beansprucht; Teil-Evidenz **erhalten**(`abort_diagnostics`verknüpft `completed_phases` + letzte Backend/Phase; `mandatory_telemetry_findings` leer = sauberer Cap-Treffer, kein Telemetrie-Defekt); Output nur ~314 KB (weit unter Budget); Kohorte bestätigt 18496/6192. Bericht privat: `var/market-trader/experiments/perf1h-hm4diag/`. 

**Wie weit kam der Lauf?** `progress.json`: Setup (Source+Cohort, Legacy-Warmcache-Stats, Array-Cache-Trust-Crossbind) + **beide Kalibrierungen** + `budget_gate_1` + **eine VOLLE LEGACY-Epoche**(train/validation/checkpoint_restore/final_validation/`epoch:legacy`)+ **Array-Train-Epoche fertig** — der Kill fiel beim **Start von Array-`validation_epoch`**(letzter Marker seq 26). 

**Entscheidende Speicher-Attributierung (`memory.jsonl`, 687 Samples):** Beim höchsten Sample (4039,5 MiB, intervall-gebunden; der echte Enforcement-Peak ~4215 liegt zwischen Samples) ist die Aufteilung **anon ≈ 1159 MiB — über den gesamten Lauf praktisch FLAT** vs **file ≈ 2880 MiB — wächst monoton mit dem Batch-Fortschritt**; `host_MemAvailable` durchgehend ~27 GB. → Der Cap-Überschuss ist **überwiegend datei-gestützte (reclaimable) Bild-Memmap-Residency, KEIN anonymes Speicherwachstum/Leak**(Anon konstant). Damit ist die „~2,54-Gi-Bild-Memmap-Residency"-Hypothese (dateigesteuert) **gestützt** und ein Anon-Leak **ausgeschlossen**. Ehrlichkeit per Vertrag: Peak ist intervall-gebunden (wahrer Peak kann zwischen Samples liegen); kein exakter Peak-Zeitpunkt über die Sample-Hülle hinaus behauptet; VmRSS (Moment) vs VmHWM (Hochwasser) getrennt benannt. 

**Offene Entscheidung (H-M4-D; Cap nur mit explizitem OK — nicht selbst erhöht):** Bei überwiegend file-backed Residency + flachem Anon + echtem Host-Spielraum (~27 GB) liegt ein begründeter Vorschlag für eine **dezent dokumentierte RSS-Cap-Anhebung (z.B. → 6144 MiB; Wall/VRAM/Output unverändert)** für einen Folgeversuch vor — sie würde einen kompletten Doppel-Epochen-Lauf ermöglichen (endlich gemessene Epochenzeiten/Speedup + Parität). Alternativen: anderer Wert / 4096 behalten (läuft weiter am File-Cache ab) / eine Anon-Zählung als separaten Auftrag (würde die Enforcement-Semantik ändern). Bis dahin **Pause**. 

**H ANGENOMMEN — Folgeversuch mit RSS-Cap 6144 MiB lief DURCH (31. Dezember 2026):** Nach Andreas' Freigabe des begründeten Cap-Vorschlags (**einzige** Änderung `--max-rss-mib` → **6144**; Wall 1800 s / VRAM 4096 / Output 256 MiB unverändert, sonst identisch; getestete Basis `4efec87` sha256-gebunden an den Server-Stand; neuer privater Output-Dir) wurde der instrumentierte `paired-epoch`-Versuch **vollständig** ausgeführt: `status=completed`, Exit 0, **`h_acceptance_passed=true`**, `diagnosis_complete=true`. Alle Phasen erledigt (Kalibrierung → Budgetgate → Legacy-Epoche → Budgetgate → Array-Epoche → Parität → Reload → Finalisierung); Gesamtwall ~603 s (< 1800 s). 

**Gemessener warmer Epochen-Speedup (jetzt REAL, keine Projektion mehr):** Legacy-primäre-Epoche **149,63 s** vs Array **23,42 s** → **Speedup ≈ 6,39×** (`array_faster_observed=true`; Basis: gemessene primäre Epochen-Wall-Zeiten; die frühere Projektion ~8× war etwas hoch). **Exakte Parität bei Toleranz 0.0 BESTANDEN:** finale Gewichte **bit-identisch** (max abs error 0,0 je Parameter), Init-Checksummen gleich, chronologisch geordnete Prognosen gleich, Auswahl-MSE und tensor-reduzierte final-val-MSE je abs_diff **0,0** — Legacy ≡ Array auf echtem GPU. Echte GPU-Belege gesammelt (44 ereignis-zeitgemessene Operationen, cuda:0). Warm-Legacy-Rendercache 43 824 Hits / 0 Misses / 0 Renders / 0 Writes. Kohorte bestätigt 18496/6192. 

**Peak-RSS 4539,7 MiB** bestätigt die Diagnose: hätte den alten 4096-Cap gesprengt, liegt aber deutlich unter 6144 — überwiegend datei-gestützte (reclaimable) Bild-Memmap-Residency bei flachem Anon. Der 6144-Cap ist damit **datenbelegt begründet** (von Andreas explizit freigegeben). Ehrliche Einordnung (vom Bericht getragen): ein einzelnes instrumentiertes A/B-Paar → keine Streuung-/Modellgüte-Aussage; Zeiten als instrumentiert gekennzeichnet; kein automatisch zweiter/redundanter Lauf gestartet. Bericht privat: `var/market-trader/experiments/perf1h-hm4run6144/`. 

## 7. Not done / pending (separate approvals)

- **PERF-1G-S is COMPLETE** (G-S1 scope-gate fix + G-S2 full multi-step proof +
  G-S3 warm-vs-warm reference verified on real GPU; see the §6 addenda). PERF-1G
  is fully validated; no further G-S work pending.
- **PERF-1H: H1–H4 built + H0 evidence-repair implemented & independently verified**
  (tolerance 0.0, additive `phase_observer`, mode-specific truthful GPU evidence,
  51 tests exit 0). `calibrate-only` produced calibration + budget-gate data
  (projected Legacy ~228 s vs Array ~28 s per epoch — projection only, no measured
  speedup yet). 
- **The approved `paired-epoch` full run ABORTED (supervisor SIGKILL, Exit −9):
  RSS peak 4216.6 MiB exceeded the 4096 MiB cap (~3 % over).** Fail-closed worked;
  nothing corrupted; the peak-phase was not localizable from those artifacts. NO
  measured epoch times / speedup / H acceptance yet.
- **Resolution via H-M (Andreas):** instrument first, then decide on evidence — no
  blanket cap raise. H-M1–M3 implemented & independently verified (additive,
  behavior-neutral shared-helper observer; tolerance 0.0; historical reports intact;
  perf1h 64 / performance_probe 77/1s / perf1g 69 exit 0; graph refreshed to 4812
  nodes).
- **Refinement H-MR (Andreas):** two pre-H-M4 diagnosis gates closed — kill-priority
  (no blocking diagnostic work before SIGKILL) + job-level fail-closed mandatory
  telemetry (opt-in `observer_required`; diagnosis re-checked before the success
  seal). Implemented & independently verified (perf1h 78 / performance_probe 77/1s /
  perf1g 69 + 14 §H-MR tests exit 0; graph 4864). CPU/synthetic only — not a GPU/RAM
  proof. 
- **H-M4 instrumented diagnosis run (4096 cap) aborted at the RSS cap; decisive
  finding:** peak split anon ≈1159 MiB (flat) vs file ≈2880 MiB (monotonic), host
  ~27 GB available → overshoot is reclaimable file-backed image-memmap residency,
  NOT an anon leak. Report: `var/market-trader/experiments/perf1h-hm4diag/`. 
- **H ACCEPTED (Andreas approved the data-justified cap bump):** the follow-up
  `paired-epoch` run with RSS cap raised to **6144 MiB** (wall/VRAM/output
  unchanged; tested basis `4efec87`) COMPLETED — `status=completed`, exit 0,
  `h_acceptance_passed=true`, `diagnosis_complete=true`. MEASURED warm epoch
  speedup: Legacy 149.63 s vs Array 23.42 s → **≈6.39×** (real, not projection).
  Exact parity at tolerance 0.0 PASSED (final weights bit-identical, predictions &
  MSEs abs_diff 0.0); genuine GPU evidence collected. Peak RSS 4539.7 MiB confirms
  the file-backed residency story. Single instrumented pair (no spread/model-quality
  claim); no automatic second run. Report: `var/market-trader/experiments/perf1h-hm4run6144/`.
- Deployment / wiring the array cache into the production sweep runner.
- Z-scored cache for the `candles` arm + retiring the stale raw-EMA caches, when
  commissioned.

## 8. Reproducibility

- Throughput code (PERF-1A/B/C): `performance_probe.py`,
  `serie1_performance_probe.py`, `v2_array_cache.py`, `serie1_ab_benchmark.py`,
  `serie1_array_cache_build.py`, `serie1_whole_epoch_ab.py` (+ tests
  `test_performance_probe`, `test_v2_array_cache`, `test_v2_batch_parity`).
- Semantic correction (Schritt 1, §5): `cnn_v2_training.py`
  (`fit_numeric_zscore`, `NumericZScoreStats`, `V2Cache.numeric_zscore_stats`) +
  `v2_array_cache.py` (+ tests `test_v2_numeric_zscore`, fixture
  `frozen_boundary_sha256.json`; `test_v2_array_cache` re-specced).
- PERF-1E/F/G (2026-12-29): `performance_probe.py` (E timing/proof),
  `cnn_v2_training.py` + `v2_array_cache.py` + `serie1_ablation.py` (F backend
  wiring), `perf1g_probe.py` + `serie1_perf1g_probe.py` (G harness) (+ tests
  `test_perf1e_probe_fixes`, `test_perf1f_input_backend`, `test_perf1g_probe`).
- Artifacts (private, outside git): build reports + `whole_epoch_ab.json` +
  perf-probe reports + the `perf1g-probe-20261229T152732Z` JSON under
  `var/market-trader/...`; the z-scored `candles+ema50` array cache lives on the
  Nobara PC `/data` under `array-caches-zscore/` (the earlier raw-EMA caches and
  the Serie-1 run dir are left untouched).
- Source run: `serie1-20261228T085004Z`. Eligibility `min_history=50` (shared,
  decision A). 2025 stays reserved / untouched.
