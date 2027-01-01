# LEARN-1 — Learning-Readiness: Ergebnisse & Schrittdokumentation

## Unabhängige Abnahme LEARN-1R + Commit-Stand — 1. Januar 2027 (Hauptagent)

**LEARN-1R (R1–R5) UNABHÄNGIG VERIFIZIERT + ANGENOMMEN** (eigene Prüfung, nicht die
Eigenmeldung; R5 verlangt eigene Testläufe des Parent):

- **Scope/Grenzen**: nur `learning_readiness.py`, `serie1_learning_readiness.py`,
  `test_learning_readiness.py` (unverändert) + die neue `test_learning_readiness_r_repair.py`;
  geteilter Supervisor `performance_probe.py` + frozen `cnn_v2_model.py` **unverändert** (Diff 0);
  Trainer nur der LEARN-1-Observer. Die **drei vorherigen Fixes** (eligible-source-trust,
  model-device-placement, internal-worker-spawn) sind **bewahrt**. Alter lenient Gate-Helper
  `_find_prior_stage_evidence` entfernt (ersetzt durch strengen `_scan_final_parent_proofs`).
- **Eigene Testläufe (echte Exit-Codes, alle exit 0)**: Repair-Suite **47 passed / 1 skipped**;
  Regressions-Gruppe 1 (phase1_v2_training + v2_batch_parity + v2_numeric_zscore) **44 / 3 skipped**;
  Gruppe 2 (v2_array_cache + perf1f) **37 / 1 skipped**; bestehende LEARN-Suite
  `test_learning_readiness` **53 passed / 1 skipped** (keine Regression).
- **R4-Gate im Code bestätigt** (`_validate_final_parent_proof`): strikt — echter Integer-Exit 0
  (kein bool/string), Terminal-Status `completed`, `parent_final`-Marker, Finalisierungs-/
  On-Disk-Readback-Nachweis, `ema_ablation_auto_unlock` strikt `false`; Refuse VOR Source-Load.
- **Graphify** aktualisiert (**5998 Nodes**).

**Folge-Manifest „LEARN-1A-CORRECTED"** (erneuter Input-Stage-Lauf mit repariertem Harness)
ist **nur vorgeschlagen — NICHT gestartet**; Entscheidungsfrage für Andreas (kein Auto-Wechsel
zu B/C). **Commit/Push** auf Andreas' Auftrag („Learn1 dokumentieren und comitten. Danach
pushen"): das LEARN-1-Paket (Code + Tests + Doku + die beiden LEARN-Plan-Dokumente) wird
jetzt committet + gepusht.

---

## LEARN-1R Umsetzungsstand — 26. November 2026 (Qwen, Umsetzungsfreigabe «führe Learn-1 Ergänzungen aus»)

**Status: R1–R5 implementiert + synthetisch verifiziert. KEIN neuer A-/B-/C-Run,
kein GPU-Nachweis, kein Commit/Push/Deploy. Nach R5 STOPP — indépendante Prüfung
steht aus. Historische Aussagen unten bleiben erhalten und werden hier eingeordnet,
nicht gelöscht.**

### Was implementiert wurde (Scope: `src/market_trader/learning_readiness.py`,
`scripts/serie1_learning_readiness.py`, neue Testdatei
`tests/test_learning_readiness_r_repair.py`; `performance_probe.py`/gemeinsamer
Supervisor UNVERÄNDERT — keine Scope-Änderung nötig, vorhandene Helfer
(`reset_gpu_peak_baseline`, `CapWatcher.check_vram`-Semantik, `supervise`)
wurden nur referenziert/nachgebaut, wo die Verdrahtung im erlaubten Scope lag)

- **R1 — tatsächlich wirksame, vorab begrenzte Bildperturbationen:**
  `bounded_image_perturbation` + `_perturbation_candidate_sequence`:
  deterministische, IM VORHEREIN begrenzte Kandidatenfolge (sichtbares
  kauses Fenster newest→oldest; pro Kerze close±0.25 innerhalb der eigenen
  [low,high]-Bandbreite; `PERTURB_MAX_ATTEMPTS=16`; Reihenfolge/erlaubte
  Änderung/Maxversuche im Bericht festgehalten). Nur ein tatsächlich
  ANDERER Bildtensor zählt als geometrische Probe — Quantisierung via echter
  Tensorwertvergleich (`torch.equal`), nie über den Preisbetrag. EMA-Neuberechnung
  getrennt ausgewiesen. Ohne wirksamen Kandidaten: explizite fehlende Coverage/
  `inconclusive` (nicht erfolgreich, nicht Crash). Quelle/Cache unverändert,
  isolierte Kopien durch den echten Preprocessing-Pfad mit denselben festen
  TRAIN-Stats. `run_input_stage` zählt nur reale Tensoränderungen und meldet
  `image_probe_coverage` (expected/achieved/missing ids).
- **R2 — echte VRAM-Grenze:** `install_vram_limit` installiert
  `torch.cuda.set_per_process_memory_fraction` auf dem AUFGELÖSTEN Gerät VOR
  jeder Modell-/Tensorallokation (Semantik: EIGENER Torch-GPU-Allocator,
  allocated+reserved+Peaks getrennt, nie physische Gesamt-VRAM); cpu ehrlich
  `not_applicable` (nie gemessene Null). Nicht installierbar/prüfbar ⇒
  fail-closed VOR Stage-Arbeit. `check_vram_boundary` raises `CapAbortError`
  nur bei tatsächlich überschrittenen eigenen Zählern (eigener Nichtnull-Abbruch
  mit Teildiagnose); Telemetriefehler separate technische Fehler. CLI/Worker
  führen `--max-vram-mib` jetzt durch die Stage-Bodies (input/tiny-fit/curves).
- **R3 — finaler Parent-Bericht wirklich + fail-closed persistiert:**
  `supervise_stage_command` schreibt den versionierten Parent-Abschluss
  (`learning_readiness.parent_final.json`, Format
  `market-trader.learning-readiness.parent-final.v1`) atomisch, liibt ihn
  zurück und verifiziert die Pflichtfelder gegen den zurückgegebenen Abschluss;
  Pflicht-Persistenz-/Readback-Fehler ⇒ Nichtnull-Exit (kein best-effort
  Verschlucken) mit Vorrang vor einem vorhandenen Worker-`completed`. Child-
  Bericht bleibt als AUSDRÜCKLICH vorläufige Messung erhalten. Konfigurierte
  Caps UND beobachtete Werte mit korrekten Labels; fehlende Messungen explizit
  missing (nie aus einem Cap erfundene Peaks). Eigener Child-PID/Kill-Ursache/
  Start-Ende, begrenzte Worker-Transkript Belege, Identitäts-Bindung.
  Originalrun `learn1-input-20261231T145714Z` NICHT retro-fixiert/überschrieben.
- **R4 — C-Zulassung braucht A UND akzeptables B:** `run_curves_stage`-Gate
  akzeptiert NUR finale Parent-Abschlussbeweise (`_scan_final_parent_proofs`,
  exakter Dateiname + Parent-Format; partial/Failure/lookalike-JSONs excluded).
  Strict Validation: Format, Pflichtfelder, echter Integer-Exit 0 (kein
  bool/string), Stage, Terminalstatus, Ressourcen-/Coverage-Vollständigkeit,
  finaler Parent-Nachweis, `ema_ablation_auto_unlock` strikt false. A-Lernverdict
  bleibt null (beabsichtigt); B braucht akzeptierten echten Tiny-Fit UND beide
  synthetischen Kontrolltasks nach dem URSPRÜNLICHEN Kriterium (jeweils
  `criterion.met` geprüft, kein Summary-Boolean). Negativ/inconclusive/unvollständig
  B stoppt vor C. Identitäts-Bindung (Arm/Seed/Spec/Source/Cache/Stats) gegen
  die beabsichtigte aktuelle Arbeit; mehrdeutige/widersprüchliche Kandidaten
  abgelehnt; Fehlerbelege nicht verdeckt. Refusal VOR Source-Load/Cache-Open/Fit
  (Sentinel-bewiesen); kein Retry, kein Auto-Follow.
- **R5 — ehrliche Tests:** neue Testdatei
  `tests/test_learning_readiness_r_repair.py` (48 Tests: 47 passed / 1 skipped
  [GPU-Skip ohne Gerät], Exit 0, ~10 s). RED→GREEN-Nachweis: dieselbe Datei
  gegen den ORIGINALEN (vor-Reparatur) Stand in einem Scratch-Overlay:
  **44 failed / 3 passed / 1 skipped, Exit 1** (R1-Fixture reproduziert den
  Original-No-op-Fall RED). Bestehende Regressionsgruppen (echte Exit-Codes):
  `test_learning_readiness.py` **53 passed / 1 skipped, Exit 0** (~273 s);
  Gruppe 1 `test_phase1_v2_training + test_v2_batch_parity +
  test_v2_numeric_zscore` **44 passed / 3 skipped, Exit 0** (~39 s);
  Gruppe 2 `test_v2_array_cache + test_perf1f_input_backend` **37 passed /
  1 skipped, Exit 0** (~35 s). Keine volle Repo-Suite gelaufen (Zeitbudget
  vorab gesetzt: ≤480 s/Gruppe). Vorherige 53-Test-Meldung bleibt historische
  Evidenz; die obere Review-Meldung (18/1/35 fokussiert, 81/4 Regressionen)
  bleibt ebenfalls historisch.

### Offen / nicht geschehen (bewusst)

- KEIN korrigierter A/input-Nachweis ausgeführt (Entscheidungsfrage für
  Andreas; Vorschlag unten als EIN Folge-Manifest, nicht gestartet).
- KEIN echter GPU-Nachweis für R2 (begrenztes Manifest separat zu genehmigen;
  Unit-Tests nutzen Fake-Allocator, GPU-Skip ist keine GPU-Abnahme).
- B/C-Pfade bleiben unverändert gesperrt; `ema_ablation_auto_unlock` überall
  strikt `false`. Uncommittete Vorarbeit (drei Fixes + `cnn_v2_training.py`)
  unverändert preserved (Hash-Check: `cnn_v2_training.py` und
  `performance_probe.py` bit-identisch zum Paket-Baseline-Stand).

## Aktuelles unabhängiges Review — 1. Januar 2027: A nur teilweise abgenommen

**Vorrang vor den historischen Abschluss-/Folgeschritt-Aussagen darunter.**
Nächster vorbereiteter Qwen-Auftrag ist
[LEARN-1R1–R5](LEARN1_REPAIR_PLAN.md), nicht direkt B oder C.
Andreas `1588533465958326396` beauftragt den Dokumentationsnachtrag, keine
Implementierung, neuen Fits oder erneute Nutzung alter Run-Freigaben.

Original-A-Bericht und Log: Basis `/home/hermes/workspace/var/market-trader/`,
darunter `experiments/learn1-input-20261231T145714Z/`. Der Run meldet
`completed`/Exit 0; `learning_readiness_passed=null`, EMA-Auto-Unlock `false`.
Er ist eine reale Messung am **UNTRAINIERTEN Seed-0-Modell**, kein Lernnachweis.
Quantitative Prüfung aller Originaleinträge:
- Numerik-Prognosedelta **16/16** ungleich null.
- Bild-Prognosedelta **9/16** ungleich null; genau **7/16** OHLC-Änderungen
  lassen schon den tatsächlichen Bildtensor unverändert. Alle neun anderen
  Bildtensoränderungen erzeugen auch ein Prognosedelta. Keine Evidenz für
  Modellblindheit aus den sieben identischen Eingaben.
- Beide Eingabegradienten in allen 16 Proben endlich und ungleich null;
  vier Invarianz-Kontrollen liefern exakt gleiche Bilder, geänderte Numerik.

**Vier offene Harness-/Abnahmebefunde:**
1. R1: Die feste gültige Close-Änderung garantiert keine sichtbare Geometrie;
   begrenzte, tensorverifizierte Kandidatensuche oder explizit fehlende Coverage.
2. R2: `max_vram_mib` ist validiert/weitergereicht, aber im geprüften Worker-
   Pfad nicht an wirksames Allocator-Enforcement angeschlossen. Kein Beweis
   einer tatsächlichen Überschreitung; eine Garantie ist so nicht belegt.
3. R3: Erfolgspfad ergänzt `supervision` nur in der Rückgabe. Der Original-
   Plattenbericht hat keinen solchen Block, `resources={}` und unter `caps`
   nur das Outputlimit. Finale Persistenz und Messbelege fehlen.
4. R4: C prüft nur eine nichtleere Stage-Menge. Original-A allein erreicht
   den Source-Loader; B und dessen Kontrollbefund werden nicht vorausgesetzt.

**Neue unabhängige Tests:** fokussierte LEARN-Prüfung **18 passed / 1 skipped /
35 deselected in 20.57 s**, Exit 0; Trainer-/Array-/Numerik-Regressionen
**81 passed / 4 skipped in 83.88 s**, Exit 0. CUDA-Skip auf dem Review-Host ist
keine neue GPU-Abnahme. Zwei synthetische Grenzproben bestätigten R3/R4 mit
Exit 0, ohne Source-Load oder Fits. Volle LEARN-Suite nach 120 s bzw. ein
zweiter Aufruf einschließlich Regressionen nach 300 s im Tooltimeout;
die frühere 53-Test-Meldung wurde damit nicht vollständig neu bestätigt.

Ausführliches Review: `reviews/learn1-input-review-20270101.md` relativ zur
privaten Basis oben. Originalartefakte unverändert erhalten, keine Peaks oder
Abnahmesiegel nachträglich erfinden. Nach R-Umsetzung unabhängige Prüfung und
STOPP; korrigierten A-Nachweis entscheiden und dann B separat freigeben.

Auftrag: `CNN_LEARNING_READINESS_PLAN.md` (LEARN-1). Diese Datei dokumentiert **jeden Step**
der Learning-Readiness-Arbeit (Umsetzung + reale Diagnose-Stufen) mit Belegen.
Basis-Repo: `/home/hermes/workspace/repos/market-trader` (main). Ziel-GPU-Host: Nobara
`10.10.1.125` (RX 7900 XTX, torch 2.9.1+rocm6.3). Private Artefakte außerhalb Git.

---

## Historischer Status / Zusammenfassung (31.12.2026; Review oben hat Vorrang)

- **LEARN-1A–D Harness** implementiert + unabhängig verifiziert (`src/market_trader/learning_readiness.py`,
  `scripts/serie1_learning_readiness.py`, `tests/test_learning_readiness.py` + additives
  `learning_observer=None` im Trainer). Suite `test_learning_readiness` **53 passed / exit 0**.
- **LEARN-1A (Stage `input`) AUSGEFÜHRT + VERSIEGELT** auf echter GPU (Nobara, `cuda`, Seed 0):
  `status=completed / exit 0 / learning_readiness_passed=None / ema_ablation_auto_unlock=False`.
  16 eligible-TRAIN-Beispiele getracer + 16 Branch-Probes + OHLC-Perturbationen + Invariance-Controls;
  Modell ehrlich **UNTRAINED (Seed-0)** (kein Checkpoint). **Lern-Verdict bewusst vertaut** auf
  LEARN-1B (tiny-fit) / LEARN-1C (curves) — der Input-Stage misst, er verdictet nicht.
- **Drei Harness-Defekte bei 1A gefunden + behoben** (alle unabhängig verifiziert, jeweils RED→GREEN):
  ① Cache-Trust-Source-Granularität (roh → eligible), ② GPU Device-Placement (Modell auf cuda),
  ③ supervised-Spawn (`--_internal-worker` an die Child-Command). Kein Trust-Disable, kein Cache-Rebuild.
- **Artefakte privat** (außerhalb Git): `var/market-trader/experiments/learn1-input-20261231T145714Z/`
  (learning_readiness.json 73 KB + partial + Log).
- **Status:** LEARN-1-Code **+ Fixes UNCOMMITTED** (Commits nur auf explizites Wort). **Nächster Schritt:**
  LEARN-1B (tiny-fit, ~900 s) + LEARN-1C (curves, ~1800 s) — je Stage **separate Freigabe** nötig
  (Budget laut Plan „noch nicht freigegeben"; der H-6144-Cap gilt NICHT automatisch). PC ausgeschaltet.

---

## Schritt 0 — LEARN-1A–D Implementierung + unabhängige Verifikation (ABGESCHLOSSEN)

**Implementiert** (Qwen, `deleg_b8b5553b`, ~3074 s): Harness `src/market_trader/learning_readiness.py`,
Stage-CLI `scripts/serie1_learning_readiness.py`, Tests `tests/test_learning_readiness.py`;
Trainer nur additives, keyword-only `learning_observer=None` in `src/market_trader/cnn_v2_training.py`.

**Unabhängig verifiziert** (Hauptagent, nicht die Eigenmeldung):

- **Scope**: nur die 3 neuen Harness-Dateien + Trainer-Diff **+30/−1** (rein additives `learning_observer`;
  beide Aufrufstellen `if … is not None`-guarded → bei `None` identischer Pfad; keine Eingriffe in
  Fit-Logik / `_mse_over` / Toleranz / Normalisierung).
- **Invarianten** (im Code bestätigt): CLI `--stage input|tiny-fit|curves` Pflicht (**kein `all`**)+ Seed 0
  gepinnt; `ema_ablation_auto_unlock` **hart `False`** in jedem Siegel; nur synthetische Tests, keine echten
  Fits; `MAX_TINY_UPDATES=200` + max 3 Fits; Cache strikt **read-only** + `verify_cache_trust` aktiv.
- **Tests** (eigener Lauf, echte Exitcodes): `test_learning_readiness` **47 passed / exit 0**;
  Regressionen alle **exit 0** (`test_phase1_v2_training` 15/1s = Kern-Fit-Pfad; `test_v2_batch_parity`
  16/1s; `test_perf1f_input_backend` 21; `test_v2_array_cache` 16/1s; `test_v2_numeric_zscore` 13/1s).
- **Graphify** aktualisiert (5825 Nodes).
- **Deviations** (gemeldet, sind Test-Design-Details, keine Korrektheitsprobleme): Stale-Cache-Test mutate
  eine Close innerhalb der causal history (löst Trust wirklich aus); Kriterium-First-Reach-Test nutzt
  differenzierbare Readout (konstanter Prädiktor kann die Kriterium-Schwelle mathematisch nie erfüllen).

**Status**: Code **UNCOMMITTED** (der Umsetzungs-Auftrag leitet kein commit/push ab).

---

## Schritt 1 — LEARN-1A (Stage `input`) — historischer Ablauf des beendeten Runs

- **Freigabe**: Andreas „Wie empfohlen weiter" → LEARN-1A zuerst.
- **Manifest** (freigegeben): Stage `input`, `--device cuda`, `--seed 0`, Caps **Wall 900 s / RSS 6144 MiB /
  VRAM 4096 MiB / Output 256 MiB**. Quelle: bestehender z-scoreter `candles+ema50` Array-Cache (read-only);
  existing trained Checkpoint nur mit verifizierter Identität, sonst ehrlich **UNTRAINED** (Seed-0).
- **Zweck**: deterministische 16 eligible-TRAIN-Beispiele; Input→Prognose-Trassen (Bild / RAW-EMA /
  train-only-Z-Score-Stats / ACTUAL-Tensors / fixed prediction); physikalisch gültige OHLC-Änderung im
  sichtbaren Fenster (Bild-Tensor-Änderung bewiesen); isolierte Branch-Probes (Bild-fixiert/EMA-geändert +
  umgekehrt) mit Gradienten. KEINE Zukunft als Feature, keine Cache-Manipulation, kein Trust-Disable.
- **Ablauf** (wird einzeln unten dokumentiert): PC geweckt → Code sha256-gebunden gesynct → Preflight
  (RAM/VRAM/Platte/cgroup/Checkpoints/Konkurrenz) → `--stage input` Lauf → Befund → hier eingetragen.

### Schritt-1-Log

- **WoL/Boot**: Magic Packet an `10.10.1.255:9`(MAC `d8:43:ae:53:48:f3`) → SSH nach ~1 min(4. Versuch)erreichbar.
- **Sync + sha256-Bindung**: LEARN-1-Code(`learning_readiness.py`,`serie1_learning_readiness.py`,`test_learning_readiness.py`,`cnn_v2_training.py`)per tar+scp auf den PC;sha256 **MATCH** zu lokal(`learning_readiness 0e4912d9`,script `ea44f0c2`,`cnn_v2_training 7a8ae91a`).
- **Preflight GRÜN**: torch `cuda.is_available()=True`(AMD Radeon Graphics / XTX);GPU card1 ~25,75 GB fast frei;RAM 28 GB verfügbar;/data 376 GB frei;**kein** cgroup-Memory-Limit;kein competing Job;frisch gebootet.
- **Pfade bestätigt**: source-run `…/experiments/serie1-20261228T085004Z`(cohort/render-cache/results.json);array-cache `…/array-caches-zscore/candles_ema50`(images/numeric/targets.bin + manifest/build_report). **Kein** bestehender Checkpoint gefunden → Modell wird ehrlich als **UNTRAINED (Seed-0)** markiert(für 1A zulässig: Zweck ist Input-/Tensor-/Gradienten-Pfad-Nachweis,keine Modellgüte).
- **CLI-Args (input)** bestätigt: `--stage input --source-run --array-cache-dir --output-dir --device --seed --max-wall-seconds --max-rss-mib --max-vram-mib --max-output-bytes`(alle required).
- **Manifest(freigegeben via „wie empfohlen weiter")**: `--stage input --device cuda --seed 0`,Caps **Wall 900 s / RSS 6144 / VRAM 4096 / Output 256 MiB**.
- **Lauf-Start (Versuch 1)**: Launcher-Bug (vorab-`mkdir` vs CLI `--output-dir` `exist_ok=False`) → `FileExistsError`, Exit 1. Launcher gefixt (CLI legt Dir selbst an), Alt-Dir aufgeräumt.
- **Lauf-Start (Versuch 2)**: Dir vom CLI angelegt ✓; Supervisor startete (`supervising ONE stage='input' child`), aber der `input`-Child-endete mit **Exit 1** → Seal `execution_status=failed / passed=None / ema_auto_unlock=False` (fail-closed greift korrekt, kein Auto-Retry).
- **Diagnose (Worker direkt via `--_internal-worker`, um die vom Supervisor verschluckte Child-stderr zu sehen)**: echte Ursache = **Array-Cache fail-closed abgelehnt**: `cache trust FAILED (splits.excluded): cache says 0, the current source requirement is 32 — stale/wrong cache, refusing (no silent fallback, no automatic rebuild)`.
- **Root-Cause (präzis)**: Der Cache (`candles_ema50`, Identity `f6c6d3e3`, `numeric_semantic_version v2-numeric-train-zscore-2026-12`)ist korrekt aus der **eligible**-Menge gebaut (`serie1_array_cache_build`: `eligible_train=18496`, `validation=6192`, Manifest `splits.excluded=0`). Der LEARN-1-Input-Stage zeigt aber die **Roh**-Cohort (Source-Run `results.json cohort.train=18528`)an `verify_cache_trust` → `_resolve_source` computiert `excluded=32` (18528−18496 bei min_history 50)→ **32 ≠ Cache-0** → Abbruch. **KEIN Cache-/Daten-Problem** (Cache ist korrekt/eligibel, dieselbe Identity die H erfolgreich nutzte); **Harness-Defekt** in der Trust-Check-Source-Auflösung (falsche Granularität: roh statt eligible).
- **Fix-Plan**: LEARN-1-Trust-Check muss die Quelle in **derselben Granularität** anzeigen,wie der Cache-Build sie verwendet hat (eligible-Set → `excluded=0`),unter Erhalt der nicht-zirkulären Recompute-from-source-Prüfung. **KEIN** Trust-Disable, **KEIN** Cache-Rebuild, **KEIN** stiller Fallback. Delegiert + unabhängig verifiziert + LEARN-1A neu gestartet.
- **Fix geliefert + UNABHÄNGIG VERIFIZIERT** (Qwen `deleg_5e478fed`, ~1130 s): Fix am gemeinsamen Choke-Point `_open_verified_cache` — neue `_EligibleBundleView` + `_eligible_source_view()` lost die Quelle auf die **Build-Granularität** (eligible-Zeilen via bestehender `_eligible_split`-Prädikate, je Split nach `decision_at` sortiert — exakte Mirrorung des Build-`eligible()`-Schritts) und übergibt diese an die **UNVERÄNDERTe** `verify_cache_trust`/`_resolve_source`. `v2_array_cache.py`/Trust-Maschine **unverändert** (Diff 0); Trainer nur der LEARN-1-Observer (+30/−1). Non-zirkular erhalten (View aus Source-Candles abgeleitet, nicht aus Cache-Manifest-Echo); ein **tatsächlich falscher/stale Cache wird weiter abgelehnt** (Test `genuinely_wrong_cache_still_rejected`). Eigene Testläufe: `test_learning_readiness` **50 passed / exit 0** (+3 neue Section-8b-Tests; RED hatte den echten Fehler auf einer 19-Ineligible-Fixture reproduziert), `test_v2_array_cache` **16/1s / exit 0**. Graphify aktualisiert.
- **NEUSTART LEARN-1A** (`input`): PC geweckt, fixierter Code sha256-gebunden gesynct, Lauf wird hier dokumentiert.
- **NEUSTART LEARN-1A (Versuch 3)**: Trust-Fix greift (Auswahl i.O.: 16 Samples, eligible 18496/excluded 0), aber der Input-Stage scheitert jetzt an einem **zweiten Harness-Defekt — GPU Device-Placement**: `RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same` (WORKER_EXIT=2; Partial-Report fail-closed geschrieben, Selection korrekt). Ursache: `_trace_from_base`/`_input_grad_l2`/`branch_probes` move nur die **Input-Tensoren**auf `device`,das **Modell wird nie `.to(device)`gelegt** → bei `--device cuda` CPU-Weights vs CUDA-Inputs. Fix: Modell konsistent auf Ziel-Device im LEARN-1A-Forward-/Probe-Pfad legen(CPU-Verhalten unverändert; Trainer/Modellklasse/Toleranz/frozen unberührt). An Qwen delegiert + wird unabhängig verifiziert; **echter cuda-Nachweis = der PC-Neustart**.
- **Device-Placement-Fix geliefert + UNABHÄNGIG VERIFIZIERT** (Qwen `deleg_d8c29c59`, ~583 s): neuer Helper `_place_model_on_device(model, device)` (L180) wird an **jedem** LEARN-1A-Forward-/Probe-Site aufgerufen (`run_input_stage` nach `resolve_model_state`; defensiv in `_trace_from_base`/`branch_probes`/`_input_grad_l2`) + prophylaktisch an den zwei `CnnV2Model`-Konstruktoren in `run_tiny_fit_stage` (LEARN-1B, disclose Scope-Extension — gleiche Crash-Klasseim nächsten Stage). `nn.Module.to()` ist wert-erhaltend → CPU-Pfad byte-identischer No-Op. Frozen `cnn_v2_model.py`(Diff 0)/Trainer(nur LEARN-1-Observer +30/-1)/Normalisierung/Toleranz 0.0/frozen/H **unverändert**; Cache read-only; kein Trust-Disable. Eigener Testlauf: `test_learning_readiness` **52 passed / 1 skipped / exit 0**(die 1 Skip = cuda-guarded Smoke, skipped auf GPU-loser Dev-Box; RED hatte die fehlende Platzierung reproduziert). Graphify aktualisiert. **Echter cuda-Nachweis = der ausstehende PC-Neustart.**
- **Supervised-Spawn-Fix geliefert + UNABHÄNGIG VERIFIZIERT** (Qwen `deleg_30513746`, ~938 s): Root-Cause war, dass `main()` die Child-Command **ohne `--_internal-worker`**baute → der gespawnnte Child re-enternte Public-Mode und starb auf `mkdir(exist_ok=False)`(Dir vom Parent schon angelegt)→ schnell Exit 1 vor jeder Arbeit (kein Child-Report). Fix: `command.append("--_internal-worker")`(L365, direkt vor `supervise_stage_command`)→ der Child läuft jetzt den `_run_worker`-pfad. Regressionstest `test_public_mode_child_command_includes_internal_worker`(monkeypatcht `supervise_stage_command`,assert Flag present; RED ohne den Append). Scope: nur `scripts/serie1_learning_readiness.py`+ Test; frozen `cnn_v2_model.py`Diff 0, Trainer nur Observer. Eigener Testlauf: `test_learning_readiness` **53 passed / 1 skipped / exit 0**. Graphify aktualisiert.
- **OFFIZIELLER supervised-Neustart** (kanonischer Seal-Report): PC wird geweckt, fixiertes Script sha256-gebunden gesynct, Launcher-(supervised)-Lauf. Der Stage-Body ist bereits nachgewiesen erfolgreich (Worker-direkt exit 0); dieser Lauf liefert den offiziellen versiegelten Report via `performance_probe.supervise`.
- **OFFIZIELLER supervised-Lauf ERFOLGREICH + VERSIEGELT** (nach allen 3 Fixes): Seal `execution_status=completed / exit_code=0 / learning_readiness_passed=None / inconclusive=False / ema_ablation_auto_unlock=False`; Log-Siegel identisch (`sealed: execution_status=completed exit=0 passed=None ema_auto_unlock=False`). `reason`: „input-stage measurement complete; the learning-readiness verdict is deferred to the tiny-fit/curves stages (separately approved runs)" — genau按计划:der Input-Stage liefert die **Messung**,der Lern-Befund kommt in LEARN-1B/1C.
- **Mess-Inhalt (LEARN-1A)**: 16 eligible-TRAIN-Beispiele deterministisch ausgewählt(source-IDs,history ≤ decision_at) + Input→Prognose-getracet(Bild / RAW-EMA / train-only-Z-Score-Stats / ACTUAL-Tensors / fixed prediction); **16 Branch-Probe-Einträge**(isolierte Bild-fixiert/EMA-geändert- und umgekehrte Interventionen mit Gradienten); physikalisch gültige OHLC-Perturbationen + Invariance-Controls. **Modell ehrlich UNTRAINED (Seed-0)** — „freshly-initialized seed state; explicitly UNTRAINED — no historical model reaction reconstructed or invented"(kein Checkpoint vorhanden; für 1A zulässig). Artifact-Policy eingehalten: isolierte Kopien über den echten Preprocessing-Pfad, kein stale Entry unter falscher Identität, keine Cache-Manipulation, kein Trust-Disable, kein Full-Cache-Rebuild. `device=cuda`, `seed=0`.
- **Artefakte privat gesichert** (außerhalb Git): `var/market-trader/experiments/learn1-input-20261231T145714Z/`(learning_readiness.json 73 KB + partial + Log). PC wieder runtergefahren + verifiziert.
- **➜ LEARN-1A (Schritt `input`) ABGESCHLOSSEN.** Drei Harness-Fixes waren nötig (alle unabhängig verifiziert, oben dokumentiert): ① Cache-Trust-Source-Granularität, ② GPU Device-Placement, ③ supervised-Spawn `--_internal-worker`. Suite `test_learning_readiness` jetzt **53 passed / exit 0**. nächste Stufe LEARN-1B(tiny-fit)nur auf separaten Freigabe-Auftrag (Budget „noch nicht freigegeben"). Code bleibt uncommittet.