# LEARN-1 — Learning-Readiness: Ergebnisse & Schrittdokumentation

## A-DEVICE-Rerun (A-CORRECTED-3) — Ausführung + unabhängige Abnahme (1. Januar 2027)

**Go erteilt („Du hast mein Go") → genau EIN öffentlicher `input`-Lauf** mit dem
A-DEVICE-Fix (`proc_a3c9ae0d3dd5`, Output `…/learn1-input-corrected-20270102`).
PC geweckt; Code sha256-gebunden gesynct (MATCH `6b08a58e…`/`72aeed07…`);
Preflight GRÜN; Output-Pfad vorher frei; Caps unverändert (900/6144/4096/256).

**Execution: ERFOLGREICH.** `status=completed`, `execution_status=completed`,
`exit_code=0`, `learning_readiness_passed=null`, `ema_ablation_auto_unlock=false`.
Der Lauf kam **durch die Limiter-Installation** (Device-Index-Fix wirkt):
`resources.observed.vram_limit_record` installiert, **`enforced=true`**,
`cap_mib=4096`, `device_total_mib=24560`, Methode
`torch.cuda.set_per_process_memory_fraction` (OWN-Allocator); echtes
`vram_observed_snapshot` mit **`device:"cuda:0"`** (indexiert!), allocated
140.0 MiB / peak_allocated 157.1 / reserved 164.0 MiB, status ok. Voller
Child-Bericht (measurements: traces, branch_probes, perturbations, invariance,
selection, model_state UNTRAINED/Seed-0); `finalization_verified
.on_disk_readback_matches=true`; Identitäten gebunden (spec_signature
`sha256:2680d26d…`, source-run, cache). Artefakte privat gesichert
(`var/market-trader/experiments/learn1-input-corrected-20270102/`).

**Befund: reguläres `inconclusive` (kein Crash, kein Erfogolgs-Siegel-LügEn).**
`inconclusive=true` wegen **unvollständiger Bild-Geometrie-Coverage**:
`image_probe_coverage` expected 16, **geometric_probes_counted 15**,
`complete=false`, 1 Quelle mit erschöpfter Kandidatensequenz ohne echte
Tensor-Änderung (R1-Zählregel: nur ein tatsächlich ANDERER Image-Tensor zählt;
erschöpfte Kandidaten = explizite fehlende Coverage, nie erfundener Probe).
Gemäß Plan/Manifest: unvollständige Coverage → reguläres inconclusive +
**STOPP zum Review** (kein Auto-B, kein Weiterversuch, kein Commit).

**Status:** A-DEVICE-Fix-Ziel erreicht (echter GPU-Input-Lauf completes mit echtem
VRAM-Limiter + Messungen); Lern-/EMA-Aussage bleibt offen (passed=null); 1/16
Bild-Coverage fehlt ehrlich. **STOPP — Andreas' Review/Entscheidung** (inconclusive
als gültigen Befund annehmen / Perturbations-Grenzen anpassen / anderes). PC wieder
runtergefahren + verifiziert (No-Idle). Kein B/C/EMA/H.

---

## A-DEVICE-1/2 Fix + Testbelege — 1. Januar 2027 (Qwen-Umsetzung; **unabhängig abgenommen — Hauptagent**)

> **Unabhängige Abnahme (Hauptagent, 1. Januar 2027):** selbst geprüft — Scope nur
> `learning_readiness.py`/`serie1_learning_readiness.py`/`test_learning_readiness_r_repair.py`
> (+Doku); alle geschützten Dateien (performance_probe/cnn_v2_model/v2_array_cache/
> cnn_v2_training/numeric_input/v2_numeric_zscore/v2_batch_tensors/
> v2_array_cache_build) **0-Diff vs HEAD**; neue sha256 `learning_readiness
> 6b08a58e…`/`serie1_learning_readiness 72aeed07…` (cnn_v2_training unverändert
> `7a8ae91a…`); Fix-Verdrahtung (`_resolve_indexed_cuda_device`,
> `requested_device`/`resolved_device`, `_vram_enforcement_evidence`) bestätigt.
> Eigene Testläufe (Interpreter `.venvs/market-trader-ap3`, Torch 2.15.0+cpu —
> lokal/Fake, NICHT Ziel-ROCm 2.9.1+rocm6.3): A-DEVICE-Tests **10 passed**,
> Repair-Suite **93 passed/1 skipped**, Regressionsgruppe **81 passed/4 skipped**,
> Haupt-Suite **53 passed/1 skipped (271 s)** — alle Exit 0. `_StrictFakeCuda`
> erzwingt die reale Index-Regel → RED-Nachweis (unveränderter Code reproduziert
> die Original-ValueError) plausibel. **A-DEVICE-1–3 abgenommen.** Stand: erster
> korrigierter GPU-Versuch bleibt **failed**; noch keine Input-Coverage-/Lern-Abnahme
> auf echtem Ziel-GPU-Stack. **STOPP** — neuer A/input-Versuch nur als Vorschlag
> (Manifest unten), braucht Andreas' separates Go; kein Wakeup/Transfer/Retry/Commit/Push.

**Umgesetzt** (nach Implementierungs-Go; SYNTHETISCHE TESTS ONLY — kein echter
Fit/Epoch/GPU/Markt-Lauf, kein Commit/Push/Deploy/Wakeup):

- **A-DEVICE-1** (`src/market_trader/learning_readiness.py`): neuer Helper
  `_resolve_indexed_cuda_device` löst ein **indexloses** `cuda` vor jeder
  Limiter-/Model-/Tensorarbeit über das injizierbare CUDA-Backend
  (`current_device()`, validiert gegen `device_count()`) auf den tatsächlichen
  aktuellen Torch-Geräteindex auf. Explizite Indices (`cuda:1`) bleiben
  erhalten; cpu/non-cuda pass_through ohne jeden Backend-Aufruf;
  nicht verfügbare/fehlerhafte/ungültige Auflösung **fail-closed** (kein
  stiller CPU-/Index-0-Fallback). `install_vram_limit` meldet
  `requested_device` (Rohanforderung) und `resolved_device` (aufgelöstes
  indexiertes Device) getrennt; alle GPU-APIs (Properties, Setter,
  Peak-Reset, Counter) sowie `check_vram_boundary` nutzen konsistent das
  aufgelöste Device. Alle drei Stage-Bodies (`run_input_stage`,
  `run_tiny_fit_stage`, `run_curves_stage`) resolutionsüber
  `_resolve_stage_device` verdrahtet. Caps/Allocator-Semantik unverändert;
  echte Device-API-Ausnahmen werden nicht verschluckt. Public CLI bleibt
  `--device {cpu,cuda}` (verifiziert via `--help`) — keine neue
  Device-/Backend-Auswahl.
- **A-DEVICE-2** (`scripts/serie1_learning_readiness.py`):
  `supervision.vram_enforcement` wird nicht mehr pauschal als „vom Child
  installiert" ausgegeben, sondern aus tatsächlicher Evidenz abgeleitet
  (`_vram_enforcement_evidence`): echter Child-Record
  (`resources.vram_limit`: status=installed, enforced=true) →
  `verified_installed` mit Record-Bezug; fehlender Child-/Installationsdatensatz
  → ausdrücklich `not_verified` („konfigurierte Methode, nicht nachgewiesen",
  weder Erfolg noch erfundene Fehlerphase); cpu → ehrliches
  `not_applicable`. Original-Fehlerbericht
  (`var/market-trader/experiments/learn1-input-corrected-20270101/`,
  sha256 unverändert: parent_final `a7bc0f96…`, transcript `b69b9c53…`,
  launcher-log `5106f37f…`) wurde NICHT rückwirkend umgeschrieben.
  Readback-Verifikation und kanonische R-S-GPU-Feldpfade
  (`resources.observed.vram_limit_record`/`vram_observed_snapshot`) unverändert.
- **Tests** (`tests/test_learning_readiness_r_repair.py`, +10 Tests, Sektion
  „A-DEVICE"): strenger Fake `_StrictFakeCuda` erzwingt die reale
  Index-Regel der installierten Torch-API (gegen den Quelltext von
  `torch.cuda.set_per_process_memory_fraction`/`_get_device_index` in
  torch 2.15.0+cpu verifiziert: Setter löst OHNE `optional=True` auf →
  indexloses `cuda` wird mit genau der Original-`ValueError` abgelehnt).
  Pflichtfälle abgedeckt: indexless `cuda` + Mock-Index 2 → `cuda:2` beim
  Setter und allen weiteren GPU-APIs; explizites `cuda:1` bleibt 1;
  cpu ruft keine GPU-Auflösung auf; Auflösung wirft/ungültiger Index →
  fail-closed; Setter-/Telemetry-Fehler; Limitinstallation weiterhin VOR
  Source-/Model-/Tensor-Arbeit (Stage-Sentinel); A-DEVICE-2:
  Installationsfehler vor Child-Bericht → Parent `failed`, echter
  Nichtnull-Exit, kein bestätigtes Enforcement; installierter Record →
  korrekter belegter Status; cpu-N/A.

**ECHTE Testbefehle/Ergebnisse** (Interpreter:
`/home/hermes/workspace/.venvs/market-trader-ap3/bin/python`, **Torch
2.15.0+cpu**, CPython 3.14.9 — LOKALE CPU-/Fake-Umgebung, NICHT der Ziel-ROCm):

- RED (unveränderter Code, vor dem Fix): `pytest tests/test_learning_readiness_r_repair.py -k "ad1 or ad2"`
  → **7 failed, 3 passed, 84 deselected (exit 1)**; der Fehler reproduzierte
  den Originalfehler wortgleich: `ValueError: Expected a torch.device with a
  specified index or an integer, but got:cuda`.
- GREEN (nach Fix, gleicher Befehl): **10 passed, 84 deselected, exit 0**.
- Volle Repair-Suite: `pytest tests/test_learning_readiness_r_repair.py -q`
  → **93 passed / 1 skipped, exit 0** (8.79 s; Skip = cuda-gester GPU-Smoke,
  skipped ≠ GPU-Abnahme).
- Haupt-Suite: `pytest tests/test_learning_readiness.py -q` →
  **53 passed / 1 skipped, exit 0** (274.77 s).
- Die historische 83-Test-Zahl ist NICHT frisch ausgeführt und wird nicht
  als aktueller Stand ausgegeben.

**Eindeutige Stand-Info:** Der erste korrigierte öffentliche GPU-Versuch
(`learn1-input-corrected-20270101`) ist **failed** (Exit 2, fail-closed an
diesem Device-Index-Defekt). Es existiert **noch KEINE** Input-Coverage- und
Lern-Abnahme auf echtem Ziel-GPU-Stack (RX 7900 XTX, ROCm **2.9.1+rocm6.3**).
Lokale CPU-/Fake-Belege (2.15.0+cpu) sind KEIN Ziel-GPU-Replay; positive
Fehlerbehandlung ist weder ein erfolgreicher GPU-Limiter noch Modellgüte.

**Vorschlag — genau EIN neuer A/input-Versuch** (nur Vorschlag; braucht
neues ausdrückliches Go, neuen freien privaten Outputpfad, neuen Freigabe-
workflow nach A-CORRECTED-1; der gebrauchte Pfad
`/data/hermes-ai/market-trader/experiments/learn1-input-corrected-20270101`
bleibt unverändert erhalten — keine Retry-Rechte daraus):

- **Neue Code-Hashes (lokal, sha256, Arbeitsbaum nach diesem Fix):**
  - `src/market_trader/learning_readiness.py` =
    `6b08a58e82b61433159044e1fd714e57786fa3031198ff5eefcd544c3b276c70`
  - `scripts/serie1_learning_readiness.py` =
    `72aeed07ee728fab5113ef21d30b817aea57c50c8c081f47f66470de40c1a5ea`
  - unverändert (Bindung wie im letzten Manifest):
    `src/market_trader/cnn_v2_training.py` =
    `7a8ae91aad0942514002c100fd19de0c369d6b4e332cb6fbd157e578587b9dda`
- **Erneut zu prüfende Zielbindungen** (beim Ausführungsgo auf dem Ziel
  neu verifizieren, PC bleibt AUS bis dahin): GPU-Host Nobara `10.10.1.125`
  (RX 7900 XTX, torch 2.9.1+rocm6.3), Interpreter
  `/data/hermes-ai/market-trader/venv/bin/python`, Source-Run
  `/data/hermes-ai/market-trader/experiments/serie1-20261228T085004Z`,
  Array-Cache `/data/hermes-ai/market-trader/array-caches-zscore/candles_ema50`
  (Identität `sha256:f6c6d3e3…`, kein Rebuild), Spec-Rezept
  `candles+ema50` (Signatur
  `sha256:2680d26d…`). **Neuer Outputpfad** (Vorschlag, beim Go als frei
  zu verifizieren, NICHT vorab anlegen):
  `/data/hermes-ai/market-trader/experiments/learn1-input-corrected-20270102`.
- **Caps NICHT erhöht** — der letzte Stand (Wall 900 s / RSS 6144 MiB /
  eigener GPU-Allocator 4096 MiB / Output 256 MiB) dient nur als Referenz
  für eine neue ausdrückliche Entscheidung.argv-Schema wie im letzten
  Manifest (öffentlicher Supervisor-Pfad, `--device cuda`, Seed 0, KEIN
  `--_internal-worker`).
- **Offener Child-/Gesamtjob-Scope (aus dem letzten Manifest erneut
  offengelegt, NICHT still als Gesamtgarantie):** `--max-wall-seconds` /
  `--max-rss-mib` begrenzen nur den supervisierten CHILD; Parent-Vorlauf
  (Source-/Cache-Load, Validierung) und Finalisierung
  (`parent_final`-Persistenz/Readback) laufen NICHT unter dieser harten
  Grenze — es gibt keine geprüfte Gesamtjob-Wall-Garantie. Logs/Modelle/
  Reports zählen gemeinsam ins Output-Budget. Vor Ausführung bewusst
  akzeptieren oder Gesamtjob-Begrenzung klären.

**STOPP** nach diesem Fix-/Testbericht: kein GPU-Host-Wakeup, kein Transfer,
kein neuer echter Versuch, kein Cache-Neubau, kein Shutdown, kein
Commit/Push/Deployment, kein B/C-/EMA-/H-Start ohne separate Freigaben.

## Aktuelles unabhängiges Versuch-Review — 1. Januar 2027: A-DEVICE vorbereiten

**Neuer Qwen-Einstieg: [LEARN1_REPAIR_PLAN.md — A-DEVICE-1–3](LEARN1_REPAIR_PLAN.md).**
Andreas `1588613920589877319` beauftragt nur die Dokumentation, keine neue
Umsetzung oder Ausführung. Das Manifest darunter wurde für genau den
dokumentierten fehlgeschlagenen A-Versuch verwendet; es ist keine offene
Warteposition oder wiederverwendbare Retry-Freigabe.

Original-Parent, Worker-Transkript und Launcher-Log unter privater Basis
`/home/hermes/workspace/var/market-trader/`, dort
`experiments/learn1-input-corrected-20270101/`, unabhängig gelesen:
`failed`/Exit **2**, `child_report=null`, `work_completed=false`, kein
Cap-Kill, keine Input-Coverage und kein Lernbefund. Der finale Fehlerbericht
ist vorhanden und stimmt mit den Prozess-/Logausgängen überein. Das belegt
die Fehlerbehandlung für diesen Fall, keine vollständige GPU-Abnahme.

Strenger synthetischer Test des tatsächlichen `install_vram_limit` reproduziert
die originale Index-Ausnahme; der bisherige Fake akzeptiert indexloses `cuda`,
ein explizites synthetisches `cuda:2` passiert die strenge Regel. Lokale
Indexregel-Probe: **Torch 2.15.0+cpu**; echter Zielversuch dokumentiert mit
**2.9.1+rocm6.3**. Kein neuer Ziel-Replay oder GPU-Fit im Review.

**Einordnung:** AMD RX 7900 XTX/ROCm bleibt die Plattform. PyTorch nutzt auch
dort `torch.cuda`; nicht auf NVIDIA wechseln. Intern das tatsächlich aktive
indexierte Torch-Gerät verwenden, keine GPU-0-Hardcodierung und keine
Ableitung aus sysfs-card-Nummern. Öffentliche CLI bleibt `--device cuda`.

Zusätzlich ist `supervision.vram_enforcement` im Fehlerbericht noch pauschal
als installiert beschrieben, obwohl die Ressourcenfelder korrekt fehlen.
Künftigen Status aus Evidenz ableiten oder als nicht nachgewiesen kennzeichnen;
Originalbericht erhalten. Ausführliches Review:
`reviews/learn1-a-corrected-attempt-review-20270101.md` relativ zur Basis oben.

Nach kleinem Fix und unabhängigen Tests nur neues A-Manifest vorlegen und
STOPP. Ein weiterer Versuch braucht ein neues Go/neuen Outputpfad. Keine
größeren Caps, Modell-/LR-/Normalisierungsänderungen und kein B/C-Autostart.

## Historisches Freigabemanifest A-CORRECTED-2 — für den fehlgeschlagenen Versuch verwendet

**Maßgebliches Freigabemanifest** für genau einen echten öffentlichen `input`-Lauf
(A-CORRECTED-2). Supersedes die ältere Platzhalter-Skizze unten. Belege: bereits
erhobene **Read-only**-Zielverifikation (PC bleibt **aus** — kein Wakeup); volle
Code-Hashes lokal. Keine Reparatur/kein Training/kein Run/kein Commit aus diesem
Manifest. **Die damalige Freigabe wurde für den unten dokumentierten Versuch
verwendet; kein weiteres Run-Go und kein automatisches Wiederholen.**

### 1. Zielhost + absolute Pfade (verifiziert, read-only)
- **GPU-Host:** Nobara, `10.10.1.125` — GPU RX 7900 XTX (sysfs card1 total
  `25753026560` B ≈ 24 GiB, used ~`174436352` B ≈ frei bei letzter Prüfung);
  `torch 2.9.1+rocm6.3`, `torch.cuda.is_available()=True`, Device-Name „AMD Radeon Graphics".
- **Repo (PC):** `/home/hermes-ai/workspace/repos/market-trader`
- **Interpreter:** `/data/hermes-ai/market-trader/venv/bin/python` (Python 3.14.10)
- **Source-Run:** `/data/hermes-ai/market-trader/experiments/serie1-20261228T085004Z`
- **Array-Armcache (konkret):** `/data/hermes-ai/market-trader/array-caches-zscore/candles_ema50`

### 2. Genau EIN neuer absoluter Outputpfad (ohne Platzhalter; NICHT vorab anlegen)
- `/data/hermes-ai/market-trader/experiments/learn1-input-corrected-20270101`
- Die CLI erzeugt diesen Ordner selbst (`--output-dir … exist_ok=False`, fail-closed
  gegen Überschreiben). **Launcher/Parent darf ihn NICHT vorher anlegen.** Bestehende
  Verzeichnisse nicht löschen.

### 3. Vollständige Code-/Spec-/Cache-Identitäten
- **Code (sha256, vollständig; HEAD `dab704333be0684e1c3c76d68e0169c51b3ed620` +
  uncommitteter reparierter Arbeitsbaum maßgeblich — Commit-ID allein reicht nicht):**
  - `src/market_trader/learning_readiness.py` =
    `076e928f8f54410507ffb67dd8da83ed4d334bb36c6a8c1420709b678c68dbc5`
  - `scripts/serie1_learning_readiness.py` =
    `23817e98ed45de11364ef62f13bd73ca2cee86971c48e671089cf61615143205`
  - `src/market_trader/cnn_v2_training.py` =
    `7a8ae91aad0942514002c100fd19de0c369d6b4e332cb6fbd157e578587b9dda`
  - Auf dem Ziel per sha256-Abgleich binden (**MATCH erforderlich**) vor dem Run.
- **Spec (Rezept `candles+ema50`):** `n_candles=8`, `horizon_bars=2`, `volume=False`,
  `ema_periods=(50,)`, `normalization=train-only-zscore`, `min_history=50`
  (Harness `_SPEC_BASE` + `ARM_CANDLES_EMA50`; die spec_signature wird beim
  Cache-Open gebildet/verifiziert — strikte Cache-Trust bleibt aktiv).
- **Cache-Identität:** `sha256:f6c6d3e35ac6e12c22b9430241329be5a0fb96d8d4f9c18b9d888eea7475b498`,
  `numeric_semantic_version=v2-numeric-train-zscore-2026-12`, splits
  train=18496 / validation=6192 / excluded=0 / total=24688. **Kein** Rebuild/Überschreiben.

### 4. Vollständiger argv des öffentlichen Runners (alle Pflichtargs; keine internen Worker-Flags)
```
/data/hermes-ai/market-trader/venv/bin/python scripts/serie1_learning_readiness.py \
  --stage input \
  --source-run /data/hermes-ai/market-trader/experiments/serie1-20261228T085004Z \
  --array-cache-dir /data/hermes-ai/market-trader/array-caches-zscore/candles_ema50 \
  --output-dir /data/hermes-ai/market-trader/experiments/learn1-input-corrected-20270101 \
  --device cuda --seed 0 \
  --max-wall-seconds 900 --max-rss-mib 6144 --max-vram-mib 4096 --max-output-bytes 268435456
```
(cwd = Repo auf dem Ziel; `PYTHONPATH=src`; **KEIN** `--_internal-worker`, kein `all`,
kein CPU-Fallback, kein Auto-Retry. Der öffentliche Pfad supervised den Child selbst.)

### 5. Budgetvorschlag + Child- vs. Gesamtjob-Grenzen (fehlende Durchsetzung offengelegt)
- **Vorschlag (erneuernd zu bestätigen):** Wall **900 s** / RSS **6144 MiB** /
  eigener Torch-GPU-Allocator **4096 MiB** / Output **268435456 Bytes (256 MiB)**.
- **Child-Grenzen:** `--max-wall-seconds` / `--max-rss-mib` / `--max-vram-mib` /
  `--max-output-bytes` begrenzen den **supervisierten Child** (Wall+RSS via
  `performance_probe.supervise`; VRAM via eigenes `set_per_process_memory_fraction`
  + Grenzchecks; Output über das Together-Budget).
- **Gesamtjob (inkl. Vorlauf + Finalisierung) — OFFENER PUNKT, nicht beschönigt:**
  Der **Parent** selbst macht Source-/Cache-Load, Validierung + die finale
  `parent_final`-Persistenz/Readback — das läuft **NICHT unter einer harten
  Wall-/RSS-Grenze durch diese Flags.** Es gibt **keine geprüfte Gesamtjob-Wall-
  Garantie**; Vorlauf + Finalisierung können die 900-s-Child-Grenze überschreiten.
  Als **offener Punkt** führen (keine still zusätzliche Laufzeit behaupten).
  Logs/Modelle/Reports zählen gemeinsam in das 256-MiB-Output-Budget.

### 6. Erwartete Artefakte, Abnahmekriterien, Stopppunkte (A-CORRECTED-2–4)
- **Artefakte:** `learning_readiness.json` (Child, ausdrücklich **vorläufig**),
  `learning_readiness.parent_final.json` (finaler Parent-Abschluss, Format
  `market-trader.learning-readiness.parent-final.v1`), Worker-Transkript-Log, neue
  privada Artefakte; Original-A-/H-Artefakte unverändert.
- **Abnahme (A-CORRECTED-3, getrennt vom Lernverdict):** realer Prozess-Exit +
  letzter Arbeitsstand; **voller** Parent-Readback == zurückgegebener Abschluss
  (type-strict); Bild-Coverage (Parent `probe_coverage`; Child
  `child_report.measurements.image_probe_coverage`) mit
  `geometric_probes_counted==16` + `complete==true` (oder explizite inconclusive-
  Missing-Coverage-Liste — alter 9/16-Befund nicht umdeuten); echter installierter
  Limiter unter `resources.observed.vram_limit_record` (status `installed`,
  `enforced=true`, Device-Match, Cap konsistent) + `vram_observed_snapshot`
  (allocated/reserved/peaks, OWN-Allocator); Identitäten an Source/Cache/Spec
  gebunden. `execution_status`/Exit/Coverage/Ressourcen **getrennt** vom Lernverdict;
  A bleibt `learning_readiness_passed=null` + `ema_ablation_auto_unlock=false`
  (selbst ein guter A-Run beweist nur den Input-/Messpfad, nicht Lernen).
- **Stopppunkte:** Cap-/technischer Fehler → echter Nichtnull-Exit + Teilbelege,
  **kein** Erfolgssiegel; unvollständige Bild-Coverage → reguläres `inconclusive`
  + **STOPP** zum Review (kein Auto-B/Weiterversuch); Finalisierungsfehler hat
  Vorrang. **Nach A-Auswertung STOPP** — kein automatisches B/C, kein EMA-Sweep,
  kein Deployment, kein Commit/Push, kein Shutdown. B erst separat (Tiny-Fit + zwei
  Kontrollen) mit eigenem Manifest/Freigabe.

### Verbleibende offene Punkte / Blocker
- **Gesamtjob-Grenze fehlt** (siehe 5): Vorlauf/Finalisierung ohne harte Wall-Grenze —
  vor dem Run entweder bewusst akzeptieren oder eine Gesamtjob-Begrenzung klären.
- **VRAM-Enforcement** ist nur auf echtem cuda prüfbar (Dev-Box CPU; GPU-Skip ist keine
  GPU-Abnahme) — der echte Run muss es real nachweisen.
- **Run-Go:** Dieses Manifest braucht Andreas' ausdrückliche Freigabe (A-CORRECTED-2).

---

## A-CORRECTED-2 — Ausführung (fail-closed an R2-VRAM-Device-Index-Defekt; 1. Januar 2027)

**Run-Go erteilt → genau EIN öffentlicher `input`-Lauf** (`proc_449d3bc200cc`) nach
Manifest. PC geweckt; Code sha256-gebunden gesynct (**MATCH** zum Manifest:
`076e928f…`/`23817e98…`/`7a8ae91a…`); Preflight GRÜN (cuda True, 28 GB RAM, /data
376 GB, kein cgroup-Limit, kein Job); Launcher ohne vorab-`mkdir`, Output-Pfad
`…/learn1-input-corrected-20270101` (CLI legte ihn an). Spec-signature gebunden:
`sha256:2680d26dd19cbb001aa866b5bd6968633a341dd722fd9dddb7be6f3aeb4e3fe3`.

**Ergebnis: `execution_status=failed`, `exit_code=2` (technischer Fehler),
`passed=null`, `ema_ablation_auto_unlock=false` — KEIN Erfolgssiegel.** Cause
(worker_transcript): „VRAM limit installation/verification FAILED on cuda: ValueError:
Expected a torch.device with a specified index or an integer, but got:cuda — failing
closed BEFORE any stage work". **Root-Cause:** R2 `install_vram_limit` übergibt ein
**ohne Index stehendes „cuda"** an `torch.cuda.set_per_process_memory_fraction`, das
auf echtem torch einen **indexierten Device (`cuda:0`)/Integer** verlangt. Der
synthetische `_FakeCuda`-Allocator erzwang diese Index-Regel nicht → Defekt erst auf
echtem cuda sichtbar (wie bei den früheren Device-/Placement-Bugs).

**Fail-closed-Disziplin griff korrekt:** Abbruch **vor** jeder Stage-Arbeit, echter
Nichtnull-Exit (2), **kein** Erfolgssiegel; R3/S2 funktionierten — `parent_final.json`
(Format `…parent-final.v1`) mit `on_disk_readback_matches=true`, `child_report_state
"absent"`, `work_completed false`, ehrlichen `missing_measurements`
(`vram_limit_record`/`vram_observed_snapshot`/`child_resources_block`),
`probe_coverage "missing"` (nie erfunden), `identities` an Source-run +
spec-signature gebunden.

**Status gemäß A-CORRECTED-4: kein Auto-Codefix, kein zweiter Versuch, kein größerer
Cap ohne erneute konkrete Entscheidung.** Befund + small-fix-Option (Device vor
`set_per_process_memory_fraction` auf `cuda:0`/Integer normalisieren + synthetischer
Test, der die Index-Regel echtnah prüft) an Andreas zur Entscheidung. Artefakte
privat gesichert: `var/market-trader/experiments/learn1-input-corrected-20270101/`
(parent_final.json, worker_transcript.log, .log). PC wieder runtergefahren +
verifiziert (No-Idle). **STOPP — warte auf Andreas' Entscheidung.**

---

## A-CORRECTED-1 Ergebnisse — konkretes verifiziertes Manifest (Hauptagent, 1. Januar 2027)

**A-CORRECTED-1 (Manifest-Vorbereitung) durchgeführt — Ergebnisse:** HEAD `dab7043`
+ uncommitteter reparierter Arbeitsbaum maßgeblich; Code-Hashes erfasst
(`learning_readiness 076e928f…`, `serie1_learning_readiness 23817e98…`,
`cnn_v2_training 7a8ae91a…`). Zielzustand auf Nobara **GRÜN verifiziert**: GPU
(RX 7900 XTX card1 ~24 GiB frei), torch 2.9.1+rocm6.3/`cuda=True`, RAM 28 GB,
/data 376 GB, kein cgroup-Limit, keine konkurrierenden Jobs, Interpreter
`/data/hermes-ai/market-trader/venv/bin/python` (Py 3.14.10). Pfade verifiziert:
Source-Run `…/experiments/serie1-20261228T085004Z`; Array-Cache
`…/array-caches-zscore/candles_ema50` (Identität `sha256:f6c6d3e3…`, semver
`v2-numeric-train-zscore-2026-12`, strikter Trust aktiv, kein Rebuild). Konkretes
Manifest (reale argv + Budget 900 s / 6144 / 4096 / 256 MiB) liegt in der
„Korrigiertes A/input-Manifest"-Subsektion unten. **Status:** Manifest + offene
Fragen fertig — **A-CORRECTED-2 (echter GPU-Input-Lauf) wartet auf Andreas'
separates Go.** PC wieder runtergefahren + verifiziert (No-Idle in der
Freigabe-Pause).

---

## Aktuelle Folgeentscheidung — 1. Januar 2027: A-CORRECTED vorbereiten

Andreas `1588577328206839950`: nächsten Schritt konsumierbar dokumentieren,
keine Ausführungsfreigabe. Maßgeblicher Ablauf:
[CNN_LEARNING_READINESS_PLAN.md — A-CORRECTED-1–4](CNN_LEARNING_READINESS_PLAN.md).
R-S1/R-S2 im geprüften synthetischen Umfang erledigt, nicht erneut reparieren.

Neuer eigener Review-Nachweis: Repair-Suite **83 passed / 1 skipped in 9.22 s**,
Exit 0. Zusätzliche unabhängige Aufrufe bestätigen: tatsächlicher Parent-
Builder→Validator akzeptiert konsistente CUDA-förmige Metadaten; vollständiger
Readback verweigert jeweils einzelne Ressourcen-, Cache-Identitäts- und Cap-
Änderungen. Keine GPU-Allokationen oder Fits. Weitere historische 81-/53-
Testgruppen wurden in diesem letzten Review nicht erneut ausgeführt.

Private Review-Basis `/home/hermes/workspace/var/market-trader/`, dort
`reviews/learn1-rs-followup-review-20270101.md`. Im geprüften Bestand weiterhin
kein korrigierter A-Lauf nachgewiesen. Das Manifest darunter ist ein Vorschlag;
Zielinterpreter, Source-/Cache-/neuer Outputpfad und aktuelle Codeidentität
müssen vor Ausführung konkret verifiziert und Caps neu bestätigt werden.

Manifest-Präzisierung: Parent-Coverage steht unter `probe_coverage`, der
detaillierte Messwert unter `child_report.measurements.image_probe_coverage`.
Nach separat genehmigtem A echte Coverage/GPU-/Finalbericht-Evidenz prüfen und
stoppen; B erst nach eigenem Go. Kein neuer Lern-/Underfitting-/EMA-Befund.

## LEARN-1R-S ABGESCHLOSSEN + unabhängig abgenommen — 1. Januar 2027 (Hauptagent)

**Der unten beschriebene Review-Befund (R-S1/R-S2) ist jetzt implementiert +
UNABHÄNGIG VERIFIZIERT** (eigene Parent-Testläufe von Roundtrip + Mutationen, S3):

- **S1** GPU-Report-Schema: `_validate_final_parent_proof` liest nur den
  verbindlichen Parent-Pfad `resources.observed.vram_limit_record` (+`vram_observed_snapshot`)
  via `_validate_gpu_limiter_binding` (install+enforced, Device-Match, Cap konsistent,
  OWN-Allocator-Semantik, Pflicht-Messfelder); kein Shadow-Pfad, CUDA-Check gestärkt.
  Producer-Consumer-Test: echter Builder→Persistenz/Readback→Validator mit
  CUDA-förmigem synthetischem Child (nur JSON, keine GPU-Allokation).
- **S2** vollständiger Final-Readback: `_verify_final_readback` prüft den VOLLEN
  verbindlichen Inhalt (type-strict `_binding_content_equal`: bool≠int, 4096≠4096.0,
  fehlend≠null, keine Float-Toleranz); 20 Einzel-Mutationen alle verweigert; echter
  Fake-Child-Subprozess beweist saved==returned.
- **Grenzen**: nur die 3 Harness-Dateien; `performance_probe`/`cnn_v2_model`/
  `v2_array_cache`/`cnn_v2_training` 0-Diff vs HEAD; `LEARN1_RESULTS.md` vom Kind
  unangetastet; vorbestehende Fixes bewahrt; keine echten Fits/GPU/Runs/Commits.
- **Eigene Testläufe (alle exit 0)**: Repair **83 passed / 1 skipped** (47 + 36 neue),
  Regressionen **81 / 4 skipped**, bestehende LEARN-Suite **53 / 1 skipped**. Graphify 6050.

**Getrennte Gates (wichtig):** Synthetische Reparatur-Tests ≠ unabhängige Abnahme
≠ **echter** A-/GPU-Lauf. R-S ist **kein** Lern-/GPU-Nachweis; `A-CORRECTED` bleibt
ein **Vorschlag** (Manifest unten, **nicht gestartet**; separate Freigabe nötig).
Die pauschale R1–R5-/LEARN-1A-Abnahme bleibt **eingeschränkt** (kein Vollnachweis).

**Datums-/Commit-Klärung:** „26.11.2026" im historischen Abschnitt bleibt
**ungeklärt** (R1–R5 lief tatsächlich 31.12.2026→01.01.2027). Commit-Status:
`35bf8df` **gepusht** (remote verifiziert), `dab7043` **nur lokal**, R-S-Code
**uncommittet**. Kein Push aus diesem Paket abgeleitet.

### Korrigiertes A/input-Manifest (Vorschlag — NICHT gestartet; separate Freigabe nötig)

**„LEARN-1A-CORRECTED"** — erneuter Input-Stage-Lauf auf echtem GPU mit dem jetzt
vollständig reparierten Harness (R1–R5 + R-S1/S2). Nur ein Vorschlag; **kein**
automatischer Start; erfordert PC + explizite Freigabe (Budget/Caps neu bestätigen).

- **Ziel/Host:** Nobara `10.10.1.125` (RX 7900 XTX, torch 2.9.1+rocm6.3), ap3-style
  venv; `--device cuda`, `--seed 0`, Arm `candles+ema50` (n_candles=8, horizon_bars=2,
  ema_periods=(50,)).
- **Pfade:** genau EIN neuer privater Output-Pfad `var/market-trader/experiments/learn1-input-<new-ts>Z/`
  (Originalrun `learn1-input-20261231T145714Z` bleibt unangetastet). Code-Identitäten
  (sha256 der reparierten `learning_readiness.py` + `serie1_learning_readiness.py`) im Bericht.
- **Source/Cache:** derselbe verifizierte Serie-1-Source-Run + derselbe gebaute
  eligible-Granularitäts-Array-Cache (Identität bei Open erneut geprüft, **kein** Rebuild).
- **Proband-Umfang:** 16 eligible-TRAIN-Beispiele, tensor-verifizierte begrenzte
  Bildperturbation (jetzt mit **echtem** `image_probe_coverage` via R1), Branch-Probes,
  4 Invariance-Controls.
- **Caps (zur Neubestätigung; Referenz alt, KEINE wiederverwendbare Freigabe):**
  Wall 900 s / RSS 6144 MiB / eigener GPU-Allocator 4096 MiB (jetzt **echt** installiert
  via `set_per_process_memory_fraction` + Grenzchecks) / Output 256 MiB.
- **Erwartete neue Abschlussfelder:** `learning_readiness.parent_final.json` mit
  `finalization_verified.on_disk_readback_matches=true` (voller Inhalt via S2),
  `resources.observed.vram_limit_record.status='installed'` + beobachtete
  allocated/reserved/peak-Snapshots (OWN-Allocator), Parent-Summary `probe_coverage`
  und `child_report.measurements.image_probe_coverage`
  mit `geometric_probes_counted==16` + `complete==true` (oder explizite inconclusive-
  Missing-Coverage-Liste), Supervision-Block mit realem Child-PID/Exit-Ursache,
  Identitäten an Source/Cache/Spec gebunden.
- **Stopppunkte:** beliebiger Cap-Treffer → Exit 3 mit Teilbelegen + **KEIN** Erfolgs-
  siegel; unvollständige Bild-Coverage → versiegelte `inconclusive` + STOPP zum Review
  (kein Auto-B); `ema_ablation_auto_unlock` bleibt strikt `false`.
- **Ehrlichkeit:** synthetische GPU-förmige Metadaten dürfen nicht als diese
  Hardwaremessung ausgegeben werden; ein echter A-Lauf muss das zusammengeführte Schema
  + den finalen Plattenbericht samt wirksamem GPU-Limit real bestätigen.

---

## Aktueller Review-Nachtrag — 1. Januar 2027: R-S vor voller Repair-Abnahme

**Die pauschale R1–R5-Abnahme darunter ist durch dieses spätere Review
eingeschränkt.** Aktueller Qwen-Einstieg:
[LEARN1_REPAIR_PLAN.md — R-S1–R-S3](LEARN1_REPAIR_PLAN.md).
Andreas `1588554708812046458` beauftragt die Vorbereitung als Dokumentation,
keine neue Umsetzung oder Ausführung.

Eigener neuer Testlauf am Stand `dab7043`/Implementierung `35bf8df`:
`tests/test_learning_readiness_r_repair.py` **47 passed / 1 skipped in 8.46 s**,
Exit 0. Der Skip belegt keine echte GPU-Abnahme. Die weiteren unten genannten
Regressionen/Vollsuiten bleiben ihrer damaligen Prüfung zugeordnet und wurden
in diesem Review nicht alle nochmals ausgeführt.

Zwei Restfehler mit tatsächlichem Builder/Validator bzw. Readback-Helper
synthetisch reproduziert (Probe Exit 0; keine GPU-Arbeit, kein Source-Load/Fit):
1. **R-S1:** Parent schreibt `resources.observed.vram_limit_record`, das Gate
   sucht `resources.vram_limit`. Ein vom Builder erzeugter CUDA-förmiger
   Abschluss mit enthaltenem installierten Limiter wird abgewiesen. Das ist
   eine Schemaübergabe-Lücke, kein behaupteter realer Allocator-Fehler.
2. **R-S2:** Veränderte Ressourcenmessung und falsche Cache-Identität werden
   von der dünnen Header-Readback-Prüfung akzeptiert. Vollständigen finalen
   Inhalt schützen; einzelne Evidenzmutationen müssen RED→GREEN abgedeckt sein.

Private Review-Basis `/home/hermes/workspace/var/market-trader/`, dort
`reviews/learn1-r-review-20270101.md`. Im vorliegenden Dokument/Artefaktbestand
ist weiterhin **kein korrigierter A-/GPU-Lauf nachgewiesen**; A-CORRECTED nur
als Vorschlag. Falls zusätzliche Ausführung existiert, erst deren exakten Pfad,
Exit-/Parent-Bericht und Messdaten aufnehmen, nicht aus Tests einen Run ableiten.

Datumsangabe 26.11.2026 im historischen Umsetzungsabschnitt ist **ungeklärt**,
kein verlässlicher aktueller Ausführungsnachweis. Lokale Commits `35bf8df` und
`dab7043` wurden gesehen; Push-Erfolg wurde in diesem Review nicht geprüft.
Nach R-S-Umsetzung unabhängige Abnahme/STOPP; echte A-/B-/C-Jobs separat freigeben.

## Historische Abnahme LEARN-1R + Commit-Stand — 1. Januar 2027 (durch Review oben eingeschränkt)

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

## LEARN-1R Umsetzungsstand — 26. November 2026 (historische Datumsangabe ungeklärt; Qwen, Umsetzungsfreigabe «führe Learn-1 Ergänzungen aus»)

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