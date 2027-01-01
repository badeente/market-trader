# LEARN-1R — begrenztes Reparaturpaket für Qwen vor weiterem Training

## Aktueller Qwen-Auftrag — 1. Januar 2027: A-DEVICE-1–3

Andreas, Discord `1588613920589877319`: nächste Schritte nach dem gescheiterten
A-CORRECTED-Versuch konsumierbar dokumentieren. **Nur Dokumentationsauftrag;
Umsetzung und neuer Run benötigen getrennte ausdrückliche Freigaben.**
Nach Umsetzungs-Go nur das kleine Device-/Reporting-Paket unten bearbeiten,
mit synthetischen Tests nachweisen und zur unabhängigen Abnahme STOPP.
Kein automatischer Wiederholungsversuch, kein B/C und keine größere Reparatur.

### Verifizierter Ausgangspunkt und unveränderter AMD-Stack

- Ein echter öffentlicher `input`-Versuch ist erfolgt:
  `learn1-input-corrected-20270101`, finaler Parent `failed`/Exit **2**,
  `child_report=null`, `work_completed=false`, Coverage fehlend,
  `learning_readiness_passed=null`, `ema_ablation_auto_unlock=false`.
  Abbruch während der Limiter-Installation vor den Input-Messungen, nicht wegen
  bewiesener RAM-/VRAM-Überschreitung und nicht als negativer Lernbefund.
- Original-Parent/Worker-/Launcher-Logs liegen privat unter
  `/home/hermes/workspace/var/market-trader/experiments/learn1-input-corrected-20270101/`.
  Unabhängiges Review: `reviews/learn1-a-corrected-attempt-review-20270101.md`
  relativ zur privaten Basis `/home/hermes/workspace/var/market-trader/`.
- `install_vram_limit` reicht ein indexloses `torch.device('cuda')` an den
  Allocator-Setter weiter. Originalfehler: `Expected a torch.device with a
  specified index or an integer, but got:cuda`. Der Fake-Allocator setzte
  diese API-Regel nicht durch. Dieselbe Fehlerklasse wurde am echten Helper
  mit strengerem Fake reproduziert; explizites synthetisches `cuda:2` funktionierte.
- **Hardware bleibt AMD RX 7900 XTX mit ROCm/HIP.** `torch.cuda`/`cuda` sind
  hier die PyTorch-API-Namen, keine Auswahl einer NVIDIA-GPU. Keine CUDA-
  Treiberinstallation, kein Torch-/ROCm-/OS-Wechsel und kein CPU-Fallback.
- Die unabhängige lokale Indexregel-Probe lief mit **Torch 2.15.0+cpu**; der
  echte Zielversuch ist als **2.9.1+rocm6.3** dokumentiert. CPU-/Fake-Beleg
  nicht als echten Ziel-GPU-Replay ausgeben. R-S-Schema-/Readback-Fixes erhalten.

### Dateiscope und Vorgehen

`AGENTS.md`/Graphify-first und aktuellen Arbeitsbaum zuerst prüfen. Bestehende
uncommittete Änderungen inventarisieren und bewahren. Nach Umsetzungs-Go:
- `src/market_trader/learning_readiness.py`: kleine interne Geräteauflösung,
  `install_vram_limit`, unmittelbar betroffene Geräte-/Counter-Verdrahtung.
- `scripts/serie1_learning_readiness.py`: ausschließlich ehrliche Anzeige der
  konfigurierten versus nachgewiesenen VRAM-Durchsetzung im Parent-Bericht.
- `tests/test_learning_readiness_r_repair.py` bzw. eng begrenzte neue Tests;
  aktuelle Ergebnis-/Statusdoku.

Trainer, Modell, Rezept, Targets, Lernrate, Normalisierung, Sample-Auswahl,
Perturbationsgrenzen, geteilter Supervisor, Caches und historische Artefakte
unverändert lassen. Größerer Scope ist eine neue Entscheidung, kein Nebenfix.

### A-DEVICE-1 — implizites CUDA-Gerät intern korrekt auflösen

- [ ] Die öffentliche CLI bleibt bei `--device cuda`/`cpu`. **Nicht** als
  Workaround `--device cuda:0` empfehlen: die aktuelle CLI erlaubt diesen Wert
  nicht. Keine neue Device-/Backend-Auswahl zur Umgehung des Fehlers einführen.
- [ ] Ein indexloses CUDA-Device vor Limiter-/Model-/Tensorarbeit auf den
  tatsächlichen aktuellen **Torch-Geräteindex** auflösen, beispielsweise über
  das injizierbare CUDA-Backend und dessen `current_device()`. Eine explizite
  Indexangabe intern erhalten; sie darf nicht durch den aktuellen Index ersetzt
  werden. Nicht GPU 0 fest verdrahten und nicht sysfs `card1` auf `cuda:1` abbilden.
- [ ] Aufgelöstes indexiertes Device konsistent für Properties, Allocator-
  Setter, Peak-Reset, aktuelle/Peak-Counter und Model-/Tensoreingaben verwenden.
  Keine globale Umschaltung eines fremden Jobs oder Installation anderer Treiber.
  Rohanforderung und tatsächlich aufgelöstes Device getrennt nachvollziehbar
  berichten; `resolved_device` darf nicht wieder nur indexlos `cuda` behaupten.
- [ ] CPU-Pfad unverändert/ehrlich N/A. Nicht verfügbare, fehlerhafte oder
  ungültige aktuelle Geräteauflösung fail-closed vor Stage-Arbeit stoppen,
  nicht still auf CPU/Index 0 ausweichen. Bestehende Caps und Allocator-Semantik
  unverändert; echte Device-API-Ausnahmen nicht verschlucken.
- [ ] **RED→GREEN am tatsächlichen Helper/öffentlichen Request-Typ:** strenger
  Fake lehnt indexlose Setter-Argumente wie die Ziel-API ab. Mit aktuellem
  Mock-Index **2** muss `cuda` nach Fix als explizites `cuda:2` beim Setter und
  den weiteren GPU-APIs ankommen; unveränderter Code muss den Originalfehler
  reproduzieren. Keine großzügigere Fake-Regel zum Grünmachen.
- [ ] Weitere Pflichtfälle: explizites `cuda:1` bei aktuellem Mock-Index 2
  bleibt 1; CPU ruft keine GPU-Auflösung auf; Auflösung wirft/ungültiger Index;
  Setter-/Telemetry-Fehler; Limitinstallation weiterhin vor Model-/Tensor-
  Allokationen. Keine echten Markt-Fits oder OOM-Stresstests aus Unit-Tests.

### A-DEVICE-2 — Limiter-Status im Fehlerbericht nicht als installiert ausgeben

- [ ] Der fehlgeschlagene Original-Parent enthält im Feld
  `supervision.vram_enforcement` noch pauschal den Text, der Limiter sei vom
  Child installiert worden. Konfigurierte Methode ist kein Installationsbeleg.
- [ ] Text/Felder aus tatsächlicher Evidenz ableiten oder ausdrücklich als
  **konfigurierte Methode, nicht nachgewiesen** kennzeichnen. Bei fehlendem
  Child-/Installationsdatensatz `not_verified`/fehlend sagen, weder Erfolg noch
  eine aus Abwesenheit erfundene präzise Fehlerphase behaupten. Vorhandenes
  originales Worker-Fehlerlog erhalten. Installiert/nachgewiesen nur bei
  passendem echten Ressourcenrecord; CPU bleibt N/A.
- [ ] Regression: Installationsfehler vor Child-Bericht → Parent fehlgeschlagen,
  echter Nichtnull-Exit, kein bestätigtes Enforcement; installierter Record
  → korrekter belegter Status; CPU-N/A. Vollständigen Readback und die
  kanonischen R-S-GPU-Feldpfade nicht schwächen. Original-Fehlerbericht nicht
  rückwirkend umschreiben, sondern erst zukünftige Ausgaben korrigieren.

### A-DEVICE-3 — unabhängige Abnahme, neues Manifest und STOPP

- [ ] Neue Index-/Status-Tests RED→GREEN und bestehende Repair-/Gate-/Readback-
  Tests mit echten Commands, Interpreter, Exitcodes und Skips dokumentieren.
  Lokal/CPU/Fake versus Ziel-ROCm-Version explizit unterscheiden. Historische
  83-Testzahl nicht als frisch ausgeführtes Ergebnis kopieren.
- [ ] Parent muss Indexregel und Nichtnull-Indexfall sowie Fehlerstatus selbst
  nachstellen; relevante bestehende Trainer-/Array-/Normalisierungsregressionen
  angemessen prüfen. Testbudgets vorab festlegen, Timeouts ehrlich melden.
  Graphify nach Codeänderungen aktualisieren; Scope-/Artefaktinventar prüfen.
- [ ] `LEARN1_RESULTS.md` um Fix und reale Testbelege ergänzen. Stand klar:
  erster korrigierter GPU-Versuch **failed**, noch keine Input-Coverage-/Lern-
  Abnahme. Positive Fehlerbehandlung nicht als erfolgreichen GPU-Limiter oder
  als Modellgüte verkaufen. Frühere Manifeste/Abnahmen historisch einordnen.
- [ ] Nach Abnahme genau **einen neuen A/input-Versuch nur vorschlagen**:
  neue konkrete Codehashes, erneut geprüfte Source-/Cache-/Zielbindungen und
  ein neuer freier privater Outputpfad. Der schon benutzte Pfad
  `/data/hermes-ai/market-trader/experiments/learn1-input-corrected-20270101`
  bleibt unverändert erhalten. Seine Freigabe wurde für den dokumentierten
  Versuch genutzt; daraus kein Retry-Recht ableiten.
- [ ] Caps nicht erhöhen: alte 900 s / 6144 MiB RSS / 4096 MiB eigener GPU-
  Allocator / 256 MiB Output sind Referenz für eine neue ausdrückliche
  Entscheidung. Offenen Child-/Gesamtjob-Scope aus dem letzten Manifest
  erneut offenlegen, nicht still als Gesamtgarantie ausgeben.
- [ ] **Nach Fix/Testbericht/Manifestvorschlag STOPP.** Kein GPU-Host-Wakeup,
  Transfer, neuer echter Versuch, Cache-Neubau, Shutdown, Commit/Push oder
  Deployment ohne passende separate Freigabe. Kein B/C-/EMA-/H-Start.
  Ein später genehmigter A-Rerun benutzt den bestehenden öffentlichen
  Supervisorpfad, keinen internen Worker und keinen ungeschützten Zusatz-Smoke.

## Vorheriger Übergang — 1. Januar 2027: A-CORRECTED statt erneuter Reparatur

Die beiden R-S-Befunde sind im zuletzt unabhängig geprüften synthetischen
Umfang behoben: **83 passed / 1 skipped in 9.22 s**, Exit 0; Parent-Builder→
Validator positiv, einzelne Ressourcen-/Cache-/Cap-Mutationen negativ geprüft.
Keine weitere R1–R5-/R-S-Reparaturrunde für diese Befunde beginnen.

**Aktueller Qwen-Vertrag: [CNN_LEARNING_READINESS_PLAN.md — A-CORRECTED-1–4](CNN_LEARNING_READINESS_PLAN.md).**
Andreas `1588577328206839950`: nur nächste Schritte dokumentieren. Zuerst ein
konkretes Manifest vorlegen, dann separate Ausführungsfreigabe abwarten; nach
genau einem genehmigten A/input-Run unabhängig auswerten und STOPP vor B.
Synthetische Abnahme ist weder echter GPU-Lauf noch Lernnachweis. Die folgenden
Reparaturabschnitte bleiben historische Verträge, keine offenen Neubauaufträge.

## LEARN-1R-S — vorheriges Folgepaket nach dem Repair-Review

**Vorrangiger Qwen-Einstieg, 1. Januar 2027.** Andreas, Discord
`1588554708812046458`, beauftragt diesen Dokumentationsnachtrag. **Keine
Implementierungs-, Run-, Installations-, Transfer-, Commit-/Push- oder
Deployment-Freigabe daraus ableiten.** Umsetzung braucht ein eigenes Go.
Danach ausschließlich **R-S1–R-S3** liefern und zur unabhängigen Prüfung stoppen.

R1–R5 sind inzwischen implementiert und fokussiert getestet. **Nicht das ganze
Reparaturpaket erneut bauen.** Die dokumentierte pauschale Abnahme ist durch
zwei nachgestellte Übergabefehler eingeschränkt. Neuer korrigierter A-/GPU-Run
ist in den vorliegenden Artefakten nicht nachgewiesen; `A-CORRECTED` bleibt ein
Vorschlag, kein Lernresultat. Aktueller Befund: [LEARN1_RESULTS.md](LEARN1_RESULTS.md).

### Ausgangspunkt und begrenzter Dateiscope

Geprüfter Stand: `35bf8df` (Implementierung), `dab7043` (Doku). Vor Bearbeitung
aktuellen HEAD/Status und tatsächliche Bytes erfassen, nicht still auf diese
Commits zurücksetzen. `AGENTS.md`/Graphify-first weiter beachten. Bestehende
Perturbations-, Allocator-, Trust-, Spawn- und A+B-Gate-Fixes erhalten.

Primärer Scope nach Umsetzungs-Go:
- `scripts/serie1_learning_readiness.py`: `_build_parent_final`,
  `_verify_final_readback`, finaler Persistenzpfad.
- `src/market_trader/learning_readiness.py`: `_validate_final_parent_proof`
  und nur unmittelbar erforderliche Schema-/Gate-Verbindungen.
- `tests/test_learning_readiness_r_repair.py` bzw. eng abgegrenzte neue Tests;
  Ergebnis-/Statusdoku. Gemeinsamen Supervisor, Trainer, Modell, Rezept,
  Normalisierung und Cacheformate unverändert lassen. Mehr Scope erst klären.

Private Evidenzbasis: `/home/hermes/workspace/var/market-trader/`.
Review: `reviews/learn1-r-review-20270101.md` relativ zu dieser Basis.
Eigener neuer Testnachweis des Reviews: **47 passed / 1 skipped in 8.46 s**,
Exit 0. Die zwei folgenden Defekte wurden zusätzlich synthetisch mit den
tatsächlichen Produktfunktionen reproduziert, ohne GPU-Arbeit, Source-Load
oder Fit. Grüne bestehende Tests decken diese Übergaben bislang nicht ab.

### LEARN-1R-S1 — GPU-Report-Schema zwischen Erzeuger und Verbraucher schließen

**Reproduzierter Fehler:** `_build_parent_final` legt den vom Child gemeldeten
installierten Limiter unter `resources.observed.vram_limit_record` ab. Der
Validator sucht stattdessen `resources.vram_limit`. Ein durch den echten
Builder erzeugter CUDA-förmiger Abschluss wird als fehlender GPU-Limiter
abgewiesen, obwohl der Installationsdatensatz enthalten ist. Das ist ein
Schemafehler, kein Nachweis eines real gescheiterten GPU-Limiters.

- [ ] Einen verbindlichen **Parent-Pfad** verwenden:
  `resources.observed.vram_limit_record`, zugehörige Messung
  `resources.observed.vram_observed_snapshot`. Der Child-Pfad
  `child_report.resources.vram_limit` bleibt als eigener vorläufiger Scope
  erkennbar. Nicht Parent- und Child-Schema vermischen.
- [ ] Builder, gespeicherten Parent-Abschluss und Validator auf dieses Schema
  abstimmen; keinen zweiten Schattenpfad nur zum Grünmachen ergänzen. Kein
  CUDA-Check entfernen, keine Lücke durch Akzeptieren beliebiger Alternativen
  oder von `None` als erfolgreicher Installation verdecken.
- [ ] Installationsstatus/Enforcement, passendes Device, konfigurierte Grenze
  und benötigte echte Messfelder konsistent prüfen. CPU bleibt ehrlich N/A.
  Fehlendes/fehlgeschlagenes Enforcement oder fehlende GPU-Pflichtmessung darf
  nicht als volle GPU-Abnahme gelten. Bei nötiger Formatänderung bewusst
  versionieren; alte Abschlussdateien nicht nachträglich umschreiben.
- [ ] **RED→GREEN-Produzent-Verbraucher-Test:** CUDA-förmigen synthetischen
  Child-Datensatz durch den tatsächlichen Builder, tatsächliche finale
  Persistenz/Readback und den tatsächlichen Validator führen. Auf dem
  CPU-Testhost sind das nur JSON-Metadaten, keine GPU-Allokation. Nicht nur
  eine handgeschriebene bereits passende Parent-Fixture validieren.
- [ ] Negativfälle: fehlender Datensatz, nicht installierter Limiter, falsches
  Device, widersprüchlicher Cap/Status und fehlende Messung. Keine Source-
  Daten oder echten Caches dafür öffnen. Ein positiver A+B-Gate-Smoke darf nur
  einen abgefangenen Source-Loader-Sentinel erreichen, niemals trainieren.

### LEARN-1R-S2 — Readback des vollständigen verbindlichen Abschlussinhalts

**Reproduzierter Fehler:** `_verify_final_readback` vergleicht nur ausgewählte
Header-/Finalisierungsfelder. Ein gespeicherter Abschluss mit veränderter
Ressourcenmessung UND falscher Cache-Identität wird weiterhin akzeptiert.

- [ ] Vollständigen verbindlichen JSON-Inhalt des beabsichtigten finalen
  Berichts gegen den echten On-disk-Readback prüfen, statt einer dünnen
  Header-Whitelist. Zulässige Darstellungsunterschiede wie Schlüsselreihenfolge
  sind keine semantischen Änderungen. Keine pauschale Float-Toleranz und keine
  Gleichsetzung von fehlendem Feld/null oder bool/Integer verwenden.
- [ ] Insbesondere Caps, Ressourcen/Peaks/Missing-Flags, sämtliche Source-/
  Cache-/Stats-/Codeidentitäten, Probe-Coverage, eingebettete Child-Messungen,
  Lernverdict/Inconclusive, Terminalstatus und finale Verifikationsfelder
  schützen. Etwaige absichtlich ausgenommene Felder vorab eng begründen und
  testen; keine Evidenzfelder oder deren Unterbäume pauschal ausschließen.
- [ ] Payload vor jedem finalen Write festlegen. Auch der zweite Write mit
  `finalization_verified` braucht vollständigen Readback. Gespeicherter und
  zurückgegebener Abschluss müssen denselben verbindlichen Inhalt haben.
- [ ] Schreib-/Rename-/Readback-/Validierungsfehler bleiben echte Nichtnull-
  Fehler. Kein Erfolg durch best-effort, kein Fallback auf den Worker-Bericht,
  keine Überdeckung eines Terminalfehlers durch ein vorhandenes `completed`.
  Bestehende Stop-/Cap-/Fehlervorrangregeln erhalten.
- [ ] **RED→GREEN-Mutationstests, jeweils nur eine Änderung:** Ressourcenwert,
  Cap, jede wesentliche Identitätsgruppe, Child-Messwert, Coverage, Verdict,
  hinzugefügtes/entferntes Pflichtfeld und Bool-/Integer-Typwechsel. Jede
  Mutation muss verweigert werden. Unveränderter realer Write/Readback und
  bedeutungsgleiche JSON-Formatierung müssen weiter funktionieren.
- [ ] Zusätzlich einen kleinen echten Fake-Child/Subprozess durch den
  öffentlichen Supervisor-Persistenzpfad prüfen; nicht nur den Vergleichs-
  Helper isoliert mocken. Synthetische Daten, kein echter Markt-Fit.

### LEARN-1R-S3 — unabhängige Abnahme, klare Dokumentation, STOPP

- [ ] Neue Fälle zuerst gegen den ungeänderten Stand RED nachweisen; dann
  gezielter Fix und GREEN. Genauen Interpreter, Commands, Exitcodes,
  Tests/Skips, Zeitbudget und getestete Codeidentität sichern. Historische
  47/53-Testzahlen nicht als aktuelle Ergebnisse kopieren.
- [ ] Repair-Suite und einschlägige bestehende CLI-/Gate-/Reporttests erneut
  ausführen; Trainer-/Array-/Normalisierungsregressionen angemessen separat
  prüfen. Vollsuite nur mit festgelegtem Zeitbudget; Timeout ehrlich als
  unvollständig melden. GPU-Skip ist weiterhin kein realer GPU-Nachweis.
- [ ] Parent muss den Builder→persistierten Parent→Validator-Roundtrip und
  die Einzelmutationen unabhängig selbst prüfen. Nach Codeänderung Graphify
  aktualisieren. Änderungen außerhalb des erlaubten Scopes und historische
  Artefaktänderungen per Vorher-/Nachher-Inventar ausschließen.
- [ ] `LEARN1_RESULTS.md` mit aktuellem Status ergänzen: Reparaturtests,
  unabhängige Abnahme und echter A-/GPU-Lauf sind verschiedene Gates. Frühere
  Abnahmeaussagen mit diesem Nachtrag einordnen, nicht als Vollfreigabe stehen
  lassen. Alte Messungen und Testberichte unverändert als Geschichte erhalten.
- [ ] Datumsangabe **26. November 2026** im Umsetzungsabschnitt anhand echter
  Ausführungsbelege klären; nicht einfach heutiges Datum als Ausführungsdatum
  einsetzen. Ohne Beleg als ungeklärt markieren. Commit-/Push-Status nicht
  durch veraltete Zukunftsform ersetzen: lokale Commits und tatsächlich
  geprüften Remote-Stand getrennt benennen, keine neue Push-Freigabe ableiten.
- [ ] **Abschluss: Diff + echte Testbelege + offene Punkte liefern und STOPP.**
  Erst nach unabhängiger Abnahme ein korrigiertes A/input-Manifest zur
  separaten Entscheidung vorlegen. Kein A-/B-/C-Start, Wakeup/Transfer,
  Cache-Neubau, Commit/Push oder Deployment aus diesem Folgepaket.

Ein später genehmigter echter A-Lauf muss das zusammengeführte Schema und den
finalen Plattenbericht samt wirksamem GPU-Limit real bestätigen. Synthetische
GPU-förmige Metadaten dürfen nicht als diese Hardwaremessung ausgegeben werden.
PERF-1H bleibt abgeschlossen; keine Modell-/LR-/EMA-Änderung aus R-S ableiten.

## Vorheriger Vertrag R1–R5 — umgesetzt, durch R-S-Nachtrag eingeschränkt

Stand: **1. Januar 2027**. Dokumentationsauftrag Andreas, Discord
`1588533465958326396`; Grundlage: unabhängiges Review des ersten Input-Runs.

**Historischer Qwen-Einstieg für R1–R5.** Dieser Nachtrag hatte für die vier Review-Befunde
Vorrang vor älteren Aussagen „LEARN-1A abgeschlossen“ oder „weiter mit B/C“.
Der [ursprüngliche LEARN-1-Vertrag](CNN_LEARNING_READINESS_PLAN.md) bleibt für
Rezept, Lernkriterien, Daten-/Cache-Grenzen und getrennte Freigaben verbindlich.
**Dieser Dokumentationsauftrag ist keine Implementierungs- oder Run-Freigabe.**
Nach gesondertem Umsetzungs-Go nur R1–R5 bearbeiten; anschließend stoppen und
unabhängig prüfen lassen. Weder ein neuer A-Run noch B/C folgen automatisch.

## 0. Qwen-Lesereihenfolge und Scope

1. `AGENTS.md` und `GRAPHIFY.md`: aktuellen lokalen Graphen ohne Modellbackend
   abfragen; Beziehungen anschließend im Quelltext prüfen.
2. Diesen Vertrag vollständig lesen, dann `CNN_LEARNING_READINESS_PLAN.md` und
   den neuen Review-Nachtrag oben in `LEARN1_RESULTS.md`.
3. Originalartefakte nur lesen. Private Basis **außerhalb des Repos**:
   `/home/hermes/workspace/var/market-trader/`.
   Run: `experiments/learn1-input-20261231T145714Z/learning_readiness.json`
   und `learn1-input-20261231T145714Z.log` im selben Verzeichnis.
   Review: `reviews/learn1-input-review-20270101.md` relativ zu dieser Basis.
4. Erst nach Umsetzungsfreigabe die eingegrenzten Dateien bearbeiten und mit
   kleinen synthetischen Fixtures testen. Keine echten Markt-Fits zum Debuggen.

Primärer Code-/Testscope nach Umsetzungs-Go:
- `src/market_trader/learning_readiness.py`
- `scripts/serie1_learning_readiness.py`
- `tests/test_learning_readiness.py` (ggf. eng abgegrenzte neue Testdatei)
- Ergebnis-/Statusdokumentation dieses Pakets.

`performance_probe.py` und `perf1h_ab.py` zunächst nur auf vorhandene geeignete
Helfer prüfen. Falls der Fix Änderungen am gemeinsamen Supervisor oder anderen
Produktionsmodulen erfordert: begründen und Scope separat freigeben lassen,
keinen allgemeinen Supervisor-/Telemetrie-Neubau beginnen. Vorhandener Trainer-
Observer bleibt erhalten; Trainer, Modell, Targets, Normalisierung, Lernrate,
Paritätstoleranzen, Source-Daten und Caches werden nicht geändert.

Uncommittete Vorarbeit zuerst inventarisieren und bewahren, insbesondere die
drei vorigen Fixes (eligible-Source-Trust, Model-Device-Placement, interner
Worker-Spawn) und `cnn_v2_training.py`. Nichts zurücksetzen, bereinigen oder
überschreiben. Keine Installation, kein GPU-Host-Wakeup/Transfer, kein Shutdown,
Deployment, Commit/Push oder Cache-Neubau aus diesem Paket ableiten.

## 1. Verifizierter Ausgangspunkt, nicht erneut erfinden

Der ursprüngliche Run enthält 16 eligible TRAIN-Beispiele, Seed 0,
`candles+ema50`, explizit **UNTRAINIERT**, angefordertes Gerät `cuda`.
Bericht und Launcher-Log melden `completed`/Exit 0. Das ist kein Tiny-Fit.

- Numerik-Probe: **16/16** Prognosedeltas ungleich null.
- Bild-Probe: **9/16** Prognosedeltas ungleich null; genau **7/16** Bildtensoren
  blieben trotz geänderter OHLC-Werte identisch. Bei den neun tatsächlich
  veränderten Bildern änderte sich auch die Prognose.
- Beide Eingabegradienten sind in allen 16 Proben endlich und ungleich null.
- Vier gemeinsame Preistransformationen lassen das Bild exakt gleich, während
  die Numerik sich ändert. Diese beabsichtigten Invarianzen getrennt erhalten.
- Der gespeicherte Bericht hat `resources={}`, nur das Outputlimit unter
  `caps`, und keinen `supervision`-Block. Fehlende Peaks sind **kein** Beweis
  eines Cap-Übertritts; sie dürfen nicht nachträglich erfunden werden.
- `learning_readiness_passed=null` und `ema_ablation_auto_unlock=false` sind
  für A richtig. Kein Underfitting-, Marktgüte- oder allgemeines EMA-Urteil.

Die historische 53-Test-Meldung bleibt historische Evidenz. Im neuen Review
abgeschlossen: fokussiert **18 passed / 1 skipped / 35 deselected**, Exit 0;
Trainer-/Array-/Numerik-Regressionen **81 passed / 4 skipped**, Exit 0.
Zwei Vollsuite-Versuche erreichten 120-/300-s-Tooltimeouts, keine neue volle
53-Test-Abnahme. Zwei kleine synthetische Grenzproben bestätigten die Defekte
in Erfolgspersistenz und C-Zulassung; kein Source-Load oder echter Fit lief dabei.

## LEARN-1R1 — tatsächlich wirksame, begrenzte Bildperturbationen

Befund: `perturb_visible_window` nimmt den ersten physikalisch gültigen
Close-±0.25-Kandidaten. `run_input_stage` prüft die tatsächliche Tensoränderung
nicht als Coverage-Bedingung. Sieben wirkungslose Bildinterventionen wurden als
vollständig gemessene Geometrieproben mitgezählt. Kein Beweis eines Modellbugs.

Nach Umsetzungs-Go:
- [ ] Deterministische, **vorab begrenzte** Kandidatenfolge nur innerhalb des
  sichtbaren kausalen Fensters definieren: Reihenfolge, erlaubte Änderungen und
  maximale Versuche im Bericht festhalten. Keine unendliche Suche und keine
  Auswahl nach Target, Validation oder Erfolg der Prognoseänderung.
- [ ] OHLC-Gültigkeit, Verfügbarkeit <= decision_at und unveränderte Targets
  bei jedem Kandidaten prüfen. Source/Cache nie verändern; isolierte Kopien
  durch den echten Preprocessing-Pfad mit denselben festen TRAIN-Stats führen.
- [ ] Erst ein tatsächlich anderer Bildtensor zählt als geometrische Probe.
  Quantisierung durch Vergleich echter Tensorwerte prüfen, nicht durch den
  Betrag des Preisunterschieds. EMA-Neuberechnung getrennt ausweisen.
- [ ] Pro Probe Anzahl/Art der Kandidaten, gewählte Änderung, geänderte
  Bildelemente, Tensorunterschied und Prognosedelta festhalten. Keine gewünschte
  Prognoserichtung oder Mindestdelta erzwingen; echte Nullreaktionen zulassen.
- [ ] Gibt es innerhalb der Grenze keinen geeigneten Kandidaten, explizite
  fehlende Coverage/`inconclusive` melden, nicht als erfolgreiche Bildprobe
  zählen. Einen technisch regulären negativen Befund nicht als Crash tarnen;
  für eine volle A-Abnahme muss die vereinbarte 16er-Coverage vorhanden sein.
- [ ] Echte Invarianz-Kontrollen bleiben separat, dort ist Gleichheit erlaubt.

Pflicht-Tests (neu bzw. erweitert): erster gültiger OHLC-Kandidat quantisiert
weg, späterer Kandidat ändert das Bild; deterministische Wiederholung; alle
Kandidaten erschöpft; feste Versuchszahl; OHLC-/Kausalitäts-/Target-/Source-
Erhalt; Branch-Isolation und unveränderte erwartete Invarianz. Die Fixture muss
den ursprünglichen No-op-Fall RED reproduzieren, nicht nur einen ohnehin
sichtbaren großen Preisunterschied testen.

## LEARN-1R2 — echte VRAM-Grenze statt eines Labels

Befund: Die CLI validiert/transportiert `max_vram_mib`, der gemeinsame Supervisor
bekommt nur Wall/RSS. Der Worker installiert keinen dazu passenden GPU-
Allocator-Limiter. Der Text „torch-allocator-owned“ ist keine Durchsetzung.

Nach Umsetzungs-Go:
- [ ] Limit durch den öffentlichen CLI-/Worker-Pfad zum ausgewählten tatsächlichen
  Device führen und vor Model-/Tensorallokationen wirksam installieren. Vorhandene
  geeignete Mechanismen zuerst prüfen; keine fremden Jobs oder globalen GPU-
  Limits beeinflussen. `cuda` auf ROCm ist kein stiller CPU-Ersatz.
- [ ] Die Semantik bleibt **eigener Torch-GPU-Allocator-Speicher**. Allocated und
  reserved sowie deren Peaks getrennt ausweisen; nicht als gesamte physische
  VRAM-Belegung verkaufen. CPU ehrlich `not_applicable`, nicht gemessene Null.
- [ ] Ist die geforderte Grenze nicht zuverlässig installierbar/prüfbar,
  vor eigentlicher Stage-Arbeit fail-closed stoppen. Keine Warnung plus weiter,
  keine still angehobene Grenze, kein fremdes Cache-Leeren/Reclaim-Trick.
- [ ] Cap-Auslösung als eigenen Nichtnull-Abbruch mit letzter Teildiagnose
  behandeln. Nicht jedes beliebige OOM pauschal als bewiesenen Cap-Treffer
  etikettieren; sonstige technische Fehler getrennt benennen.
- [ ] Gerät, Grenzwerte, aktive Methode und beobachtete eigene Peaks in R3
  dauerhaft übernehmen. Wall/RSS/Outputgrenzen nicht schwächen.

Pflicht-Tests: Fake-Allocator prüft Grenzinstallation und deren Reihenfolge VOR
Model-/Tensorarbeit; falsches Device; Installations-/Telemetry-Fehler stoppt;
CPU-N/A; eigener Cap-Treffer beendet den Job ohne Erfolgssiegel. Bloßes Prüfen
von CLI-Argumenten oder eines Reportstrings reicht nicht. GPU-Tests ohne Gerät
klar skippen. Ein späterer echter GPU-Nachweis benötigt ein separat genehmigtes
begrenztes Manifest, keine VRAM-OOM-Stresslast aus Unit-Tests starten.

## LEARN-1R3 — finalen Parent-Bericht wirklich und fail-closed speichern

Befund: `supervise_stage_command` ergänzt auf dem Erfolgsweg eine Kopie des
Child-Berichts, gibt sie zurück, persistiert sie aber nicht. Auf Platte bleibt
der ältere Worker-Bericht, obwohl das Log „sealed“ ausgibt.

Nach Umsetzungs-Go:
- [ ] Child-Bericht ausdrücklich als vorläufige Messung behandeln. Finaler,
  versionierter Parent-Abschluss muss auf Platte erkennbar sein und darf nicht
  durch einen alten/provisorischen Child-Bericht ersetzt werden können.
- [ ] Endgültigen Erfolgs-/Fehler-/Cap-Bericht atomisch schreiben und dessen
  tatsächlichen Inhalt gegen den zurückgegebenen Abschluss prüfen. Pflicht-
  Persistenzfehler müssen zu Nichtnull-Exit führen, nicht als best-effort
  verschluckt werden. Fehlgeschlagene Finalisierung/Terminalfehler haben Vorrang
  vor einem vorher vorhandenen Worker-`completed`; R4 muss das respektieren.
- [ ] Konfigurierte Wall/RSS/VRAM/Output-Caps UND beobachtete, korrekt bezeichnete
  Ressourcenwerte behalten. Nicht vorhandene Messungen explizit fehlend/N/A,
  niemals aus dem Cap eine angeblich gemessene Peakzahl bilden. Pflicht-
  GPU-Messung/Enforcement fehlt => keine vollständige GPU-Abnahme.
- [ ] Eigenen Child-/Prozessverband, reale Exit-/Killursache, Start/Ende,
  angefangene/abgeschlossene Arbeit und begrenzte stdout/stderr-Belege sichern.
  Code-/Spec-/Source-/Cache-/Stats-Identitäten sowie erwartete/erreichte Probe-
  Coverage nachvollziehbar binden. Keine Geheimnisse im Bericht.
- [ ] Teildaten während des Laufs begrenzt persistieren; frühere Proben dürfen
  bei Kill nicht nur im RAM verschwinden. Logs/Messungen/Modelle zählen in das
  gemeinsame Outputbudget. Diagnose darf den eigentlichen Cap-Kill nicht durch
  wartende Locks oder synchrones I/O verzögern.
- [ ] Neue Artefakte in neuen privaten Verzeichnissen; den Originalrun nicht
  rückwirkend „reparieren“, überschreiben oder mit erfundenen Peaks nachsiegeln.

Pflicht-Tests: erfolgreicher Fake-Child plus echter On-disk-Readback zeigt dieselben
finalen Pflichtfelder wie Rückgabe; Abbruch/Nichtnull/fehlender oder beschädigter
Child-Bericht; Schreib-/Rename-/Finalvalidierungsfehler; vorheriger Worker-
Erfolgsbericht überlebt, darf aber NICHT als final gelten; Partial nach Kill;
Outputlimit. Kleine echte Subprozess-Smokes müssen den öffentlichen Spawn-Pfad
mitprüfen; Mock-Tests allein belegen keinen vollständigen Prozess-Lifecycle.

## LEARN-1R4 — C braucht A UND akzeptables B, nicht irgendeinen Bericht

Befund: `run_curves_stage` prüft nur, ob `_find_prior_stage_evidence` eine
nichtleere Menge liefert. Der Original-A-Bericht allein passiert dieses Gate
bis zum Source-Loader. Das ist reproduziert, keine hypothetische Sorge.

Nach Umsetzungs-Go:
- [ ] C-Zulassung ausschließlich nach **beiden** passenden, vollständig finalen
  Stage-Nachweisen A/input und B/tiny-fit. Das zulässige A-Lernverdict bleibt
  `null`: fehlendes Training in A ist beabsichtigt, kein B-Ersatz.
- [ ] B braucht akzeptierten echten Tiny-Fit und beide getrennten synthetischen
  Kontrolltasks nach dem ursprünglichen Kriterium. Jedes Kontrolltask-
  `criterion.met` prüfen; „Loss etwas kleiner“ oder ein pauschales Summary-
  Boolean reicht nicht. Kein abgeändertes Lernkriterium zum Grünmachen.
  Negative/unvollständige/inconclusive B-Befunde vor C zum Review stoppen.
- [ ] Nur finale eindeutige Reportpfade akzeptieren: keine `partial`-/Failure-
  Dateien oder beliebige namensähnliche JSONs. Format, Pflichtfelder, echter
  Integer-Exit 0 (nicht bool/string), Stage, Terminalstatus, Ressourcen-/Coverage-
  Vollständigkeit und finaler Parent-Nachweis strikt validieren. Fehlerbelege
  dürfen nicht durch einen ebenfalls vorhandenen Erfolgsbericht verdeckt werden.
- [ ] Arm/Seed/Spec, Source-/eligible-Identität, train-only-Normalisierung und
  passende Cache-Identität gegen die beabsichtigte aktuelle Arbeit binden.
  Fehlende Identitäten ergänzen, nicht aus alten Berichten erraten. Geprüfte
  Code-/Schemaidentitäten je Stage behalten; verschiedene Stages nicht durch
  blind gleichgesetzte Codehashes verbinden. Mehrdeutige Kandidaten ablehnen.
- [ ] Refusal vor Source-Load, Cache-Open und Fit. Kein Retry, keine automatisch
  nachgeholte Stage. Auch grüne maschinelle Nachweise sind keine menschliche
  Run-Freigabe. `ema_ablation_auto_unlock` bleibt überall strikt `false`.

Pflicht-Tests: gar keine Evidenz; nur A; nur B; A+B passend positiv; B negativ,
`inconclusive`, Kontrolltask unter Kriterium; falscher Arm/Seed/Source/Cache/
Stats; fehlende Finalisierung; malformed/partial/stale/widersprüchliche Reports;
vorhandener Terminalfehler. Mit einem Sentinel am Source-Loader beweisen, dass
jede Ablehnung VOR Datenarbeit erfolgt. Der einzige positive Gate-Smoke stoppt
am Sentinel und trainiert ebenfalls nicht. Alte A-Artefakte bleiben als begrenzte
historische Messung erhalten, bekommen nicht still das neue Vollabnahmesiegel.

## LEARN-1R5 — unabhängige Abnahme, ehrliche Tests und dann STOPP

- [ ] Für R1–R4 je RED→GREEN-Nachweis auf kleinen synthetischen Fixtures;
  genaue Commands, Interpreter, Exitcodes, Tests/Skips, Zeiten und Codeidentität
  festhalten. Keine erfundenen oder aus älteren Läufen übernommenen Testzahlen.
- [ ] Tests in überschaubare Gruppen gliedern, besonders die CPU-Smokes mit
  synthetischen Fits. Vor einem Vollsuite-Lauf Testzeitbudget festlegen. Bei
  Timeout Teilergebnis, letzten Test und Prozesszustand sichern, nur eigene
  Testkinder sauber beenden, nicht endlos denselben Vollaufruf wiederholen.
- [ ] Relevante bestehende Regressionen separat nachweisen:
  `test_phase1_v2_training.py`, `test_v2_batch_parity.py`,
  `test_perf1f_input_backend.py`, `test_v2_array_cache.py`,
  `test_v2_numeric_zscore.py`; H/Supervisor-Regressionen bei tatsächlicher
  Berührung/Abhängigkeit zusätzlich. GPU-Skip ist keine GPU-Abnahme.
- [ ] Parent prüft die aktuelle Implementierung und führt fokussierte sowie
  relevante bestehende Tests selbst aus. Qwens Eigenmeldung ist keine Abnahme.
  Graphify nach Codeänderungen aktualisieren; Vorher-/Nachher-Inventar muss
  bewahren, dass außerhalb des erlaubten Scopes keine Source-/Cache-/H-
  Artefakte oder fremde uncommittete Arbeit geändert wurden.
- [ ] `LEARN1_RESULTS.md` um die neuen Fakten ergänzen: welche Fixes, welche
  Tests wirklich fertig, welche Lücken noch offen. Historische Aussagen nicht
  löschen, sondern mit aktuellem Status einordnen. Kein „LEARN-1 bestanden“
  aus repariertem Harness oder Input-Sensitivität ableiten.
- [ ] Am Ende Ergebnis-/Diff-/Testbericht und **nur ein vorgeschlagenes**
  Folge-Manifest vorlegen. Zuerst entscheiden lassen, ob ein korrigierter
  A/input-Nachweis nötig ist; bis dahin kein automatischer Wechsel zu B.

## Folge-Manifeste: vorbereiten, nicht starten

Ein A-Wiederholungsvorschlag enthält genau einen neuen privaten Outputpfad,
Zielhost/Interpreter/Device, Code-/Source-/Cache-Identitäten, Probeumfang,
alle überprüften Caps, erwartete neue Abschlussfelder und Stopppunkte. Die
alten A-Grenzen 900 s / 6144 MiB RSS / 4096 MiB eigener GPU-Allocator /
256 MiB Output sind lediglich Referenz für einen **neu zu bestätigenden**
Vorschlag, keine wiederverwendbare Ausführungsfreigabe. Keine interne Worker-
Direktausführung auf echten Daten zum Umgehen des öffentlichen Supervisors.

Erst nach R-Abnahme und Entscheidung zum A-Nachweis ein **separates** B-Manifest:
64 unterschiedliche echte TRAIN-Eingaben im begrenzten Auswahlfenster plus zwei
synthetische Kontrollen, unveränderte Modell-/Adam-/MSE-/LR-Regeln, Seed 0,
Batch 32, höchstens 200 Updates je Fit und insgesamt höchstens drei Fits.
Host-/RAM-/VRAM-/Platten-/cgroup-/Konkurrenzprüfung und Budgetfreigabe davor.
Keine Limit-, Epochen-, Seed- oder Architekturvariation bei negativem Befund.

C erst nach B-Interpretation und eigenem Run-Go. Dieses Reparaturpaket ist keine
vollständige neue Funktionsabnahme aller bisher ungemessenen B-/C-Pfade.
PERF-1H bleibt abgeschlossen; kein H-Neulauf, EMA-Sweep, Deployment oder Git-
Publishing. **Abschluss des Qwen-Reparaturauftrags heißt: liefern, prüfen lassen,
stoppen — nicht auf eigene Initiative weitertrainieren.**
