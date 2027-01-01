# PERF-1 — Datenpipeline messen und gezielt beschleunigen

## Aktueller Qwen-Einstieg — 1. Januar 2027: A-DEVICE

**[LEARN1_REPAIR_PLAN.md — A-DEVICE-1–3](LEARN1_REPAIR_PLAN.md)**, Andreas
`1588613920589877319`: nach A-Abbruch vor Input-Proben den kleinen internen
GPU-Index-/Statusfix mit strengen Tests vorbereiten; AMD/ROCm behalten.
Nach eigener Umsetzungsfreigabe unabhängig abnehmen und STOPP, dann neues
A-Manifest zur separaten Freigabe. [Originalbefund](LEARN1_RESULTS.md).
Kein neuer Run, keine größeren Caps oder Modell-/Pipeline-Optimierung aus
diesem Dokumentationsauftrag. H bleibt abgeschlossen, kein B/C-Autostart.

## Vorheriger Qwen-Einstieg — 1. Januar 2027: A-CORRECTED

R-S1/R-S2 synthetisch erledigt; keine erneute Reparatur oder H-Wiederholung.
Nächster Vertrag: **[CNN_LEARNING_READINESS_PLAN.md — A-CORRECTED-1–4](CNN_LEARNING_READINESS_PLAN.md)**,
Andreas `1588577328206839950`: konkretes Manifest und Caps zur separaten
Freigabe, dann genau einen echten GPU-Input-Lauf unabhängig auswerten und
STOPP vor B. [Aktuelle Evidenz](LEARN1_RESULTS.md). Nur Dokumentation beauftragt,
kein Run/Training, Cache-Neubau, Deployment oder Commit/Push daraus ableiten.

## Vorheriger Qwen-Einstieg — 1. Januar 2027: LEARN-1R-S

H bleibt abgeschlossen. Neuer begrenzter Folgeauftrag: **R-S1–R-S3** in
[LEARN1_REPAIR_PLAN.md](LEARN1_REPAIR_PLAN.md), Andreas `1588554708812046458`.
GPU-Schemaübergabe und vollständigen Readback absichern, echte Übergabe- und
Mutationstests, unabhängige Abnahme/STOPP. R1–R5 nicht neu implementieren.
Aktueller [Review-Befund](LEARN1_RESULTS.md) hat Vorrang vor früherer pauschaler
Abnahme. Dieser Dokumentationsauftrag startet keine Umsetzung, Runs oder
Publikation; korrigiertes A und B/C weiterhin separat freigeben.

## Vorheriger Qwen-Einstieg — 1. Januar 2027: LEARN-1R

H bleibt abgeschlossen. Nach dem unabhängigen Review des ersten A/input-Runs
hat [LEARN1_REPAIR_PLAN.md](LEARN1_REPAIR_PLAN.md) Vorrang vor den älteren
LEARN-Folgeschritten darunter: tensorwirksame Bildproben, echtes VRAM-Limit,
persistenter Parent-Abschluss und striktes A+B-Gate, danach unabhängige Tests
und STOPP. [Aktueller Befund](LEARN1_RESULTS.md), Andreas
`1588533465958326396`. Nur Dokumentationsfreigabe; keine Implementierung,
automatischen A-/B-/C-Runs, H-Wiederholung oder EMA-Ablation daraus ableiten.

Stand: 30. Dezember 2026. **Neue Folgepakete sind noch keine Ausführung.**
Dokumentationsauftrag: Andreas, Discord `1587204804541808651`.

Einordnung: [CNN-Roadmap](CNN_RESEARCH_SWEEP_ROADMAP.md),
[Serie-1-Ergebnisse](SERIE1_RESULTS.md),
[Laufzeitbefunde](SERIE1_RENDERING_FEASIBILITY.md).
Die eingefrorenen Forschungsentscheidungen in
[CNN_RESEARCH_PHASE1_CONTRACT.md](CNN_RESEARCH_PHASE1_CONTRACT.md) bleiben erhalten.

## Vorheriger Qwen-Einstieg — 31. Dezember 2026: Lernfähigkeit vor Ablation

**PERF-1H abgeschlossen**, siehe [PERF1_RESULTS.md](PERF1_RESULTS.md):
`perf1h-hm4run6144`, Exit 0, Parität 0.0, gemessener warmer Epochenvergleich
149,63 s versus 23,42 s (ein instrumentiertes Paar, keine Güte-/Streuungszusage).
Nicht erneut messen/implementieren. Neuer vorrangiger Forschungs-Zwischenschritt:
[LEARN-1 für Qwen](CNN_LEARNING_READINESS_PLAN.md), Andreas
`1588154025273204861`: Eingabetraces → begrenzter Tiny-Fit/Positivkontrollen →
Lernkurven → unabhängige Interpretation, erst dann EMA-Ablation. Vorhandene
Array-Anbindung nutzen; Underfitting und allgemeiner EMA-Nutzen sind noch offen.
Kein neuer Run, keine automatische Übernahme des H-Budgets aus diesem Auftrag.

## Vorheriger Qwen-Einstieg — 30. Dezember 2026: H-Ausführungspaket

**Damals: H-M4 vorbereiten und separat freigeben lassen**, nicht nochmals
Telemetrie implementieren. H-MR ist erledigt; Parent-Nachweis: 14 fokussierte
Tests bestanden, Exit 0. Der neue vorrangige Auftrag in
[PERF1H_EXECUTION_PLAN.md — H-M4](PERF1H_EXECUTION_PLAN.md) (Andreas
`1587975659836411927`) enthält Preflight/Run-Manifest, geprüfte CLI-Vorlage,
genau einen instrumentierten Versuch unter unveränderten Caps, Speicheranalyse
und Entscheidungs-/Stopppunkte. Noch keine neuen echten Speicher-/Speedup-Belege;
dieser Dokumentationsauftrag startet keinen Run und erhöht keine Caps.

**Historischer Einstieg vor H-M4: H-MR.** Die Telemetrie ist implementiert und synthetisch getestet;
ein neuer echter Speicherdiagnoselauf ist im geprüften lokalen Stand noch nicht
dokumentiert. Zwei Lücken zuerst schließen: blockierender Diagnosehook vor dem
Cap-Kill und nur auf Sampler- statt Jobebene durchgesetzte Pflichttelemetrie.
Qwen-Vertrag mit Scope und Integrations-/Negativtests:
[PERF1H_EXECUTION_PLAN.md — H-MR](PERF1H_EXECUTION_PLAN.md), Andreas
`1587945357042778143`. H-Caps/Parität bleiben, kein Telemetrie-Neubau und keine
neuen Runs aus dem Dokumentationsauftrag.

**Historisch nach dem echten Paired-Abbruch:** H0 ist implementiert. Der H-Lauf wurde
bei RSS 4216,6 MiB über dem 4096-MiB-Cap extern beendet; Phase/Backend am Peak
sind unbekannt. Die damaligen Qwen-Todos stehen in
[PERF1H_EXECUTION_PLAN.md — H-M](PERF1H_EXECUTION_PLAN.md) (Andreas
`1587900939501838377`): dauerhafte Phasenmarker und leichte Anon/File-/RSS-
Telemetrie, Teilberichte trotz Kill erhalten, Regressionstests, dann separat
beauftragte Speicherdiagnose und begründete Cap-Entscheidung. Kein automatischer
6144-MiB-Cap, kein spekulativer Refactor; H-Abnahme/Speedup bleiben offen.

**Aktualisierung nach dem ersten H-Kalibrierlauf:** H1–H4 sind implementiert;
gelaufen ist nur `calibrate-only`, fehlgeschlagen mit Exit 4 wegen des nur auf
Epochen-Spannen zugreifenden GPU-Nachweiszählers. Keine volle Epoche wurde
ausgeführt. Neuer gezielter Auftrag (Andreas `1587878664387821599`):
[PERF1H_EXECUTION_PLAN.md — H0](PERF1H_EXECUTION_PLAN.md).
Kalibrierungs-Spannen samt tatsächlichen Geräten erfassen, beide Modi positiv/
negativ testen, Nachweise vor dem Budget-/Epochenstart prüfen. Danach kann ein
separat genehmigter Paired-Job inklusive Kalibrierung folgen, ohne zwingenden
zusätzlichen Kalibrier-only-Run. Caps, exakte Parität und H-Abschlussgate bleiben.
Die 228/28 s sind Projektionen einschließlich drei Auswertungspässen, keine
gemessenen primären Epochenzeiten. Dieser Auftrag ändert nur Dokumentation.

G-S2 und der Warm-Adapter-Check G-S3 sind inzwischen mit `completed`/Exit 0
ausgeführt; exakte Mehrschritt-/Validierungsparität und warme Inputs sind
nachgewiesen (siehe [PERF1_RESULTS.md](PERF1_RESULTS.md)). G-R/G-S nicht erneut
implementieren. Offen ist der tatsächlich gemessene warme Epochenvergleich.

Andreas beauftragt die operative Präzisierung (Discord `1587852519919329315`):
[PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md) ist der maßgebliche aktuelle
Qwen-Vertrag für H und hat Vorrang vor den älteren H-/G-Arbeitsfolgen darunter.

- Neuer echter A/B-Einstieg über den vorhandenen Trainer, nicht der alte
  Whole-Epoch-Projektionshelfer; saubere Phasenmessung, Rücksetzen aller
  Kalibrierungszustände und expliziter Warm-Cache-Vertrag.
- Feste Kalibrierung pro Backend: ein wegwerfbarer Warmup-Schritt, vier gemessene
  warme Trainingsschritte und zwei Validation-Batches inklusive Teilbatch.
- Separat zu bestätigender H-Budgetvorschlag: **1800 s Gesamtwallzeit, 4096 MiB
  RSS, 4096 MiB eigener GPU-Speicher, 256 MiB Output**. Restbudgetgate über beide
  echten Epochen plus Zusatzprüfungen, 50-%-Reserve und 60 s Abschlussreserve.
  Dies ist keine automatische Erhöhung alter G-Caps und keine Run-Freigabe.
- Eindeutiger Abschluss: beide vollständigen Epochen tatsächlich ausgeführt,
  finale Gewichte/Prognosen/Metriken exakt gleich, Reload und GPU-Belege geprüft,
  Caps eingehalten; `calibrate-only` ist ausdrücklich keine H-Abnahme.

Implementierung/Tests und reale Ausführung getrennt freigeben. Der vorliegende
Auftrag ergänzt nur Dokumentation; keine Läufe, Builds, Commits/Pushes oder
Deployments daraus starten.

## Vorheriger Qwen-Einstieg — 30. Dezember 2026: PERF-1G-S (Scope-Gate und Warm-Referenz)

Andreas beauftragt diesen Roadmap-Nachtrag (Discord `1587766329694494914`).
Er hat Vorrang vor den älteren Arbeitsfolgen. **G-R nicht erneut implementieren:**
Geräte-Konvertierung und Reporting sind repariert. Im realen R4-Bericht sind
Stage-1-Inputs und Gewichtsänderungen exakt gleich, Toleranz unverändert 0.0,
echte GPU-Belege vorhanden. Der Gesamtversuch bleibt dennoch `failed`, Exit 3:
das Projektionsgate stoppte vor Stage 2. Die bestehende Entscheidung „G im Kern
validiert“ bleibt als Teilabnahme erhalten, ist keine vollständige G-Abnahme.

Originale privat: `experiments/perf1g-r4-rerun/perf1g_probe.json` und
`experiments/perf1g-r2-diagnose-20261229T201830Z/perf1g_r2_diagnose.json` unter
`var/market-trader/`; die Zeitstempelpfade in älteren Notizen sind nicht überall
die lokalen Ablagepfade. Ergebnisgeschichte: [PERF1_RESULTS.md](PERF1_RESULTS.md).

### G-S1 — Projektionsgate auf den tatsächlich beauftragten Probeumfang begrenzen

Umfang: `src/market_trader/perf1g_probe.py`, nötigenfalls der CLI-Einstieg
`scripts/serie1_perf1g_probe.py`, kleine Tests in `tests/test_perf1g_probe.py`.

- Das bisherige Gate extrapoliert einen Schritt auf eine volle Trainingsepoche
  und vergleicht diese mit dem Wallbudget der kurzen G-Probe. Stattdessen den
  **noch ausstehenden begrenzten G-Umfang** prüfen: beide Backends, höchstens
  vier feste Trainingsbatches je Backend, kurze feste Validierung mit Teilbatch,
  erforderlicher Warmup, Abschluss-/Berichtskosten und vorab festgelegte Reserve.
- Tatsächlich verstrichene Gesamtwallzeit einschließlich Source-/Stats-/Cache-
  Setup vom bestehenden Joblimit abziehen. Nur fortsetzen, wenn die konservativ
  projizierte Restarbeit samt Reserve ins verbleibende Budget passt. Fehlende
  Schätzgrundlage nicht als Nullkosten einsetzen, sondern begrenzt ermitteln
  oder begründet stoppen. CPU-Setup und GPU-Spannen nicht doppelt addieren.
- Das **harte Supervisor-Walllimit sowie RSS-/VRAM-/Output-Caps unverändert
  beibehalten**. Keine stillen Budgeterhöhungen, Retry-Schleifen oder Umgehung
  von Paritäts-/Geräte-/Trust-Gates. Eine volle Epoche behält ihr eigenes H-Budget.
- Voll-Epochenprojektion darf separat als Diagnose mit Scope/Annahmen erscheinen,
  ist aber kein Abbruchgrund allein für die kurze G-Probe. Scope, verstrichene
  Zeit, Restbudget, tatsächlich verbleibende Batches/Validierungszeilen, Reserve,
  Restkostenprojektion und Gate-Verdikt **vor** einer Exception im Bericht sichern.
  Stage-1-Parität und Machbarkeit der restlichen Probe getrennt ausweisen.

**RED/GREEN-Tests:** hypothetische volle Epoche über dem Probelimit, aber kurze
Restarbeit passt → Stage 2 zulässig; Restarbeit plus Reserve passt nicht →
Nichtnull-Exit, kein Stage-2-Start, Teilrecords/Belege erhalten. Verstrichenes
Setup zählt mit; tatsächliche Zeit-/Speicherüberschreitung stoppt weiterhin.
Batch-/Validierungs-/Warmup-Zahlen korrekt, keine negative/fehlende Zeit als Go.

### G-S2 — Mehrschritt-/Validierungsnachweis vervollständigen

Nach unabhängigem Review und explizitem begrenztem Messauftrag G erneut mit
`candles+ema50`, Seed 0, Batch 32 ausführen. Stage-1-Gates weiter prüfen; nur bei
Erfolg die vorhandenen höchstens vier aufeinanderfolgenden Updates je Backend
und die kurze Validierung einschließlich Teilbatch abschließen. Initialzustände,
TRAIN-Stats, RNG, Dtypes und Paritätsvertrag unverändert; Toleranz nicht lockern.

**Abnahme:** tatsächlich ausgeführte Stage 2, geprüfte Update-/Prognose-/Metrik-
Gleichheit, echte GPU-Belege, Ressourcen innerhalb der beauftragten Caps und
`completed` mit Exit 0. Der frühere R4-Abbruch wird nicht umetikettiert. Neues
privates Ergebnis plus datierter Nachtrag in `PERF1_RESULTS.md`; Code und Tests
mit echten Exitcodes unabhängig prüfen. Kein neuer Vollcache-Build impliziert.

### G-S3 — Für H eine faire Warm-gegen-Warm-Referenz festlegen

Vor H-Messfreigabe Cache-Zustand und Pfad technisch eindeutig machen:

- **Primärer H-Vergleich: Warm-Legacy gegen Warm-Array** unter derselben aktuellen
  train-only Z-Score-Semantik. Legacy konsumiert bereits vorhandene, gegen die
  Quelle geprüfte Render-Cache-Einträge; Array den geprüften normalisierten
  Memmap-Cache. Beide auf derselben GPU, Kohorte, Reihenfolge und Initialisierung.
- Der bisherige G-Harness konstruiert Legacy mit `cache_dir=None` und rendert
  erneut. Seine ca. 2362 s / 39 min sind eine Einzelschritt-Extrapolation für
  **diesen uncached Pfad**, keine gemessene Epoche und keine Warm-Legacy-Prognose.
  Nicht als Budgetgrundlage oder Speedup-Nenner des warmen H-Vergleichs übernehmen.
- Legacy-Rendercache explizit wählen (geplante Benchmark-CLI-Option
  `--legacy-render-cache`); `--cache-state warm` als expliziten Messvertrag
  vorsehen. Keine stillen Misses mit Neurendern, schreibenden Fallbacks oder
  Auto-Builds: fehlende/inkompatible Cache-Einträge führen zum Fehler. Quelle,
  Spec, Zeilen/Splits und vollständige TRAIN-Stats prüfen. RAW-Pickle-Numerics
  weiterhin genau einmal mit den TRAIN-Stats normalisieren; den alten rohen
  ReadOnly-Adapter nicht als bereits normalisierten Input ausgeben.
- Cache-Adapter auf einer kleinen freigegebenen Auswahl einschließlich kurzer
  Validierung prüfen, bevor eine volle Epoche startet. Ist kein verlässlicher
  Legacy-Cache verfügbar, stoppen und dessen begrenzte Vorbereitung separat
  vereinbaren, nicht ungefragt eine komplette Referenz neu rendern.
- Anwendungs-Warmcache von Betriebssystem-Dateicache unterscheiden; Zustand,
  Vorwärmung und Messreihenfolge dokumentieren. Keine systemweite Cache-Löschung.
  Setup/Trust-/Stats-/Cache-Prüfzeit, Warm-Training/Validierung und zusätzliche
  Abschlussauswertungen getrennt; Gesamtjobzeit vollständig zusätzlich berichten.
  Eine Cold-/Build-Studie wäre ein eigener Auftrag, nicht Teil des warmen H-Werts.

**Tests/Abnahme:** beide Pfade nutzen nachweislich den gewählten Cache und liefern
identische Inputs; Cache-Miss und falsche Quelle scheitern ohne Writes/Fallback.
H darf bei fehlendem Cache-Vertrag nicht starten. Keine weitere Architektur-,
Renderer-, Worker-, Batchgrößen- oder Lernrezeptoptimierung in diesem Paket.

### Übergabe und H-Stopppunkt

G-S1 implementieren/testen → unabhängiges Review → genehmigtes G-S2 abschließen
→ G-S3-Referenz prüfen → neues H-Budget aus dem **passenden warmen Pfad** ableiten
und freigeben lassen → erst dann bestehendes H (ein Arm/Seed, je Backend eine
vollständige Trainings-/Validierungsepoche). Die zuvor bestätigte Stage-1-Parität
bleibt gültige Teil-Evidenz, ersetzt den Mehrschritt-/Validierungsnachweis nicht.

Dieser Auftrag aktualisiert nur die Roadmap. Keine Implementierung, reale Probe,
Cache-Erzeugung, Installation, Commits/Pushes, Deployments oder Dienste starten.
Historische Artefakte und fehlgeschlagene Berichte unverändert erhalten.

## Vorheriger Qwen-Einstieg — 29. Dezember 2026: PERF-1G-R (Reparatur vor Wiederholung)

Dokumentationsauftrag Andreas, Discord `1587546064242606323`. Dieser Nachtrag
hat Vorrang vor den älteren Arbeitsfolgen darunter. E/F sind inzwischen
implementiert; **nicht erneut bauen**. Der reale G-Versuch vom 29.12. endete
an Stage 1 mit `status=failed`, Exit 3; Stage 2 und H wurden nicht ausgeführt.
Ausgangsnachweis: `perf1g-probe-20261229T152732Z/perf1g_probe.json` im privaten
Experimentverzeichnis; Ergebnisbeschreibung: [PERF1_RESULTS.md](PERF1_RESULTS.md).

### Befund und Ziel

- Beobachtet: Bildabweichung bis `5.960464477539063e-08`, Gewichtsdelta-
  Abweichung bis `6.780028343200684e-07`. **Nicht bereits als harmloses GPU-
  Rauschen oder bewiesene semantische Gleichheit abnehmen.**
- Konkreter Unterschied: Legacy führt float32 `/255` auf dem angeforderten
  Gerät aus, `ArrayCache.batch_tensors` bisher auf CPU vor dem GPU-Transfer.
  Dies ist ein zu isolierender Konvertierungsunterschied, kein Beweis für
  ROCm-Nichtdeterminismus oder einen EMA-Skalierungsfehler.
- `_run_stage1` wirft bei Paritätsfehler vor der Rückgabe. Dadurch bleibt
  `report.stage1=null`. GPU-Belege werden erst hinter Stage 2 gesammelt und
  werden beim frühen Abbruch übersprungen. `collected=false` ist hier zunächst
  eine Ablauf-/Reportingfolge, kein unabhängig nachgewiesener GPU-Ausfall.
- Setup ca. 174 s; davon ca. 153 s **Cacheprüfung einschließlich Statistik-
  Refit**, keine isoliert gemessene Statistikzeit. Keine neue Setup-Optimierung
  oder bessere Trainingszeit aus diesen zusammengesetzten Zeiten ableiten.

**Ziel:** Ursache eingrenzen und minimal beheben, Fehlerberichte vollständig
machen, dann G erneut sauber prüfen. **Keine pauschale Toleranzerhöhung auf
1e-5 und kein H-Start, um den Fehler zu umgehen.**

### G-R1 — Teilmessungen und echte GPU-Belege vor Gates sichern

Primär `src/market_trader/perf1g_probe.py` und `tests/test_perf1g_probe.py`;
GPU-Helfer in `performance_probe.py` nur soweit nötig ändern.

- Pro Backend tatsächliche Schritte, Geräte, Input-/Forward-/Backward-/
  Optimizer-Zeiten und Speicher unmittelbar erfassen. Beide Stage-1-Records und
  den Paritätsvergleich **vor** der Gate-Entscheidung im privaten Bericht
  serialisierbar ablegen; interne volle Tensoren nicht ungefiltert ins JSON schreiben.
- Echte GPU-Belege während/nach bereits ausgeführter Arbeit mit deren Modell
  und Tensoren sichern, nicht erst nach erfolgreicher Stage 2 oder anhand eines
  neu konstruierten unbenutzten Modells. Fehler-Finalisierung muss vorhandene
  Belege und abgeschlossene Teilschritte erhalten, ohne weitere Fits auszulösen.
- Primären Paritätsfehler, nicht erreichte Stufen und gescheiterte/noch nicht
  versuchte Belegerhebung getrennt ausweisen. Keine GPU-Belege erfinden; bei
  tatsächlichem Sammelfehler Ursache dokumentieren. Auch mit GPU-Belegen bleibt
  eine fehlgeschlagene Paritätsprüfung `failed` mit Nichtnull-Exitcode.
- Abbruch nach nur einem Backend oder mitten in einer Operation ehrlich als
  teilweise ausgeführt kennzeichnen. Atomarer privater Fehlerbericht innerhalb
  der Caps; auch Supervisor-Abbruch darf keinen irreführenden Erfolg erzeugen.

**RED/GREEN-Tests:** erzwungene Paritätsverletzung nach beiden Backends → beide
Records und Fehlervergleich erhalten, Stage 2 nicht gestartet; Fehler nach dem
ersten Backend → nur dieser als ausgeführt erfasst; Sammelfehler bleibt sichtbar;
Gates/Caps werden nicht abgeschwächt. Synthetische Tests sind kein GPU-Nachweis.

### G-R2 — Skalierung und Wiederholbarkeit getrennt diagnostizieren

Kleine deterministische Fixtures zuerst, reale GPU-Diagnose separat budgetieren.
Vorgesehene Testergänzungen: `tests/test_perf1g_probe.py`,
`tests/test_perf1f_input_backend.py`, `tests/test_v2_batch_parity.py`.

1. Identische rohe uint8-RGB-Daten einschließlich aller Bytewerte 0–255,
   Extremwerte, voller/ungerader Batches und festgelegter Reihenfolge verwenden.
   Bildbytes, rohe Ziele und normalisierte numerische Features **vor** dem
   float32-Cast/Transfer vergleichen; anschließend jeden Konvertierungsschritt.
2. CPU-Konversion exakt gegen die CPU-Referenz prüfen. Auf derselben Ziel-GPU
   getrennt messen: bisheriges Array-CPU-div→Transfer, Legacy-GPU-div und eine
   begrenzte Array-Transfer→GPU-div-Diagnose. Rohdaten, float32-Dtype und `/255`
   gleich halten; nicht gleichzeitig Normalisierung, AMP oder Modell ändern.
3. Beide Backends jeweils zweimal mit **demselben vorab festgelegten Batch**,
   bytegleicher Initialisierung, frischem Optimizer und wiederhergestelltem RNG
   vergleichen (Legacy↔Legacy, Array↔Array). Input-Gleichheit, Prognosen/Loss,
   Gradienten sowie Updates getrennt ausweisen; danach Legacy↔Array vergleichen.
   Keine Gewichte oder Warmup-Updates zwischen Vergleichsarmen übernehmen.
4. Konvertierungsdifferenz und verbleibende Kernel-/Update-Abweichungen getrennt
   bewerten. Eine kleine absolute Abweichung allein beweist weder Harmlosigkeit
   noch zufälligen GPU-Nichtdeterminismus; Abweichungen lokalisieren und belegen.

Diese Mikrodiagnose ist **kein** Epochenvergleich, kein zusätzlicher Seed-Sweep
und kein Anlass für einen Vollcache-Build. Ausführungszahlen, Sample-/Quell- und
Codeidentitäten, Geräte, Synchronisationsmethode und Fehlergrößen dokumentieren.

### G-R3 — Minimaler Fix und expliziter Paritätsvertrag

- Bestätigt die Diagnose die Bildskalierung als Ursache, den Array-Pfad minimal
  an die Legacy-float32-Geräteoperation angleichen; batchweise Transfers behalten.
  Historischen Referenzpfad, Cache-Bildbytes, z-scored Features, Ziele, Lernrezept
  und eingefrorene Artefakte nicht für ein grünes Gate verändern.
- CPU-Input-Parität bleibt exakt. Für deterministisch identische Roh-/Input-
  Werte keine allgemeine Gewichtstoleranz als Schlupfloch verwenden. Falls
  trotz angeglichener Konversion messbare GPU-Update-Abweichungen verbleiben,
  separaten Vorschlag mit Selbstvergleich, absoluten/relativen Fehlern und
  Sensitivitätsbezug vorlegen. Input-, Prognose-/Loss- und Update-Toleranzen
  getrennt begründen, vor dem nächsten Abnahmelauf festlegen und reviewen lassen.
  Keine Toleranz automatisch aus dem gerade fehlgeschlagenen Lauf erhöhen.
- Vorab bewusst beschädigte Bild-/Feature-/Zielwerte und falsche Reihenfolge
  als Negativtests einbauen: die zugehörigen Input-/Paritätsgates müssen weiterhin
  auslösen. Keine geänderte Numeric-Semantik oder automatische Cache-Migration.

**Abnahme:** fokussierte Tests für R1–R3 und bestehende E/F/G-/Normalisierungs-
Tests mit tatsächlichen Exitcodes, unabhängiges Parent-Review, positiver echter
GPU-Mikronachweis. Kein reiner CPU-/Mock-Test als GPU-Gleichheitsabnahme.

### G-R4 — Begrenzte G-Wiederholung; H bleibt separat gesperrt

Erst nach R1–R3 und beauftragtem realem Messumfang: G mit unveränderter aktueller
train-only Semantik, `candles+ema50`, Seed 0, Batch 32 erneut ausführen.
Stage 1 zuerst; nur bei bestandenem Gate höchstens vier feste Trainingsbatches
pro Backend plus kurze Validierung mit Teilbatch. Quelle/aktuelle Caches erneut
verifizieren, aber nicht überschreiben oder automatisch neu bauen.

Vorher Wall-/RSS-/VRAM-/Output-Caps numerisch festhalten, einschließlich Setup,
Warmup, Diagnosen und Fehlersicherung. Frühere Caps nicht still erhöhen;
keine Auto-Retries, neuen Dauerjobs, Shutdowns oder fremden Prozessabbrüche.
Neues privates versioniertes Ergebnis mit Paritätsvertrag, Teilrecords,
tatsächlichen GPU-Belegen, Phasenzeiten und konsistentem Status/Exitcode sichern.
Alten fehlgeschlagenen Bericht unverändert behalten; Erkenntnisse als datierten
Nachtrag in `PERF1_RESULTS.md` dokumentieren, insbesondere Rauschen nicht als
schon bewiesene Ursache und `collected=false` nicht pauschal als zweiten Defekt.

**Stopppunkt:** G-Bericht unabhängig prüfen. Erst ein sauberer positiver G-
Nachweis und eine eigene Budgetfreigabe erlauben den bestehenden H-Plan.
Dieser Roadmap-Auftrag selbst ist nur Dokumentation: keine Implementierung,
reale Diagnose, Fits, Commits/Pushes oder Deployments dadurch automatisch starten.

## Vorheriger Folgeplan — 29. Dezember 2026: PERF-1E bis H

Andreas hat nach Review und Diskussion die nachstehende Reihenfolge für Qwen
zur Roadmap beauftragt (Discord `1587422280391331872`). **Für den aktuellen
Einstieg zuerst G-R oben lesen; PERF-1A–F nicht erneut implementieren.** Die ursprünglichen Abschnitte darunter sind
der historische Ausgangsplan; bei Abweichungen hat dieser Nachtrag Vorrang.

### Ausgangsstand und noch offene Nachweise

- Messwerkzeug und Array-Cache sind implementiert (`0dc3ada`);
  [PERF1_RESULTS.md](PERF1_RESULTS.md) enthält die bisherigen Ergebnisse.
- Die gemessene starke CPU-Input-Beschleunigung ist kein gemessener vollständiger
  Trainings-Speedup. Die dortigen 2,16× sind eine Projektion aus Teilmessungen.
  Der alte Whole-Epoch-Helfer vermischt Fit, zusätzliche Abschlussauswertungen
  und Division durch Epochenzahl; daraus keine reine Epochenzeit ableiten.
- Die GPU-Forward-Zahlen sind ohne GPU-Events/Synchronisation nicht als
  Hardware-Rechenzeit abgenommen; die damaligen GPU-Probes endeten als `failed`.
- EMA-Z-Score ist separat implementiert (`21b1ae2`). **Die aktuelle korrigierte
  Semantik ist ab jetzt die gemeinsame Referenz beider Performance-Pfade.**
  Kein Performance-Vergleich zwischen historischem raw-EMA und neuem Z-Score.
- Der normale Serie-1-Runner verwendet noch den Legacy-Eingabepfad. Die alten
  raw-EMA-Array-Caches nicht als aktuelle Trainingscaches übernehmen.

**Entscheidung:** Zuerst Messung und Integration fertigstellen, danach begrenzt
repräsentativer messen. Keine weiteren spekulativen Optimierungen, kein großer
Sweep, kein GPU-Renderer. Neu eingeführte Kosten der Normalisierungsstatistik
zuerst messen; nur bei belegtem Engpass ein eigenes Optimierungspaket vorlegen.

### PERF-1E — Messung reparieren und neue Setup-Kosten sichtbar machen

Umfang: `performance_probe.py`, `serie1_performance_probe.py`,
`serie1_whole_epoch_ab.py` und zugehörige kleine Tests.

1. CPU-Wallzeit weiter monoton messen. Für CUDA/ROCm echte GPU-Events und
   Synchronisation an Messgrenzen nutzen; GPU-Warmup vor Messbeginn abschließen.
   End-to-End-Wallzeit umfasst auch das Ende der eigenen GPU-Arbeit. Keine
   zusätzlichen Synchronisationen nach jeder Zeile im Produktionspfad.
2. Inferenz unter `no_grad`/gleichwertigem Inferenzkontext; sie weiterhin klar
   von Forward/Backward/Optimizer unterscheiden. Ohne übergebenes Modell
   Forward-Zeit als nicht anwendbar kennzeichnen, nicht nahezu null als Beweis
   für vernachlässigbare Modellkosten ausgeben.
3. Echten GPU-Nachweis sammeln: Modell-/Tensor-Geräte, Runtime, zeitlich korrekt
   gemessene Operationen und eigener Peak-Speicher. Allocated/Reserved sowie den
   Geltungsbereich der Torch-Allocator-Messung benennen; fremde Prozesse/VRAM
   nicht als eigenen Verbrauch melden. Keine GPU verfügbar: ablehnen/skippen,
   nie still auf CPU fallen. `completed` muss mit Nachweisen erreichbar sein;
   fehlender Nachweis bleibt `failed` mit konsistentem Nichtnull-Exitcode.
4. Setup separat ausweisen: Quellprüfung/Hashes, Eligibility, Fit der train-only
   Normalisierungsstatistik, Cache-Build/Öffnen/Verifizieren und Modellaufbau.
   Setup bleibt innerhalb des harten Gesamtbudgets, verschwindet aber nicht in
   einer angeblichen Warm-Epochenzeit.
5. Insbesondere `fit_numeric_zscore` begrenzt profilieren: es ruft momentan
   `_ema_vector` je Trainingszeile auf, wodurch wiederholte Historien-/EMA-
   Berechnung entstehen kann. Eine kleine Diagnose-Teilmenge ist nur für
   Kostenmessung erlaubt; deren Statistiken dürfen nicht als vollständige
   Trainingsstatistiken in echte Läufe/Caches eingehen. Bei untragbarer
   Hochrechnung stoppen und Messbefund vorlegen, nicht blind den Vollfit starten.

**Tests/Abnahme:** CPU-/Nicht-GPU-Fehlerfälle synthetisch prüfen; getrennt einen
begrenzten positiven echten GPU-Smoke-Test nachweisen, sobald beauftragt.
Gemockte Events, `cuda_available=true` oder Exit 0 bei `status=failed` genügen
nicht. Messwiederholungen, tatsächlich konsumierte Beispiele, Warmup und
Abbruch/Exitcodes korrekt zählen. Die historischen Berichte nicht überschreiben;
neue Berichte eindeutig versionieren.

### PERF-1F — Normalisierten Array-Pfad im bestehenden Trainer anbinden

Umfang: `cnn_v2_training.py`, `v2_array_cache.py`, `serie1_ablation.py` sowie
Paritäts-/Integrations-/Normalisierungs- und Runner-Tests.

- **Keinen zweiten Trainer schreiben.** Eine explizite Backend-Auswahl am
  vorhandenen Batch-Einstieg ergänzen und durch Fit, epochale Validierung,
  Abschlussauswertung und Reportpfad führen. Die bestehende Vierer-Rückgabe von
  `_batch_tensors` einschließlich optionaler roher Ziele beibehalten; Array-
  Batches über den vorhandenen `ArrayCache.batch_tensors`-Pfad beziehen.
- Runner-Schalter im bestehenden Umgebungsvariablen-Stil vorsehen:
  `SERIE1_INPUT_BACKEND=legacy|array`, Default weiterhin `legacy`;
  `SERIE1_ARRAY_CACHE_ROOT` für `array` zwingend. Fehlende/inkompatible Caches
  sind Fehler, kein stiller Legacy-Fallback oder automatischer Voll-Build.
- Cache-Vertrauen gegen die **aktuelle Anforderung** prüfen: vollständige
  Quelle, Spec, eligible Zeilen/Splits/Reihenfolge, numerische Semantikversion
  und auf eligible TRAIN gefittete Stats binden. Erwartete Identität nicht
  lediglich aus dem zu prüfenden Manifest übernehmen.
- Alte raw-EMA-Array-Manifeste auch bei korrekten Payload-Prüfsummen technisch
  ablehnen. Korrigierte numerische Semantik/Stats explizit in Cache-, Run- und
  Modell-/Vorverarbeitungsnachweisen kennzeichnen; die alte unverändert
  deklarierte Input-Signatur allein unterscheidet raw und Z-Score nicht.
- Historische RAW-Pickle-Rendercaches dürfen nur über den korrigierten Legacy-
  Ausgabepfad mit TRAIN-Normalisierung dienen. Der bisherige
  `ReadOnlyRenderCache` liefert rohe Werte und ist **nicht** ungeprüft die neue
  Paritätsreferenz. Im Benchmark keine historischen Cache-Dateien beschreiben;
  fehlende Daten führen zu Abbruch statt Render-Fallback auf dem Original.
- Beide Pfade verwenden dieselben vollständigen TRAIN-Stats, Bild-/Zielwerte,
  Batchgröße, Reihenfolge, Float-Dtypes, Modellinitialisierung, Loss, Adam-
  Parameter und Best-Checkpoint-Regeln. Validation beeinflusst die Stats nicht.
  Ein normalisierter Vollcache-Build ist ein eigener budgetierter Setup-Schritt;
  keine historischen Caches überschreiben oder automatisch beim Runnerstart bauen.

**Tests/Abnahme:** exakte CPU-Input-/Batch-Parität zur korrigierten Referenz,
Z-Score-/Leakage-Prüfungen, kein EMA/mehrere EMA-Dimensionen, Teilbatches,
falsche Quelle/Train-Reihenfolge/Stats, altes raw-EMA-Manifest und fehlender Cache.
Mit kleinen synthetischen Daten beide Backends durch echten Fit + Validierung +
Abschlussauswertung prüfen; festes gemeinsames Initialmodell und frischer
Optimizer pro Pfad. Prognose-/Update-/Metrik-Toleranzen vor realem Vergleich
festlegen, Unterschiede/Maximalfehler berichten. Tests müssen belegen, dass der
Array-Pfad tatsächlich verwendet wird, nicht unbemerkt doch Legacy lädt.

### PERF-1G — Stufenweise reale Trainingsprobe, erst klein

Nach unabhängiger Prüfung von E/F und einem expliziten Messauftrag:

1. Tatsächlich verfügbare CPU/RAM/VRAM/Platte und konkurrierende Arbeit auf der
   Ziel-GPU prüfen. Caps für Gesamtwallzeit, RSS, eigenen GPU-Speicher und neue
   Ausgabebytes **vorher numerisch** festhalten. Keine unbeschränkten Defaults;
   GPU-Tests ohne Hardware sind Skips und kein Go für die nächste Stufe.
2. Nur feste Entwicklungsdaten, Arm `candles+ema50`, Seed 0, Batchgröße 32.
   Zuerst **ein echter Trainingsbatch pro Backend** mit identischen Eingaben
   und Initialzuständen: Forward, Backward, Optimizer, Geräte und Speicher prüfen.
   Nur bei Erfolg auf höchstens vier feste Batches pro Backend erweitern.
   Eine kurze feste Validierungsprobe einschließlich Teilbatch separat messen.
3. Reale Proben brauchen verifizierte vollständige TRAIN-Stats und aktuelle
   Cache-Semantik. Falls sie fehlen, Setup-Aufwand erst separat begrenzt prüfen
   und freigeben lassen. Kleine Diagnose-Stats sind kein Ersatz. Normalisierten
   Vollcache nicht versteckt innerhalb der Mikroprobe neu erzeugen.
4. Cold-Setup versus Warm-Training/Validierung getrennt ausweisen; danach
   realistische Laufzeit- und Speicherprojektion für die Epochenprobe vorlegen.
   Bei Paritätsfehlern, Cap-Verletzung oder nicht tragbarer Projektion stoppen.

Warmup nur innerhalb des Budgets auf wegwerfbaren Modell-/Optimizer-Kopien.
Danach für jede Vergleichsmessung denselben gespeicherten Initialzustand,
frischen Optimizer und gleichen CPU-/GPU-RNG-Zustand herstellen. Keine
Warmup-Updates oder Gewichte des ersten Pfades in den zweiten übernehmen.

### PERF-1H — Repräsentativer echter GPU-Epochenvergleich

Erst nach positivem G-Bericht und Freigabe des konkreten Epochenbudgets.
**Ein Arm, ein Seed, je Backend genau eine vollständige Trainings- plus
Validierungsepoche auf derselben Ziel-GPU.** Also ein Legacy- und ein Array-
Messdurchlauf, keine weiteren Seeds/Arme/Epochen und keine neue Serie.
Für die bekannte Kohorte 18.496 eligible Train- und 6.192 Validation-Zeilen
vor Ort nachzählen und Identität binden; Teilbatches nicht unterschlagen.

- Beide Pfade wirklich ausführen und messen. Keine Array-Epochenzeit aus
  `Legacyzeit minus Inputzeit plus Arrayzeit` berechnen und als Messung ausgeben.
- Primäre Epochen-Wallzeit: vollständige Trainingsbatches mit Optimizer-Updates
  plus **genau der epochale Validierungsdurchlauf**. Zusätzliche finale MSE-/
  Vorhersageauswertung, Best-State-Restore, Checkpoint-/Report-I/O und Setup
  separat ausweisen; Gesamtjob-Wallzeit vollständig zusätzlich berichten.
  Bestehende fachliche Abschlussprüfungen nicht für eine bessere Zahl streichen.
- Gleiches normalisiertes Inputmanifest, Initialmodell, RNG-/Runtime-/Thread-
  Einstellungen und gleiche Operationsfolge; Warmup und Cachingzustand offenlegen.
  Durchläufe nicht gleichzeitig starten. Kein Batchgrößen-/AMP-/Worker-Tuning.
- Neue private Berichte mit Code-/Source-/Semantikidentitäten, effektiven Caps,
  tatsächlichen Batches/Zeilen, Phasenzeiten, GPU-Events, RSS/VRAM, Parität,
  Prognose-/Metrikfehlern, Prozessstatus und Exitcodes sichern. Checkpoints/
  Vorverarbeitung für Replay der neuen Probe erhalten; Originale unverändert.
- Ressourcenlimits von Setup bis Report anwenden; eigener erfasster Prozess/
  Supervisor, keine Auto-Retries, kein Beenden fremder Jobs oder PC-Shutdown.

**Abschluss:** tatsächlichen Speedup als Verhältnis der beiden gemessenen
Epochenzeiten ausgeben, aber bei einem Paar keine statistisch abgesicherte
Stabilität behaupten. Wiederholungen sind ein weiterer begrenzter Auftrag.
Input-Speedup, gemessener Epochen-Speedup und hochgerechnete Serienzeit getrennt
berichten. Das Ergebnis ist eine Performance-Abnahme, kein Modellgütebeleg und
keine automatische Freigabe für weitere Epochen, Sweeps oder Nachtjobs.

### Qwen-Übergabe und Stopppunkte

E → F → unabhängige Tests/Review → genehmigtes G → Budgetentscheidung →
genehmigtes H → Ergebnisreview. Erst dann über weitere Optimierung/Forschung
entscheiden. Zuständige Nachweise in einem neuen datierten Abschnitt von
`PERF1_RESULTS.md` verlinken; frühere Messzahlen nicht rückwirkend umdeuten.

Ein späterer Implementierungsauftrag kann E/F und kleine synthetische Tests
gemeinsam freigeben. Der vorliegende Auftrag ändert **nur die Dokumentation**;
er startet keine Implementierung oder reale Messung. Reale Fits, große Cache-
Builds und Epochenprobe brauchen den dazu passenden expliziten Umfang und
Budgets. Keine Installationen, Commits/Pushes, Deployments oder Dienste ableiten.

## Historischer Ausgangsplan — 28. Dezember 2026

## Auftrag und Grenzen

**Ziel:** Die Eingabe-/Trainingspipeline so vermessen und beschleunigen, dass
weitere Versuche ein gemessenes, tragfähiges Ressourcenbudget bekommen. Eine
Beschleunigung darf die Forschungsfrage oder konsumierten Daten nicht ändern.

**Rollen:** Qwen4 implementiert abgegrenzte Teilpakete; Parent-Agent definiert
Tests/Review und prüft unabhängig. Eigene Erfolgsmeldungen des Coding-Agenten
ersetzen keine ausgeführten Tests oder gemessenen Abnahmen.

Diese Dokumentation erteilt keine Implementierungs-, Benchmark-, Forschungsfit-,
Installations-, Deployment- oder Git-Abschlussfreigabe. Die nachfolgenden
Schritte sind der Arbeitsauftrag für eine spätere ausdrückliche Beauftragung.
Code und kleine synthetische Tests, reale Ressourcenmessungen, reale Optimizer-
Schritte, große Cache-Builds und neue Serien bleiben unterscheidbare Freigaben.

### Nicht-Ziele

- Kein GPU-Renderer als vorweggenommene Lösung; keine neue Modellarchitektur.
- Keine Änderung von EMA-/Zielskalierung, Loss, Lernrate, Seeds, Batchgröße,
  Reihenfolge, Horizon, Bildern, Zielwerten oder Vergleichskohorte zugunsten
  einer besseren Zeitmessung.
- Keine Normalisierungskorrektur im Performance-Commit verstecken. Der Befund
  „Spec nennt train-only-zscore, EMA wird bisher roh übergeben“ wird als
  separates semantisches Folgepaket behandelt und erhält neue Version/Nachweise.
- Kein neuer Zugriff auf 2025, keine Optimierung anhand eines Schlusstests.
- Keine Änderung/Überschreibung der abgeschlossenen Serie-1-Artefakte, der
  frozen v1-Module, bestehender Dienste oder laufender Ollama-Sitzungen.
- Keine zusätzliche Parallelisierung mit mehreren Workern im ersten Schritt.

## Ausgangslage: belegt versus noch zu messen

- Das reale results.json enthält sechs abgeschlossene Ergebnisdatensätze mit
  jeweils 30 Epochen. Die bisherige GPU-Serie dauerte laut Laufdokumentation
  rund zehn Stunden; die alte Zwei-bis-drei-Stunden-Projektion ist überholt.
- Eligibility-Nachrechnung ergibt **18.496 train + 6.192 validation = 24.688**
  verwendbare Beispiele. Die im bisherigen Ergebnis-Header gespeicherten
  18.528 Trainingszeilen stimmen nicht mit dieser Eligibility-Nachrechnung
  überein. Der Benchmark muss tatsächliche eligible Zeilen identifizieren,
  nicht die alte Dokumentationszahl übernehmen.
- Codebefund: wiederholtes Öffnen/Deserialisieren von Einzel-Pickle-Dateien,
  Aufbau von Python-Objekten, Tensorerzeugung/Transfer je Zeile sowie skalare
  GPU-Rückgaben sind plausible Warm-Path-Kosten. Echte physische SSD-I/O,
  Betriebssystem-Dateicache und CPU-Deserialisierung sind nicht gleichzusetzen.
- Der einmalige Cold-Path umfasst Historienprüfung/Fenster, EMA, Rasterisierung,
  PNG-Kodierung/-Dekodierung und persistentes Schreiben. Ein Zeitwert für
  v2_row_input ist keine isolierte Rasterisierungs-Messung.
- GPU-Unterauslastung ist ein Symptom. Die bisherigen Auslastungswerte ergeben
  noch keine belastbare prozentuale Zeitaufteilung über diese Ursachen.

## Code-Einstiegspunkte und geplante Ergänzungen

Vor Bearbeitung AGENTS.md/GRAPHIFY.md beachten und den lokalen Graph konsultieren.
Die folgenden Module wurden als aktuelle Einstiegspunkte im Code geprüft:

- `scripts/serie1_ablation.py`: Experimentarme, Quelle, Seeds, Cache-Wiederverwendung.
- `src/market_trader/cnn_v2_training.py`: `V2Cache`, `_load_disk`, `row`,
  `v2_row_input`, `_batch_tensors`, `_mse_over`, `fit_v2_model`, `v2_evaluate`.
- `src/market_trader/chart_images_v2.py`: `_consumed`, `render_candles`, `_png`.
- `src/market_trader/image_pixels_v2.py`: `_decode`, `tensor_values`.
- `src/market_trader/numeric_input.py`: `ema_features`, `_ema_series`.

**Geplante neue Dateien** (existieren durch diesen Plan noch nicht):

- `src/market_trader/performance_probe.py`: begrenzte Messung und JSON-Bericht.
- `scripts/serie1_performance_probe.py`: schmaler CLI-/Supervisor-Einstieg.
- `src/market_trader/v2_array_cache.py`: erst nach Messentscheidung; kompakter Cache.
- `tests/test_performance_probe.py`, `tests/test_v2_array_cache.py`,
  `tests/test_v2_batch_parity.py`: Testverträge dieses Pakets.

Bestehende Standardpfade bleiben zunächst unverändert; eine optimierte Backend-
Auswahl muss explizit sein, bis Parent-Review und Parität nachgewiesen sind.

## PERF-1A — Referenz, Stichprobe und Messvertrag (zuerst)

### Eingaben und Schnittstelle

Geplante CLI: `scripts/serie1_performance_probe.py`, kein Import mit Auto-Start.
Pflichtargumente: `--source-run`, `--output-dir`, `--arm`, `--model-seed`,
`--mode`, `--backend`, `--device`, `--max-wall-seconds`, `--max-rss-mib`, `--max-vram-mib`,
`--max-output-mib`. `--mode` akzeptiert `warm`, `cold` oder `compute-only`;
`--backend` zunächst `legacy`, später `array`; `--device` explizit `cpu` oder
`cuda`. Nicht verfügbare angeforderte GPU führt zu einem Fehler, nicht still zu CPU.

`--arm` ist `candles` oder `candles+ema50`; Specs kommen geprüft aus der
referenzierten Serie. Gemeinsame Eligibility mit min_history=50 für beide Arme
erhalten. `--model-seed` initialisiert für den Compute-Vergleich ein frisches,
untrainiertes `CnnV2Model` identisch auf beiden Pfaden. Dessen Durchsatz/
Prognosen nicht als Forschungsresultat oder historischen Checkpoint ausgeben.

Technische kleine Standardwerte für die spätere Messbeauftragung:
`--sample-count 128 --batch-size 32 --warmup-batches 1 --repeats 3`.
Keine Standardausführung über die ganze Kohorte. Batchgröße muss zum
freigegebenen Referenzvergleich passen; eine kleinere Ressourcen-Stichprobe ist
als solche zu kennzeichnen, nicht als Vergleich zum alten Batch-32-Lauf.

Budgetwerte sind vor realer Ausführung explizit einzutragen und mit tatsächlich
freiem RAM/VRAM/Plattenplatz abzugleichen. Fehlende/negative/nichtendliche Werte,
bool-als-int, zu große Stichproben oder ungültige Kombinationen ablehnen.
Kein durch diesen Plan implizit genehmigter realer Messlauf.

### Feste Stichprobe

- Aus verified development-only Quelldaten/Specs die eligible Zeitpunkte
  rekonstruieren, geordnet nach Split und Entscheidungszeit. Keine komplette
  Bilderzeugung, um nur die Zeilenliste zu erhalten.
- Eine feste, über train/validation verteilte Teilmenge wählen; IDs,
  Entscheidungszeiten, Reihenfolge, Selektionsregel und Digest speichern.
  Stichprobengröße gerade und mindestens vier; je Split gleich viele,
  gleichmäßig über die sortierte eligible Reihe verteilte Indizes einschließlich
  der Randpunkte. Auswahl rein deterministisch mit ganzzahliger Abrundung;
  zu kleine Splits ablehnen, weder Duplikate noch stilles Nachziehen.
- Jeder Backend-Vergleich konsumiert exakt diese Stichprobe, dieselbe Batch-
  Aufteilung und denselben Gerät-/Thread-/Runtime-Kontext. Teilbatch einschließen.
- Für Cold-Tests historisch gleiche Quelldaten verwenden; keine Test-/2025-Daten.
  Messung ist keine neue unabhängige Modellbewertung.

### Referenz und Safety

- Alte Cache-/Ergebnisdateien nur lesen, nicht reparieren oder neu beschreiben.
  Ausgaben ausschließlich in einem neuen privaten Verzeichnis außerhalb Git.
  Warm-Probe benötigt einen strikt lesenden Legacy-Adapter: bei Cache-Miss oder
  ungültigem Eintrag abbrechen, nicht `V2Cache.row` mit dessen schreibendem
  Render-Fallback auf dem historischen Cache ausführen. Cold-Probe nutzt einen
  eigenen neuen Cache unter dem Output-Verzeichnis. Vorprüfung/Identitäts-Hashes
  als separate Setup-Zeit berichten; sie bleiben Teil des harten Gesamtbudgets.
- Besitz, reguläre Dateien, Symlinks, erlaubte Größen und Quellidentitäten prüfen;
  keine beliebigen fremden Pickles laden. Alte schwache Cache-Keys sind kein
  Herkunftsnachweis. Ohne bestätigte Quelle/Migrationsregeln Fail-Closed.
- Messprozess über einen Supervisor mit hartem Zeitlimit und erfasstem Child-PID
  ausführen. RSS/VRAM/Ausgabewachstum begrenzen; bei Überschreitung nur eigene
  Child-Prozesse stoppen, Abbruch dokumentieren, keine Auto-Retries.
- CPU-only Tests laufen ohne GPU; GPU-Test wird als übersprungen ausgewiesen,
  nicht als GPU-Nachweis. Der Host darf für Messungen nicht unbemerkt mit
  konkurrierendem Ollama/Training ausgelastet werden; nichts automatisch beenden.

## PERF-1B — Instrumentiertes Profil und uninstrumentierte Referenz

Zuerst den unveränderten Legacy-Pfad messen, dann die Hypothesen priorisieren.

### Drei getrennte Messarten

1. **Warm:** vorhandene Cache-Daten lesen → deserialisieren/Objekte aufbauen →
   CPU-Batch bereitstellen → Host-to-Device → Forward/Validierung → Ergebnisrückgabe.
2. **Cold:** eigener kleiner, bisher leerer Anwendungs-Cache → Historie/Fenster,
   EMA, Rasterisierung, PNG encode/decode, Array-Konversion und Schreiben getrennt.
   Betriebssystem-Cache nicht systemweit leeren; Zustand/Unsicherheit ausweisen.
3. **Compute-only:** einmal vorbereiteten, identischen Batch mit demselben
   eingefrorenen Modellzustand wiederholt auswerten. Kein Optimizer-Schritt im
   Standardmodus. Dies ist eine Inferenz-Untergrenze, keine gemessene komplette
   Trainings-Epochenzeit. Eine separate Ein-Batch-Trainingsprobe braucht Freigabe.
   Für Aussagen zur vollständigen Trainingspipeline ist zusätzlich eine begrenzte,
   genehmigte Messung einschließlich Forward, Backward und Optimizer nötig; bis
   dahin nur Input-/Inferenzbeschleunigung belegen, keine Trainingsbeschleunigung
   oder vollständige Trainings-Performance-Abnahme behaupten. Diese Probe nutzt
   einen wegwerfbaren Modell-/Optimizer-Zustand, nicht historische Checkpoints.

CPU-Zeitpfade und Aufrufzahlen mit einem begrenzten CPU-Profil erfassen. Für
GPU-Abschnitte GPU-Events/Profiler nutzen und an sinnvollen Messgrenzen
synchronisieren, nicht aus asynchronen Dispatch-Zeiten Hardwarezeiten ableiten.
Keine zusätzlichen Synchronisationen nach jeder Zeile im Produktionspfad.
Instrumentiertes Profil und uninstrumentierte End-to-End-Zeit separat berichten;
Messinstrumentierung darf nicht selbst den behaupteten Engpass erzeugen.
Überlappende CPU-/GPU-Zeiten nicht zu einer fiktiven Gesamtlaufzeit addieren.

### Versionierter Messbericht

`performance.json` (geplantes Format `market-trader.serie1-performance.v1`):

- Status `completed`/`aborted`/`failed`/`skipped`, reale Prozess-Exitcodes und
  Gründe, Zeitstempel; fehlende GPU-Messung nie als Null-Sekunden-Erfolg.
- Code-Commit/Dirty-Status, relevante Code-/Spec-/Datensatz-/Kohortenkennungen,
  Manifest der Stichprobe; Python/Torch/ROCm, Gerät und Thread-Konfiguration.
- Angeforderte und tatsächlich gemessene Batches/Beispiele, Warmup-Werte,
  Wiederholungen und jeweilige Batchgröße; auch bei Abbruch exakte Zählwerte.
- End-to-End-Zeit, Batch-Latenzen, Median/Streuung und Samples/s; getrennte
  Komponenten nur mit dokumentierter Messmethode. Cache-Hits/-Misses, Dateien/
  Bytes, Deserialisierungen und Transfers als Aufrufzähler.
- Initialer freier Speicher/Platz, Prozess-Peak-RSS, GPU-Peak-Speicher soweit
  verfügbar, tatsächliche Output-Größe und die wirksamen Caps.
- `measured` versus `projected` explizit trennen. Projektion berücksichtigt
  einmalige Erstaufbereitung, Warm-Training, Validierung und Wiederverwendung
  über Seeds. Kleine Stichprobe nicht als bewiesener Gesamtdurchsatz ausgeben.
- Rangfolge der belegten Engpässe und Entscheidung für **eine** nächste Änderung.
  Keine vorab festgeschriebene Zwei-Stunden-Zusage oder GPU-Auslastungsquote.

## PERF-1C — Nur den belegten Hauptengpass ändern

Bevorzugter Kandidat nach bestätigtem Warm-Path-Befund: kompakter Array-/Memmap-
Cache und zusammenhängende CPU-Batches statt pro-Zeile-Pickle und Python-Tupel.
Wenn Messung eine andere Hauptursache zeigt, Zwischenbericht vorlegen, nicht
ungefragt mehrere Architekturänderungen kombinieren.

### Array-Cache-Vertrag (geplante Schnittstelle)

`build_array_cache(source, spec, output_dir, budget)` erzeugt eine neue Version;
`open_array_cache(path, expected_identity)` öffnet ausschließlich lesend;
`read_batch(indices)` liefert Images, numerische Features und rohe Ziele in der
angeforderten Reihenfolge. Auch keine EMA-Dimension, Teilbatches und Fehlerpfade
müssen eindeutig funktionieren. Kein stiller Wechsel des Input-/Modellvertrags.

- Image-Payload: kompakte RGB-Bytes, `uint8 [N,C,H,W]`. In der Batchbildung
  weiterhin exakt der bisherigen `/255`-Skalierung und float32-Verarbeitung folgen.
- Numerische Rohwerte und Ziele: little-endian float64, um die bisherige Python-
  float-Präzision für spätere Batch-Casts/rohe Zielmetriken zu erhalten. Noch
  **keine** neue EMA-Standardisierung. Bei numerischer Dimension null kein
  ungültiges Null-Byte-Memmap erzwingen; Form im Manifest explizit festhalten.
- Arrays read-only mappen, höchstens begrenzte Batches materialisieren. Kein
  Vollkohorten-Tensor im RAM/VRAM und keine komplette Python-Tupel-Kohorte laden.
- Manifest enthält vollständige relevante Daten-/Zeilenidentität, Reihenfolge,
  Splits/Eligibility, Shapes, Dtypes, Input-Spec und Transformations-/Codeversionen
  sowie Größen/Prüfsummen jedes Payloads. Länge und erster/letzter Kurs reichen
  nicht als Identität. Falsche Daten/Recipe auch bei gleicher Shape ablehnen.
- Neues privates Verzeichnis, Schreiben über temporäre eigene Dateien,
  Abschlussmanifest erst nach vollständiger Prüfung veröffentlichen. Abbruch/
  Disk-full lässt keinen lesbar als vollständig markierten Cache zurück.
- Kein blindes Übernehmen der alten Pickles in das neue Format: bestätigte
  Herkunft und semantische Prüfung beziehungsweise begrenzte Neuerzeugung aus
  verifizierten Quellen erforderlich. Ein vollständiger neuer Kohorten-Build
  bleibt ein eigener Ressourcen-/Ausführungsschritt, kein Import-Nebeneffekt.
- Cache-Wiederverwendung bei unveränderten Eingaben muss nachgewiesen werden;
  Änderungen an Dateninnerem, Vorverarbeitung oder Zeilenreihenfolge invalidieren.

Erst danach GPU-Transfer auf Batch-Ebene bündeln. Dtype und Reihenfolge erhalten.
Zusätzliche Optimierungen (Pinned Memory/Prefetch, größere Batches, weitere
Worker, veränderte Reduktionsreihenfolge) separat messen und abnehmen, nicht
als stillen Teil dieser ersten Änderung einführen.

Wenn Cold-Aufbereitung danach weiter dominiert: einmalige Validierung,
indexierte kausale Fenster, vorab berechnete kausale EMA-Reihen und direkter
Pixel-/Tensorpfad ohne PNG-Roundtrip sind **Folgekandidaten**, keine gleichzeitig
freigegebenen Änderungen. Audit-PNG/Pixelgleichheit, Verfügbarkeit und EMA-
Initialisierung bleiben verbindlich; GPU-Rendering erst nach neuem Profilbefund.

## PERF-1D — Tests, Parität und Abschlussgate

Vor Produktionsänderungen RED-Tests formulieren; kleine synthetische Fixtures
nutzen. Keine echten Forschungsfits als Unit-Test oder Import-Nebeneffekt.

### Pflichtfälle für die geplanten Tests

- Probe: ungültige Caps, keine Auto-Ausführung, stabile Stichprobe/Batchreihenfolge,
  Warmup getrennt von Messzählung, Cold/Warm getrennt, Abbruch/Child-Exitcode,
  sauberer Ressourcenabbau, keine falsche GPU-Abnahme bei Skip oder Timeout.
- Cache: Bytes/Shapes/Dtypes/Zeilen- und Splitbindung; kein EMA/mehrere EMA-
  Dimensionen; Teilbatch; veränderte innere Candle trotz gleicher Randwerte;
  falsche Recipe, beschädigter Payload, Größen-/Symlink-/Rechtefehler;
  unterbrochener Build/Disk-full darf keinen gültigen Cache publizieren.
- Batch-Parität: identische Bildbytes, numerische Rohwerte und rohe Ziele;
  identische float32-Batchwerte und Reihenfolge gegenüber dem Legacy-Pfad.
  Für unveränderte CPU-Konversion exakte Gleichheit verlangen, nicht eine
  großzügige Fehlertoleranz statt eines Tests.
- Modell-Parität: dasselbe feste Modell/Checkpoint und dieselben Batches;
  Prognosen und MSE vergleichen. Für GPU-Numerik Toleranz vorher begründet
  festlegen und tatsächlich gemessenen Maximalfehler berichten, keine universelle
  Bitgleichheitsgarantie. Optimizer-Parität zusätzlich auf winziger synthetischer
  Fixture mit identischer Initialisierung, Updates und Batchreihenfolge prüfen.
- v1-Schutz: bestehende frozen v1-Dateien/-Artefakte unverändert; relevante
  Bestandstests grün. GPU-Tests bei fehlender Hardware klar separat ausweisen.

Die historischen sechs Fits besitzen im bisherigen Ergebnisartefakt nicht alle
für einen vollständigen Checkpoint-/Kurven-Replay nötigen Daten. Dieses Gate
behauptet daher keinen nachträglichen vollständigen Replay dieser Fits und
startet sie nicht heimlich neu. Alte Resultate unverändert archivieren.

### Vergleich und Fertig-Kriterien

1. Messbericht für Legacy und ausgewählten neuen Pfad auf derselben Stichprobe,
   Datenbasis, Batchgröße und Hardware mit Wiederholungen liegt vor.
2. Die Änderung reduziert den nachgewiesenen Engpass und verbessert die
   uninstrumentierte End-to-End-Zeit über die beobachtete Messstreuung hinaus;
   RSS/VRAM/Platte bleiben innerhalb der freigegebenen Caps. Bei keinem klaren
   Gewinn als erfolglosen Kandidaten berichten, keinen schnelleren Weg behaupten.
3. Input-/Batch-/Prognose-/Metrik-Parität sowie Fehlerfälle geprüft; kein
   abgeschwächtes Validierungsgate oder versteckter Semantikwechsel.
4. Fokussierte Tests und geeignete Bestandssuiten mit echten Exitcodes
   dokumentiert; unabhängiges Parent-Review ohne offene Blocker.
5. Neuer Ressourcen-/Laufzeitvorschlag für weitere Serien, klar als Projektion
   gekennzeichnet; keine automatische Forschungs-/Nachtlauf-Freigabe.

### Arbeitsreihenfolge für Qwen4

1. PERF-1A/B: Tests und Messwerkzeug implementieren, synthetisch prüfen; dann
   anhalten und reale kurze Messung separat freigeben lassen.
2. Reale begrenzte Referenzmessung auswerten, Hauptursache und Kandidat festhalten.
3. PERF-1C: nur den ausgewählten Kandidaten mit RED/GREEN und kleineren Fixtures
   umsetzen; keine Normalisierung oder Modelländerung mitnehmen.
4. PERF-1D: unabhängige Paritäts-/Fehler-/Bestandsprüfung; kurzen A/B-Benchmark
   separat freigeben und erst danach messen.
5. Ergebnisse in einem neuen Performance-Abnahmebericht festhalten und Graphify
   nach Codeänderungen aktualisieren. Kein Commit/Push/Deploy ohne Freigabe.

**Danach, getrennt:** Trainingsrezept/Normalisierung und vollständige künftige
Run-Nachweise korrigieren (Kurven, Modell/Checkpoint, Vorhersagen, Provenienz und
eligible Zählwerte) → kleiner genehmigter Kontrolllauf → weitere Forschung.
Mehr Epochen sind kein Ersatz für diese Prüfungen; Underfitting ist durch die
Serie-1-Zusammenfassungen allein nicht nachgewiesen.
