# CNN-Forschung & Run-Sweeps — Roadmap (Plan, kein Code)

## Aktuelle Priorität — 1. Januar 2027: A-DEVICE nach technischem A-Abbruch

Qwen-Einstieg: **[LEARN1_REPAIR_PLAN.md — A-DEVICE-1–3](LEARN1_REPAIR_PLAN.md)**,
Andreas `1588613920589877319`. A-CORRECTED scheiterte vor Input-Proben mit
Exit 2 an indexlosem `cuda` für den Allocator. AMD/ROCm bleibt unverändert;
internen Torch-Index korrekt auflösen, API-nah testen und Limiter-Status ehrlich
berichten. Nach separat genehmigter Umsetzung unabhängig prüfen/STOPP, dann
neues A-Manifest vorschlagen. [Befund](LEARN1_RESULTS.md). Jetzt nur Doku,
kein Run/Retry, größere Caps, Stack-Wechsel oder B/C/EMA/H-Neustart.

## Vorherige Priorität — 1. Januar 2027: A-CORRECTED vor B

Qwen-Einstieg: **[CNN_LEARNING_READINESS_PLAN.md — A-CORRECTED-1–4](CNN_LEARNING_READINESS_PLAN.md)**,
Andreas `1588577328206839950`. Die beiden R-S-Lücken sind synthetisch geprüft
geschlossen; nicht erneut reparieren. Jetzt konkretes Manifest/Pfade/Identitäten
und Caps vorbereiten, separate Freigabe abwarten, dann genau einen echten GPU-
Input-Lauf auswerten. Nach unabhängiger A-Abnahme STOPP; B erst separat mit
Tiny-Fit plus zwei Kontrollen freigeben. [Evidenz](LEARN1_RESULTS.md).
Dieser Dokumentationsauftrag startet keinen Run, kein B/C/EMA/H-Neulauf.

## Vorherige Priorität — 1. Januar 2027: LEARN-1R-S vor weiteren Fits

Qwen-Einstieg: **R-S1–R-S3 oben in [LEARN1_REPAIR_PLAN.md](LEARN1_REPAIR_PLAN.md)**,
Andreas `1588554708812046458`. R1–R5 sind implementiert; jetzt nur die beiden
nachgestellten Übergaben reparieren: GPU-Bericht→Gate und vollständiger
Final-Readback, mit echten Produzent-Verbraucher- und Mutationstests. Aktuelle
[Abnahme ist eingeschränkt](LEARN1_RESULTS.md). Nach separater Umsetzung
unabhängiges Review/STOPP, danach A-Manifest entscheiden; kein automatisches
A/B/C, kein H-Neulauf. Dieser Nachtrag startet weder Codearbeit noch Runs.

## Vorherige Priorität — 1. Januar 2027: LEARN-1R vor weiteren Fits

**Qwen zuerst [LEARN1_REPAIR_PLAN.md](LEARN1_REPAIR_PLAN.md) lesen lassen.**
Andreas `1588533465958326396`: vier Review-Lücken als begrenztes R1–R5-Paket
vorbereiten. A/input liefert Reaktionen am untrainierten Modell, aber nur
9/16 echte Bildänderungen; VRAM-Enforcement, finale Parent-Persistenz und
A+B-Voraussetzung für C müssen repariert/geprüft werden.
Aktuelle Evidenz: [LEARN1_RESULTS.md](LEARN1_RESULTS.md).

Reihenfolge: separate Umsetzungsfreigabe → R1–R5 mit synthetischen Tests →
unabhängiges Review/STOPP → Entscheidung zum neuen A-Nachweis → B mit eigenem
Run-Manifest → B-Interpretation → C mit eigener Freigabe. Dieser Auftrag
ändert nur Dokumentation, startet weder Implementierung noch Runs. H bleibt
abgeschlossen; kein EMA-Sweep oder pauschaler Underfitting-Befund.

Planungsstand: 30. Dezember 2026. **Neue Planpakete sind noch keine Umsetzung.**
Kein Code, keine Deployments, keine Fits daraus abgeleitet. Freigaben pro
Phase erfolgen separat (mensch-im-Loop, wie bei AP9).

## Vorherige Priorität — 31. Dezember 2026: LEARN-1 vor EMA-Ablation

Andreas, Discord `1588154025273204861`: erst prüfen, ob Eingabeänderungen
ankommen und das Modell ausreichend lernen kann; EMA nicht voreilig abwerten.
Qwen-Vertrag: [CNN_LEARNING_READINESS_PLAN.md](CNN_LEARNING_READINESS_PLAN.md).

**H ist abgeschlossen:** `perf1h-hm4run6144`, Exit 0, exakte Parität,
gemessene 6,39-fache warme Epochenbeschleunigung; keine Modellgüte-Aussage.
H/H-M4 nicht wiederholen. Neuer Auftrag in Reihenfolge:
1. **LEARN-1A:** echte Roh-/Tensoränderungen, gewollte Invarianzen und feste
   Modellprognosen auseinanderhalten; Bild-/EMA-Zweig getrennt untersuchen.
2. **LEARN-1B:** Tiny-TRAIN-Fit und getrennte synthetische Signal-Kontrollen,
   vorab feste Lern-/Schrittgrenzen, Gradienten und tatsächliche Updates prüfen.
3. **LEARN-1C:** nach Freigabe ein unveränderter EMA-Arm mit konsistenten
   Train-/Val-Lernkurven, Baselines und Best-Checkpoint-Auswertung.
4. **LEARN-1D:** unabhängiges Review und befundabhängige Entscheidung; erst
   danach Rückkehr zur korrigierten Serie 1, kein automatischer Feature-Sweep.

Fenster bleibt acht M15-Kerzen, Ziel zwei Kerzen voraus; EMA50 ist ein aktueller
normalisierter Skalar, keine Kurve. Keine neue Darstellung/Architektur/Lernrate
oder Verlängerung ohne eigenen Auftrag. Dokumentation ist keine Umsetzung oder
Run-Freigabe; konkrete vorgeschlagene APIs, Tests, Budgets und Stopps im Vertrag.

## Vorherige Priorität — 30. Dezember 2026: H operativ vorbereiten

**Vorrangiger nächster Schritt: H-M4** in
[PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md): H-MR ist implementiert
und gezielt unabhängig getestet (14 passed, Exit 0). Jetzt Run-Manifest und
Ziel-Preflight vorbereiten; nach separater Freigabe genau einen instrumentierten
Diagnoseversuch mit unveränderten Caps auswerten. CLI-Vorlage, Pflichtartefakte,
Anon/File-Auswertung und Entscheidungsgates sind dort festgelegt. Kein weiterer
vorsorglicher Umbau, keine automatische Cap-Erhöhung oder Run-Wiederholung.

**Erledigtes Vorgängerpaket: H-MR** in
[PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md): SIGKILL im H-Pflichtpfad
nicht durch Sampler-Lock/I/O blockieren; Pflichttelemetriefehler bis zur
Job-/Abnahmeebene fail-closed propagieren. Erst Supervisor-/Job-Regressionstests
und unabhängiges Review, dann separat freigegebenes H-M4. Bestehende Telemetrie
gezielt ergänzen, nicht neu bauen; alle H-Caps und Toleranz 0.0 unverändert.

**Historisch: H-M nach RSS-Abbruch.** Der echte Paired-Versuch überschritt den
4096-MiB-RSS-Cap; kein Epochen-Speedup oder vollständiger H-Nachweis liegt vor.
[H-M-Todos im Ausführungsvertrag](PERF1H_EXECUTION_PLAN.md) priorisieren
persistenten Phasenfortschritt, leichte Speichertelemetrie und Abbruchberichte,
die Teil-Evidenz erhalten. Danach Diagnose unter explizitem Budget und begründete
Entscheidung über Cap oder kleinen Retention-Fix. Kein blindes Erhöhen auf 6144
MiB und keine neue Optimierungsschleife. Dieser Auftrag ändert nur Dokumentation.

**Nach Kalibrierung aktualisiert:** H ist implementiert, aber der reale Versuch
war `calibrate-only` mit Exit 4; beide Epochen sind noch nicht gestartet.
[H0 im Ausführungsvertrag](PERF1H_EXECUTION_PLAN.md) präzisiert den nächsten
minimalen Fix: modusspezifische echte GPU-Spannen/Geräte belegen, beide Modi mit
positiven/negativen Tests absichern, Kalibrierungsbelege vor Budgetgate und
Epochen validieren. Kein Zähler-Hochsetzen und kein Umgehen des Nachweisgates.
Nach Review und ausdrücklicher Run-Freigabe kann direkt der Paired-Lauf samt
Kalibrierung folgen; H-Caps und exakte Parität bleiben unverändert. Die bisherige
228/28-s-Projektion umfasst zusätzliche Auswertungen und ist kein Epochen-Speedup.

G-S ist einschließlich echter Mehrschritt-/Validierungsprobe und Warm-Adapter-
Check erfolgreich abgeschlossen. Neuer Qwen-Einstieg nach Andreas' Auftrag
`1587852519919329315`: [PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md),
verlinkt aus [SERIE1_PERFORMANCE_PLAN.md](SERIE1_PERFORMANCE_PLAN.md).

Der H-Vertrag fixiert echten Legacy-/Array-Trainingsrunner, Kalibrierung,
identische Initialzustände, Warm-Referenz, Phasengrenzen, geplante CLI, Tests und
Abschlussgate. Der bisherige `serie1_whole_epoch_ab.py`-Projektionshelfer allein
erfüllt H nicht. Vorgeschlagenes separat zu genehmigendes Gesamtbudget: 1800 s,
4096 MiB RSS, 4096 MiB eigener GPU-Speicher, 256 MiB Output. Die kurze warme
Kalibrierung entscheidet innerhalb dieses Caps, ob beide Epochen samt Reserve
passen; kein stilles Mehrbudget. H bleibt bis zur konkreten Ausführungsfreigabe
gesperrt. Kein weiterer G-Neubau oder spekulativer Optimierungsschritt.

## Vorherige Priorität — 30. Dezember 2026: G-S abschließen, H warm vergleichen

G-R hat die Konvertierungsursache behoben; reale Stage-1-Parität ist exakt, echte
GPU-Belege sind vorhanden. Der Job blieb wegen des Voll-Epochen-Projektionsgates
`failed`/Exit 3; mehrere Updates und kurze Validierung fehlen weiterhin.
„G im Kern validiert“ ist eine Teilabnahme, kein vollständig bestandener G-Lauf.

Andreas beauftragt den Nachtrag (Discord `1587766329694494914`):
[SERIE1_PERFORMANCE_PLAN.md — aktueller Einstieg PERF-1G-S](SERIE1_PERFORMANCE_PLAN.md).

1. **G-S1:** Restarbeit der begrenzten G-Probe statt einer hypothetischen vollen
   Epoche gegen das verbleibende Probelimit prüfen. Setup und Reserve zählen;
   harte Wall-/Speicher-/Output-Caps sowie Paritäts-/Trust-Gates bleiben erhalten.
2. **G-S2:** nach Tests/Review und Messfreigabe die kurze Mehrschritt-/Validierungs-
   probe tatsächlich abschließen und neuen Status/Exitcode ehrlich dokumentieren.
3. **G-S3:** H ausdrücklich als **Warm-Legacy gegen Warm-Array** mit derselben
   aktuellen Normalisierung definieren. Kein stilles Neurendern bei Cache-Misses.
   Die 39-Minuten-Projektion aus G mit `cache_dir=None` ist keine Warm-Referenz.
4. Erst mit vollständigem G-Nachweis, geprüftem Cache-Vertrag und eigenem Budget
   den bestehenden H-Epochenvergleich freigeben. Noch keine neuen Sweeps.

Der Detailplan definiert Tests, Schnittstellen und Stopppunkte. G-R nicht erneut
implementieren; keine Toleranzerhöhung oder spekulative Optimierung nötig.
Dieser Dokumentationsauftrag selbst startet weder Implementierung noch Runs.

## Vorherige Priorität — 29. Dezember 2026: G-R vor G-Wiederholung und H

E/F sind implementiert; die reale GPU-Probe G wurde mit Paritätsfehler an
Stage 1 gestoppt (Exit 3). Stage 2/H liefen nicht. Qwen-Auftrag zur Vorbereitung:
[SERIE1_PERFORMANCE_PLAN.md — aktueller Einstieg PERF-1G-R](SERIE1_PERFORMANCE_PLAN.md),
beauftragt zur Dokumentation durch Andreas (Discord `1587546064242606323`).

1. **G-R1:** bereits ausgeführte Teilmessungen und echte Gerätebelege vor
   Abbruch-Gates sichern. Fehlende GPU-Belege nach frühem Paritätsabbruch nicht
   ungeprüft als unabhängigen Hardware-/Sammlungsdefekt behandeln.
2. **G-R2:** rohe Inputs und CPU-/GPU-`/255` getrennt prüfen; Selbstvergleich
   je Backend mit identischen Zuständen vor Legacy↔Array durchführen.
3. **G-R3:** belegten Konvertierungsunterschied minimal beheben; exakte CPU-
   Input-Parität erhalten, verbleibende GPU-Toleranzen getrennt begründen und
   vorab reviewen. Kein pauschales `1e-5`, um das Gate grün zu machen.
4. **G-R4:** nach Tests/Review und Messfreigabe G begrenzt wiederholen.
   **H bleibt gesperrt**, bis ein sauberer G-Nachweis plus Budgetfreigabe vorliegt.

Vollständige Teilrecords auch bei Fehlern, Caps und unveränderte historische
Artefakte sind Pflicht. Die kleinen bisherigen Fehlerbeträge belegen noch nicht
„nur GPU-Rauschen“. Kein großer Lauf oder neue Optimierung aus diesem Plan.
Die folgenden E–H-Abschnitte sind vorherige Planung; aktueller Einstieg ist G-R.

## Vorheriger Folgeplan — 29. Dezember 2026: erst korrekte Messung, dann größer

PERF-1-Messwerkzeug/Array-Cache sind implementiert; die EMA-Normalisierung wurde
danach separat korrigiert. Aktueller Bericht: [PERF1_RESULTS.md](PERF1_RESULTS.md).
Der bisherige CPU-Input-Gewinn ist gemessen, der vollständige Trainingsgewinn
noch nicht. Die 2,16× sind eine Projektion, die GPU-Forward-Zeit ist noch nicht
als synchronisierte GPU-Messung abgenommen. Der Runner nutzt noch Legacy.

Andreas beauftragt den aktualisierten Qwen-Plan (Discord `1587422280391331872`):
[SERIE1_PERFORMANCE_PLAN.md — vorrangiger Nachtrag PERF-1E–H](SERIE1_PERFORMANCE_PLAN.md).

1. **PERF-1E:** GPU-Zeit-/Nachweis-/Exitcode-Messung reparieren; Normalisierungs-
   statistik, Quellprüfung und Cache-Setup separat begrenzt vermessen.
2. **PERF-1F:** aktuellen normalisierten Array-Pfad in denselben Trainer und
   seine Validierung/Auswertung integrieren; alte rohe EMA-Array-Caches technisch
   ablehnen. Keine zweite Trainingsimplementierung oder geänderte Lernparameter.
3. **PERF-1G:** nach unabhängigen Tests ein echter Trainingsbatch, dann höchstens
   vier feste Batches je Backend plus kurze Validierungsprobe; Caps und Parität
   prüfen und erst daraus das Budget für den größeren Messschritt ableiten.
4. **PERF-1H:** nach Budgetfreigabe ein tatsächlicher GPU-A/B-Vergleich:
   `candles+ema50`, Seed 0, Batch 32, **je Backend genau eine vollständige
   Train-/Validierungsepoche**. Keine weiteren Varianten/Epochen/Seeds.
5. Messbericht/Review, erst danach weitere Optimierungen oder Forschungsruns.

Beide Pfade verwenden dieselbe korrigierte train-only Normalisierung und
Initialisierung. Warm-Training, Cold-Setup und zusätzliche Abschlussauswertungen
getrennt berichten. Reale Epochen messen, nicht aus Input-Parität eine exakte
Laufzeit ableiten. Kein weiterer spekulativer GPU-Renderer/Worker-/Batch-Sweep.
Der Detailplan definiert Schnittstellen, Fehler-/Paritätstests, Caps und
Stopppunkte. Dieser Dokumentationsauftrag startet keinen Code und keinen Run.
Die älteren datierten Abschnitte bleiben historische Planung, nicht aktueller
Auftrag zur Wiederholung von PERF-1A–D.

## Historischer Zwischenschritt — 28. Dezember 2026: PERF-1

Serie 1 wurde inzwischen ausgeführt; Ergebnisse und Laufzeitbefunde stehen in
[SERIE1_RESULTS.md](SERIE1_RESULTS.md) und
[SERIE1_RENDERING_FEASIBILITY.md](SERIE1_RENDERING_FEASIBILITY.md). Die älteren
„noch nicht gestartet“-Aussagen unten sind historische Planungsstände.

Andreas hat nach dem Ergebnis-/Performance-Review einen konkret an Qwen4
übergebbaren Zwischenplan beauftragt (Discord `1587204804541808651`):
[PERF-1 — Datenpipeline messen und gezielt beschleunigen](SERIE1_PERFORMANCE_PLAN.md).

**Aktuelle Reihenfolge vor weiteren Forschungsserien:**

1. Abgeschlossene Serie 1 unverändert archivieren und Referenz/Stichprobe binden.
2. **PERF-1A/B:** begrenztes Messwerkzeug; Cold-Aufbereitung, Warm-Ladepfad,
   Batchbildung/Transfers und Compute-only getrennt messen. Kein großer Fit.
3. **PERF-1C:** nur den belegten Hauptengpass optimieren; bevorzugter Kandidat
   ist kompakter Array-/Memmap-Cache mit batchweisen Transfers, kein pauschales
   Voll-RAM-Laden und kein vorweggenommener GPU-Renderer.
4. **PERF-1D:** unabhängige Input-/Batch-/Prognose-/Metrik-Parität, Bestandstests
   und begrenzter A/B-Benchmark; neue Zeit-/Speicherbudgets ableiten.
5. Normalisierungs-/Trainingsrezept und vollständige künftige Run-Nachweise als
   **separates semantisches Paket** klären; anschließend kleiner freigegebener
   Kontrolllauf, erst danach weitere Ablationen/Sweeps.

Der verlinkte Plan legt Code-Einstiegspunkte, geplante Schnittstellen/Dateien,
Testfälle, Ressourcen-Caps, Abbruch, Teilpakete und Abnahmekriterien fest.
Qwen4 implementiert abgegrenzt; Parent-Agent prüft unabhängig. Messung kommt vor
Optimierungsfestlegung. Weitere Epochen oder bessere GPU-Auslastung allein sind
kein Erfolgskriterium. Kein neues Training, Cache-Großbau, Dienstbetrieb,
Commit/Push oder Deployment aus diesem Dokumentationsauftrag ableiten.

## Vorrangige Präzisierung — 27. Dezember 2026

Andreas hat die vorgeschlagenen Verbesserungen zur Dokumentation bestätigt
(Discord `1586713563547041934`). Maßgeblicher Planungsrahmen:
[Phase-1-Forschungsvertrag](CNN_RESEARCH_PHASE1_CONTRACT.md).

- Technische Funktionsfähigkeit, statistische Verbesserung und wirtschaftliche
  Robustheit sind getrennte Erfolgsstufen; kein Renditeversprechen.
- Vor Runs: Forschungsfrage, Daten-/Zeitvertrag, Auswahlkennzahl, Referenzen,
  Vergleichskohorte, Budgets und Abbruchkriterien festhalten.
- **2025 wurde in AP8C bereits ausgewertet.** Es ist kein unberührter
  Final-Holdout mehr; neue Nutzung ist hier nicht freigegeben. Eine zukünftige
  unabhängige Schlussprüfung bleibt separat zu vereinbaren.
- Erste Untersuchung: bei festem N/Horizon **Kerzen / +EMA / +Volumen /
  +EMA+Volumen** vergleichen; erst anschließend N und weitere Faktoren sweepen.
- Preview, numerischen Modelleingang, Input-Signatur und zulässige
  Vergleichsgruppe unterscheiden; v1-Artefakte unverändert erhalten.
- Numerische Referenz, Stabilitätsprüfungen, spätere Nicht-Handeln-Studie,
  GPU-Koordination mit Ollama und erkenntnisorientierter Digest ergänzen den Plan.

Die ältere Entscheidung für einen unmittelbaren N-Sweep wird dadurch präzisiert.
Der nächste Schritt ist die Vervollständigung des Phase-1-Vertrags, nicht der
Start von Implementierung oder Training. Historische Abnahmen: [AP9_STATUS.md](AP9_STATUS.md).

## Ziel

Reproduzierbar prüfen, ob Modelle gegenüber einfachen Referenzen zusätzliche
Vorhersagegüte liefern und ob daraus unter realistischen Kosten ein robuster
Handelsansatz entstehen kann. Dazu einen geschlossenen Forschungskreislauf
für CNN-Varianten auf Kerzenbildern und numerischen Zusatzinformationen aufbauen:
parametrisierte Bild-Generierung → definierte Sweep-Serien → nächtliche,
budgetbegrenzte Batches auf diesem Server → lesbarer Morgendigest (Discord)
→ menschliche Freigabe für die nächste Nacht. Langfristig Migration auf
Andreas' PC/GPU; das Backtest-/Vergleichsfundament bleibt in market-trader.

## Entscheidungen (Andreas, 26.12.2026)

- **Entwicklung/Start:** auf diesem Server (PC); später auf Andreas' PC.
- **Nacht-Budget:** „so viele wie reinpassen" — wird gemessen, nicht geraten
  (Phase 0).
- **Digest-Ziel:** Discord (Start); später optional report-Seite.
- **Repo-Frage:** offen. Empfehlung siehe „Repo-Grenze" unten.
- **Erster Arbeitsschritt (26.12.):** **Phase 1 zuerst** (Bild-Pipeline
  parametrisieren); **CNN ist die erste Modell-Familie.** Design-Forks A/B/C
  **entschieden** (Skalierung; EMA sofort als Kanal; Volume als Kanal) —
  siehe „Erster Sweep (CNN) — Design-Entscheide". Implementierung noch nicht
  gestartet (wartet auf explizites Go). Die Präzisierung vom 27.12. oben hat Vorrang.

## Liste der Möglichkeiten (alle Varianten — festgehalten)

Andreas (26.12.): **alle Varianten sollen auf der Liste der Möglichkeiten sein.**
Vollständige Enumeration — nichts vorm Wegnehmen; die Auswahl fällt später
empirisch per Sweep, nicht durch Streichen.

**Modell-Familien:**
- CNN (Kerzen-Bild) — **erster Kandidat**
- RNN / LSTM / GRU (Kerzen-Sequenz mit Gedächtnis)
- Transformer (Attention über Kerzen-/Snapshot-Sequenz)
- Hybride (z. B. CNN-Bild-Encoder + sequenzieller Head; Bild + numerisch)
- Multi-Input: Multi-Scale-Bilder (z. B. 8/50/100 Kerzen), Bild + Tabelle/numerisch, zusätzliche Kanäle

**Input-Parameter (was das Modell sieht):**
- Fenstergröße N (Kerzenzahl): 8…100 (sweepen)
- EMA: keine / 1 / mehrere (z. B. 25, 50, 100), zunächst numerisch;
  Pixel-Overlays bleiben eine spätere eigenständige Variante.
- Volume pro Kerze: ja/nein, zunächst numerisch; Bedeutung und Fehlwerte prüfen.
- Normalisierung, Farbmapping, Bildgröße
- Horizon (Vorwärts-Rendite-Zeitfenster)

**Trainings-Parameter (wie das Modell lernt):**
- Loss: MSE / Huber / Klassifikation (up/down/flat) / custom (Richtungs-/Volatilitäts-Gewichtung)
- Learning-Rate, Batch-Size, Epochen, Patience
- Modell-Größe (Hidden-Units, Schichten), Ensemble
- Seed-Politik

**Vergleichbarkeit:** jede Kombination = eigene Input-Signatur. Eine separat
versionierte Vergleichsgruppe erlaubt definierte Input-Unterschiede bei gleicher
Kohorte, Zieldefinition, Splits, Kosten und Seed-/Budgetpolitik. 2025 bleibt
beobachtete historische Evidenz und wird hier nicht erneut ausgewertet.

## Phase 0 — Begrenzte Ressourcenmessung (nach Vertragsklärung)

- Zuerst synthetischer technischer Durchstich; ein echter Mess-Fit braucht ein
  separates Go. Dauer + CPU/RAM/VRAM, Laden, Inferenz und Artefaktgrößen auf der
  vereinbarten Zielplattform messen. Daraus Nacht-Budget, Zeitfenster und
  Resumier-Verhalten ableiten, keine unbeschränkte Messung oder Auto-Startfreigabe.
- Ergebnis notiert in diesem Dokument; erst danach Phasen-Größen festlegen.

## Phase 1 — Bild-Generierung parametrisieren

Die Bild-Generierung (Kerzenfenster) wird veränderlich:

1. **Anzahl Kerzen (Fenstergröße N):** statt fixer weniger Kerzen wählbar
   (z. B. 8…100). Erzeugungs-Pipeline muss N als Parameter führen.
2. **EMA:** zunächst numerische Zusatzinformationen je Kerze, mit expliziter
   Periode, Initialisierung und kausalem historischen Vorlauf; keine Overlay-Linien.
3. **Volume pro Kerze:** numerische Zusatzinformation nach Prüfung der
   Anbieter-Semantik; Fehlwerte, echte Nullen und Normalisierung spezifizieren.

Design-Grundsätze:

- **Auditbild und Modelleingang trennen:** Preview und tatsächlich konsumierter
  Tensor sind kausal verbunden, aber nicht automatisch identisch. Numerische
  Zusatzinformationen sind im ersten Versuch vorgesehen. Ausgerichtete
  Tensor-Kanäle versus separater numerischer Eingang sowie Shapes/Skalierung
  bleiben vor Implementierung ausdrücklich zu entscheiden.
- **Defaults = heutiges Verhalten,** damit bestehende Runs/Signaturen
  vergleichbar bleiben (kein stiller Break).
- **Zwei Identitäten:** Input-Signatur für exakte Darstellung/Features und
  Vergleichsgruppe für ausdrücklich erlaubte Unterschiede. Gemeinsame eligible
  Entscheidungszeitpunkte nach allen Vorlaufregeln verwenden. Bestehende
  Fail-Closed-Prüfungen nicht ohne neuen Vertrag lockern.

## Phase 2 — Sweep-Serien (Run-Reihen)

- **Fragen statt Brute-Force:** zuerst begrenzte EMA-/Volumen-Ablation bei
  festem Fenster und Ziel; danach N-Sweep und weitere begründete Faktoren.
  Spätere Random-/Latin-Hypercube-Suche bleibt möglich, grob vor fein.
  Suchraum und erlaubte Unterschiede als Daten deklarieren. Nicht gleichzeitig
  Input, Architektur und Loss breit optimieren; gesamte Suche protokollieren.
- **Vergleichbarkeit innerhalb eines Sweeps:** gleiche Datenfenster,
  gleicher Train/Validation-Split, gleiche Seed-Politik, gleiches Budget;
  nur die gesweepeten Parameter variieren. Gruppen pro Signaturfamilie.
- **2025 ist bereits beobachtet (AP8C), kein frischer Final-Test.** Keine neue
  Nutzung freigegeben; künftigen unabhängigen Prüfzeitraum separat vereinbaren.
  Rollierende Entwicklungsbewertung ersetzt keinen unberührten Schlusstest.
- **Nacht-Batch auf dem bestehenden Fundament:** Queue + begrenzter Worker +
  Budget-Caps + Idempotenz + keine Auto-Retries (alles bereits vorhanden und
  geprüft). Ein „Sweep" = Serie von Variante-Jobs mit Grid-Definition;
  Resumierbar über Nächte (Abort/Stop je Nacht, keine Doppel-Fits).

## Phase 3 — Morgendigest (Discord)

- Nach der Nacht ein **lesbarer Report** (Discord): Runs der Nacht,
  Parameter-Effekt-Tabellen pro Sweep-Achse, vergleichbare Gruppen,
  Auffälligkeiten, Ressourcen/Fehlläufe/Streuung und **Vorschläge für die nächste
  Nacht**: Was gelernt, was unklar, welche nächste Frage? Zahlen stammen aus
  verifizierten Artefakten, nicht aus einer frei erfundenen Zusammenfassung.
- Kein Auto-Weiterlaufen über Nacht ohne Sichtbarkeit: Andreas liest und
  gibt grünes Licht (mensch-im-Loop). Digest ist Recherche-Ausgabe;
  keine „Gewinner"-Automatik in Produktionsentscheidungen (Bestandsregel).

## Phase 4 — Scale / Migration

- Wenn GPU/Cloud oder Andreas' PC verfügbar: Worker-Migration (die
  Schnittstelle Queue/Job/Ergebnis bleibt identisch); verteilt über mehrere
  Abende oder kontinuierlich.
- Größere Grids erst, wenn Phase 0–3 auf dem Server stabil durchlaufen.

## Erster Sweep (CNN) — Voraussetzungen & Vorbereitung

Beurteilt aus dem Code — was vorbereitet sein muss, **bevor** tatsächlich
trainiert werden kann:

1. **Bild-Pipeline entsperren (größter Punkt = Phase 1):** Die CNN/Image-
   Pipeline ist aktuell auf **lookback=8, horizon=2 festgenagelt** und **lehnt
   andere Werte ab** (`image_training_data.py:122-123`), plus festes
   **256×192-Pixel-Grid** (`chart_images.py:17`). Um N (Kerzenzahl) zu sweepen:
   lookback_bars/horizon_bars im Bild-Pfad entsperren **und** das Rendering an
   variables N anpassen (skalieren / variables Grid). Numerische EMA-/Volumen-
   Inputs im versionierten v2-Pfad ergänzen, nicht die frozen v1-Policy entsiegeln.
   - Hinweis: Die *nicht-Bild*-Trainingspfade parametrisieren lookback/horizon
     bereits (`experiment_config.py`) — nur der Bild/CNN-Pfad ist verriegelt.
2. **Signatur je Input-Kombi:** `image_input_recipe`/`image_key` müssen
   N/EMA/Volume/Normalisierung abbilden → jede Kombination = versionierte
   Input-Signatur; zulässige Vergleiche zusätzlich über Vergleichsgruppen binden.
3. **Frisches CNN pro Variante:** Das AP7-CNN ist ein frozen Forschungs-Artefakt
   (auf 2021–2024 versiegelt). Für Sweeps wird pro Variante ein **frisches CNN**
   über `image_experiment_pipeline` (train + validate + backtest) trainiert —
   nicht das frozen Modell.
4. **Phase-0-Messung:** Dauer eines CNN-Runs auf der Ziel-Plattform messen →
   Nacht-Budget („so viele wie reinpassen"). Auf dem i5: kleiner
   Validierungs-Sweep; auf Andreas' PC: größer.
5. **Sweep-Orchestrierung:** Variant-Jobs in die bestehende Queue/Worker
   (Budget-Cap, resumierbar, keine Auto-Retries). Ggf. Sweep-Manager oder
   Andreas' Agent via Control-API.
6. **Digest-Generator:** Discord-Morgendigest (Parameter-Effekt-Tabellen,
   vergleichbare Gruppen, Vorschläge für die nächste Nacht).
7. **Baseline + Prüfdisziplin:** bisheriges Default als historische Referenz;
   einfache numerische Referenz mit denselben verfügbaren Informationen ergänzen.
   Gemeinsame Kohorte; 2025 beobachtet, künftigen Schlusstest separat festlegen.
8. **(Später) Modell-Familie-Erweiterung:** RNN/Transformer/Hybride/Multi-Input
   als zusätzliche Varianten, sobald der CNN-Loop bewiesen ist.

**Aktuelle Reihenfolge:** Phase-1-Vertrag + Abnahmetests → versionierter
Input-v2-/CNN-v2-Durchstich → genehmigte Ressourcenmessung → begrenzte
EMA-/Volumen-Ablation mit Referenzen → Stabilitätsprüfung → N-Sweep →
budgetierter Nacht-Loop mit Digest → später weitere Familien/Skalierung.

### Erster Sweep (CNN) — Design-Entscheide (Andreas, 26.12.) — UMSETZUNG NOCH NICHT GESTARTET

Befund aus dem Code: Die CNN-Architektur (`tiny_cnn_v1`) ist ein **frozen
Policy** (nicht tuning-fähig, „deliberately not a tuning API"). Zwischen PNG
und CNN liegt eine **fest auf 256×192 → 3×24×32 gebundene** `block_sums`-
Reduktion; beliebige Bildgrößen sind dort heute nicht unterstützt. Variabilität
braucht einen neuen v2-Pfad. `Candle` trägt bereits `volume: Decimal`
(der Renderer ignoriert sie bewusst).

**Entschieden (Andreas, 26.12.):**

- **Fork A (Layout) — SKALIERUNG:** Breite skaliert mit N (gedeckelt), Höhe
  fix. **Anforderung:** genug vertikaler Platz, damit Unterschiede auch bei
  **größeren Bewegungen sichtbar bleiben** — die Price-Scale/Auflösung darf
  kleine Differenzen nicht zerdrücken (bei der Umsetzung explizit prüfen/
  sicherstellen, z. B. adaptive Skalierung oder Mindest-Body-Höhe).
- **Fork B (EMA) — SOFORT, als eigener Kanal:** EMA ist **im ersten Sweep
  dabei**, **als numerischer Kanal für den Wert** (keine Overlay-Linien). Der
  Kanal muss entsprechend **bereitgestellt** werden (EMA-Werte je Kerze in
  Spec/Input-Pipeline; EMA-Periode(n) Teil der Bild-Spec).
- **Fork C (Volume) — eigener Kanal:** Volume als eigener (numerischer) Kanal.
- **Architektur — CNN_v2:** parametrisierte, **deterministische** Architektur
  **pro Bild-Spec** (input_shape/channels/flatten_size aus der Spec abgeleitet);
  jede Spec → frozen Architektur (Reproduzierbarkeit) + sweep-fähig.

**Präzisierung am 27.12. für Serie 1:** zunächst festes N/Horizon; Kerzen allein,
+EMA, +Volumen und +EMA+Volumen als begrenzte Ablationsbedingungen.
EMA bleibt **nicht** deferred. Bild-/Input-Spec = `{N, ema:[perioden], volume,
normalization}` plus kausale Vorlauf-/Transformations-/Shape-Regeln.
Jede Kombi besitzt eine Input-Signatur; der N-Sweep folgt später.

**Status:** Entscheide dokumentiert; **Implementierung noch nicht gestartet**
(Andreas: „noch nicht loslegen aber dokumentieren"). Start erst nach explizitem
Go. Dann: RED-Tests → designfest → delegierte Implementierung (Qwen) →
unabhängiges Review → Suiten-Gates.

## Compute & Modell-Familie (Entscheid 26.12.)

- **Aktuell:** kleiner i5 (Laptop) — zu schwach für ernsthaftes Training;
  bleibt für Entwicklung/Control/Vergleich (das bestehende Fundament).
- **Ziel-Plattform (langfristig):** Andreas' PC — Ryzen 9 7950X3D (16 Kerne),
  64 GB RAM, AMD RX 7900 XTX (24 GB VRAM). **Training wandert dorthin;** auf
  dem i5 läuft kein ernsthaftes Training („würde kein Sinn machen").
- **AMD-GPU-Plan:** ROCm-/PyTorch-Stack auf der tatsächlichen Nobara-/GPU-
  Kombination vorab isoliert prüfen. Hardwareangaben, RAM und freie Ressourcen
  vor Ausführung verifizieren; Planungsdaten sind keine Hardwareabnahme.
  Modellparameterzahl allein belegt weder VRAM-Bedarf noch Durchsatz.
- **Modell-Familie bleibt empirisch offen:** CNN/RNN/Transformer/Hybride/
  Multi-Input unter vereinbarten Daten-, Zeit- und Vergleichsbedingungen
  untersuchen. Forschungsdesign und Hardware können beide begrenzen;
  Engpässe messen, nicht ausschließen. Kein neuer 2025-Finaltest abgeleitet.
- **Ollama-Koordination:** lokale Qwen-Nutzung und Training teilen RAM/VRAM.
  Belegungs-/Freigaberegel und Caps vor Nachtläufen klären; laufende Qwen-
  Sitzungen nicht automatisch beenden, Parallelbetrieb nicht voraussetzen.
- **Konsequenz:** Das Sweep-/Vergleichs-Fundament (market-trader) bleibt
  plattform-unabhängig; nur der Worker/Trainings-Ort wandert auf Andreas' PC.

## Anwendung/Inferenz-Loop (Deployment — Brainstorming)

- Ziel-Form: **neue Candle fertig → Fenster (Historie) bauen → Bild rendern →
  Model anwenden → Vorhersage → Entscheidung.** Diese Candle-für-Candle-
  Inferenz ist die Anwendungs-Form; Training ist das Gegenteil (Batch mit
  Labels).
- **Schon vorhanden:** `image_neural.predict_window(candles, decision_at)`
  rendert + prognostiziert pro Fenster.
- **Aktuelle Limitierung:** Das AP7-CNN ist frozen und auf **2021–2024 UTC**
  versiegelt (`predict_window` lehnt decision_at außerhalb ab) — ein
  Forschungs-Artefakt, kein Live-Modell.
- **Für Live-Betrieb fehlt:** (1) entsiegeltes/rollierendes Modell (neu
  trainiert/gefroren), (2) Live-Candle-Datenfeed, (3) Verdrahtung von
  `predict_window` in einen Live-Loop, (4) eigenständig vereinbarte unabhängige
  Prüfung; 2025 wird dadurch nicht wieder zum unberührten Holdout.
- Training vs. Inferenz: Training = Batch, vorgegerendert/gecacht, **mit
  Labels** (Vorwärts-Rendite über den Horizon bekannt); Inferenz = pro
  fertiger Candle, frisches Fenster → frisches Bild → Predict, **kein Label**
  (Zukunft unbekannt). Gleiche Fenster-Konstruktion.

## Modell-Optionen & Trainings-Parameter (Brainstorming, ohne Verpflichtung)

- **Sequenz-Modelle (RNN/LSTM/GRU, Transformer):** verarbeiten eine *Sequenz*
  (Kerzen-Sequenz oder Sequenz von Chart-Snapshots) mit Gedächtnis/Attention
  über die Schritte — Kontext über die Zeit (Trend/Pfad), anders als das
  aktuelle Ein-Snapshot-CNN. Kosten: mehr Parameter/Rechenlast, Overfitting-
  Risiko bei wenig Daten, Begrenzung auf schwachem PC. Würde von derselben
  Sweep-/Signatur-Infrastruktur umfasst („Bild" → „Bild-Folge").
- **Multi-Input:** (a) mehr Kanäle im Modelleingang (aktuell RGB, also 3;
  Volume/EMA =
  Phase 1); (b) mehrere Bilder (Multi-Scale: letzte 8 + letzte 50 + Volume;
  Early-/Late-Fusion); (c) Bild + Tabelle/numerisch (CNN-Chart-Encoder +
  dichter numerischer Head, Embedding-Fusion). Jede Input-Kombination =
  eigene Signatur/Version für Vergleichbarkeit.
- **Belohnung/Bestrafung (Loss):** aktuell **MSE** zwischen vorhergesagter
  und tatsächlicher Vorwärts-Rendite (`image_neural.py` mse_loss; Early
  Stopping über `validation_mse`). Sweepbare Trainings-Dimensionen: Loss-Wahl
  (MSE/Huber/Klassifikation/custom mit Richtungs-/Volatilitäts-Gewichtung),
  Learning-Rate, Batch-Size, Epochen, Patience, Gewichte, Horizon/Lookback.
- **Vergleichbarkeit:** Runs einer Gruppe teilen dieselbe Trainings-
  Konfiguration, ODER die Trainings-Konfiguration wird Teil der Signatur/
  Experiment-Familie. Input-seitige Parameter (N, EMA, Volume) ändern, was
  das Modell *sieht*; Trainings-seitige (Loss, LR) ändern, *wie* es lernt —
  beide sweepbar, beide müssen versioniert sein.

## Repo-Grenze (empfehlung zur „eigenen Repo"-Idee)

Andreas' Instinkt („eigenes Repo, damit der Backtester separat bleibt") ist
richtig — aber **nicht jetzt**:

- Der Sweep-Layer braucht Vergleich-/Signatur-/Queue-Infrastruktur aus
  market-trader. Ein früher Split erzeugt Interface-Churn.
- **Jetzt:** saubere Modulgrenze einhalten — Bild-Generierung mit Parametern
  und Sweep-Definitionen als selbständige Schicht (Daten/Schema), Backtest/
  Vergleich/Queue in market-trader.
- **Später:** wenn die CNN-Forschung wächst, die Sweep-/Orchestrierungs-
  Schicht in ein eigenes Repo ziehen (market-trader bleibt das
  vergleichbare, approbierte Fundament + Backtester). Die Control-API
  (Entwurf/Job/Ergebnis) ist der Übergabepunkt an Andreas' Agenten.

## Guardrails (bleiben)

- Budget-Caps + Approvals menschlich; keine Auto-Retries; Fail-Closed.
- Private Nachweise/Modelle/Rohdaten außerhalb Git/öffentlicher Verzeichnisse.
- 2025 ist bereits ausgewertet; keine neue Nutzung in diesem Umfang und keine
  Umdeklaration zum unberührten Final-Holdout. Neue Schlussprüfung separat.
- Kein öffentliches Internet/andere Netze; bestehende LAN+VPN-Grenze.

## Offene Punkte

- Festes N/Horizon, EMA-Set, Volumenbefund und Run-/Seedbudget der ersten Ablation.
- Entwicklungs-/Auswahlfenster, künftiger unabhängiger Prüfzeitraum,
  Auswahlkennzahl und Abbruch-/Weiterverfolgungskriterien.
- Digest-Format (Tabellen vs. Freitext) — mit Andreas abstimmen.
- Numerische Zusätze sind in Serie 1 vorgesehen; genaue Form (Tensor-Kanäle
  oder separater Eingang), Shapes, Skalen und Kapazitätskontrolle bleiben offen.
- Zeitplan der Phasen (nach Phase 0 realistisch beziffern).
