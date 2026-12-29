# PERF-1 — Datenpipeline messen und gezielt beschleunigen

Stand: 28. Dezember 2026. **Umsetzungsplan für Qwen4, noch keine Ausführung.**
Dokumentationsauftrag: Andreas, Discord `1587204804541808651`.

Einordnung: [CNN-Roadmap](CNN_RESEARCH_SWEEP_ROADMAP.md),
[Serie-1-Ergebnisse](SERIE1_RESULTS.md),
[Laufzeitbefunde](SERIE1_RENDERING_FEASIBILITY.md).
Die eingefrorenen Forschungsentscheidungen in
[CNN_RESEARCH_PHASE1_CONTRACT.md](CNN_RESEARCH_PHASE1_CONTRACT.md) bleiben erhalten.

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
