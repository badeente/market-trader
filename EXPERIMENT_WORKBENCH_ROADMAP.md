# Roadmap-Entwurf: ML-Experimentierumgebung für market-trader

## Aktueller Nachtrag — 1. Januar 2027: A-DEVICE für Qwen

**Einstieg: [LEARN1_REPAIR_PLAN.md — A-DEVICE-1–3](LEARN1_REPAIR_PLAN.md).**
Andreas `1588613920589877319`: Dokumentation eines kleinen Index-/Statusfixes
nach dem echten A-Abbruch (Exit 2 vor Input-Messungen). Keine falsche NVIDIA-
Umstellung: AMD/ROCm und `torch.cuda` bleiben. Nach eigener Umsetzungsfreigabe
strenge Index-/Nichtnull-Index-/Fehlerstatus-Tests und unabhängige Abnahme,
dann STOPP; nur neues A-Manifest vorschlagen. [Befund](LEARN1_RESULTS.md).
Kein Retry, größerer Cap, Training/B/C, Deployment oder Commit/Push aus diesem Auftrag.

## Vorheriger Nachtrag — 1. Januar 2027: A-CORRECTED für Qwen

**Aktueller Einstieg: [CNN_LEARNING_READINESS_PLAN.md — A-CORRECTED-1–4](CNN_LEARNING_READINESS_PLAN.md).**
Andreas `1588577328206839950`: R-S1/R-S2 synthetisch erledigt; keinen Neubau
beginnen. Konkretes Manifest mit echten Pfaden/Codeidentitäten und zu bestätigenden
Caps vorlegen. Erst nach eigenem Run-Go genau ein GPU-Input-Lauf, dessen echte
Coverage-/Ressourcen-/Parent-Evidenz unabhängig prüfen und STOPP. B danach nur
separat freigeben. [Aktueller Stand](LEARN1_RESULTS.md). Jetzt nur Dokumentation,
keine Ausführung, kein Training/Sweep/Deployment/Push aus diesem Auftrag.

## Vorheriger Nachtrag — 1. Januar 2027: LEARN-1R-S für Qwen

**Neuer Einstieg: [LEARN1_REPAIR_PLAN.md](LEARN1_REPAIR_PLAN.md), R-S1–R-S3.**
Andreas `1588554708812046458`: GPU-Parent-Schema mit dem Gate abstimmen,
vollständigen finalen Readback prüfen, Übergaben/Einzelmutationen testen und
unabhängig abnehmen lassen. Vorige pauschale Repair-Abnahme ist durch den
[aktuellen Befund](LEARN1_RESULTS.md) eingeschränkt. Kein R1–R5-Neubau.
Jetzt nur Dokumentation; Umsetzung und jeder reale A-/B-/C-Job separat
freigeben. Nach Umsetzung STOPP, kein automatisches Training/Deployment/Push.

## Vorheriger Nachtrag — 1. Januar 2027: LEARN-1R für Qwen

**Aktueller Einstieg: [LEARN1_REPAIR_PLAN.md](LEARN1_REPAIR_PLAN.md).**
Dokumentationsauftrag Andreas `1588533465958326396`; A ist nach Review nur
teilweise abgenommen, kein Nachweis trainierten Lernens. Vor weiteren Fits
R1–R5: Bildperturbationen tensorwirksam machen, eigenes GPU-Limit durchsetzen,
finale Supervisor-Evidenz speichern, C strikt an A UND akzeptables B binden,
unabhängige Regressionstests/Stopppunkt. [Befunde](LEARN1_RESULTS.md).

Umsetzung und reale Diagnosejobs getrennt freigeben. Nach Umsetzung zuerst
Review/STOPP und Entscheidung zum A-Nachweis, dann gegebenenfalls B separat.
Kein direkter C-/EMA-Start, keine H-Wiederholung, kein Deployment oder Git-Push.

## Vorheriger Nachtrag — 31. Dezember 2026: LEARN-1

**H abgeschlossen; aktueller Qwen-Einstieg ist**
[CNN_LEARNING_READINESS_PLAN.md](CNN_LEARNING_READINESS_PLAN.md).
Andreas, Discord `1588154025273204861`: vor dem nächsten EMA-Vergleich
Eingabe-/Branch-Reaktion, Tiny-Set-Lernfähigkeit und Train-/Val-Lernkurven
prüfen. Keine voreilige Underfitting-/EMA-Wertung; H belegt Äquivalenz und
Performance, nicht das Lernen eines nutzbaren Marktsignals. Vertrag enthält
begrenzte Dateiscope/APIs, Tests, vorgeschlagene Ressourcenlimits, unabhängige
Abnahme und separate Run-Freigaben. Kein automatischer Sweep/Deployment.

## Vorheriger Nachtrag — 30. Dezember 2026: konkreter H-Vertrag

**Damals war der Qwen-Einstieg H-M4** in
[PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md): H-MR ist erledigt und
fokussiert unabhängig getestet. Nächste Arbeit ist Manifest/Preflight und nach
separater Freigabe genau ein instrumentierter Diagnoseversuch, keine weitere
Implementierungsrunde. Bestehende Caps bleiben; Pflichtartefakte, Auswertung und
Stopppunkte sind definiert. Cap-/Speicherfix-Entscheidung erst nach echten Daten.

**Erledigtes Vorgängerpaket H-MR** in
[PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md): Diagnose vom Kill-Pfad
entkoppeln und Pflichttelemetriefehler als Job-/Abnahmefehler durchsetzen, mit
Supervisor-/Jobtests. Erst danach H-M4 separat beauftragen. Kein neuer echter
Speicherbefund aus den bisherigen synthetischen Instrumentierungstests ableiten.

Nach dem Paired-RSS-Abbruch war **H-M** in
[PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md) der damalige Qwen-Einstieg:
Phasen-/Speichertelemetrie dauerhaft sichern, Teilabbruchberichte erhalten und
testen; anschließend explizit beauftragte Diagnose, dann begründeter RSS-Cap
oder kleiner Speicherfix. Keine automatische Cap-Erhöhung, kein neuer Run aus
dem Dokumentationsauftrag. H0 nicht erneut bauen; H-Abnahme steht weiter aus.

Vorheriger Fokus nach dem fehlgeschlagenen Kalibrier-only-Abschluss war **H0** in
[PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md), keine erneute H1–H4-
Implementierung. Modusspezifische GPU-Belege reparieren/testen, vor echten Epochen
Kalibrierung und Budget prüfen; Paired-Lauf mit bestehender Kalibrierung nur nach
eigener Freigabe. Reale Epochen und gemessener Speedup stehen weiterhin aus.

G-S2/G-S3 sind erfolgreich ausgeführt. Als nächster Qwen-Auftrag ist
[PERF1H_EXECUTION_PLAN.md](PERF1H_EXECUTION_PLAN.md) maßgeblich: echter
Warm-Legacy-/Warm-Array-Epochenrunner, feste Kalibrierung, numerischer
Budgetvorschlag mit Reserve, identische Mess-Initialzustände, vollständige
Paritäts-/Reload-/GPU-Abnahme und unabhängige Tests. Der alte Projektionshelfer
ist kein Ersatz für beide tatsächlich trainierten Backends. Reale Ausführung
und H-Caps gesondert bestätigen; dieser Auftrag ändert nur Dokumentation.

## Aktueller Nachtrag — 30. Dezember 2026: G vervollständigen, H warm gegen warm

Die GPU-Konvertierung ist repariert, Stage-1-Parität exakt und echte GPU-Belege
sind vorhanden. Der verbleibende Projektionsabbruch ist keine vollständige
G-Abnahme: Mehrschritt-/Validierungsprobe fehlen. Qwen-Einstieg:
[PERF-1G-S in SERIE1_PERFORMANCE_PLAN.md](SERIE1_PERFORMANCE_PLAN.md).

Probe-Gate am tatsächlich begrenzten Restumfang ausrichten, harte Caps behalten,
kurze G-Probe abschließen; anschließend H-Referenz als Warm-Legacy gegen
Warm-Array verbindlich prüfen. Die 39-Minuten-Projektion des neu rendernden
Legacy-Pfads ist kein Warm-Benchmark. H erst nach positivem G-Nachweis und
eigener Budgetfreigabe. Nur Dokumentation in diesem Auftrag; keine neuen Runs.

## Aktueller Nachtrag — 29. Dezember 2026: GPU-Paritätsdiagnose G-R

Nach dem Stage-1-Abbruch der realen G-Probe: **Teilberichte/GPU-Belege vor Gates
sichern → CPU-/GPU-Skalierung und Selbstvergleich je Backend isolieren →
minimaler belegter Fix → begrenzte G-Wiederholung**. Qwen-Einstieg mit Tests und
Stopppunkten: [PERF-1G-R in SERIE1_PERFORMANCE_PLAN.md](SERIE1_PERFORMANCE_PLAN.md).
E/F nicht erneut implementieren, Toleranz nicht pauschal lockern und kleine
Abweichungen nicht schon als harmloses GPU-Rauschen abnehmen. H bleibt bis zu
positiver G-Abnahme und eigener Budgetfreigabe gesperrt. Nur Dokumentation in
diesem Auftrag; bestehende Implementierungsarbeit und Messartefakte erhalten.

## Vorrangiger Planungsnachtrag — 29. Dezember 2026: PERF-1E–H

Nach dem CPU-Input-Benchmark und der separaten EMA-Normalisierungskorrektur:
**Messung reparieren → normalisierten Array-Pfad im vorhandenen Trainer anbinden
→ kleine echte Trainings-/Validierungsproben → erst dann ein vollständiges
GPU-Epochen-A/B.** Qwen-Einstieg mit Tests, Schnittstellen und Stopppunkten:
[SERIE1_PERFORMANCE_PLAN.md](SERIE1_PERFORMANCE_PLAN.md), aktuelle Einordnung:
[CNN_RESEARCH_SWEEP_ROADMAP.md](CNN_RESEARCH_SWEEP_ROADMAP.md).

Ein Arm (`candles+ema50`), Seed 0, Batch 32, je Backend eine Epoche; kein großer
Sweep. Vollständige aktuelle TRAIN-Stats und explizite Ablehnung alter raw-EMA-
Array-Caches sind Voraussetzung. Kalibrierung/Setup und zusätzliche Auswertungen
getrennt messen. Bisherige Input-Beschleunigung nicht als bereits gemessene
Trainingsbeschleunigung ausgeben. Umfang und Caps echter Messläufe gesondert
festhalten; der Roadmap-Auftrag selbst startet keine Implementierung oder Runs.
Die folgenden älteren Reihenfolgen sind historischer Stand.

## Planungsnachtrag — 28. Dezember 2026: Performance vor weiterer CNN-Forschung

Nach den abgeschlossenen Serie-1-Runs wird **PERF-1** als Zwischenpaket
priorisiert: [Qwen4-Umsetzungsplan](SERIE1_PERFORMANCE_PLAN.md), eingeordnet in
der [CNN-Roadmap](CNN_RESEARCH_SWEEP_ROADMAP.md).

Reihenfolge: begrenzt profilieren → größten belegten Engpass gezielt ändern →
unabhängige Paritäts-/Fehler-/Bestandsprüfung und A/B-Messung → getrennte
Korrektur des Trainingsrezepts/der Normalisierung → kleiner genehmigter
Kontrolllauf → weitere Forschungsserien. Keine neue Modell-/Zielsemantik im
Performance-Paket und keine automatische Freigabe für Implementierung, reale
Messungen, Fits, große Cache-Builds, Git-Abschluss oder Deployment.

Teilpakete, geplante APIs/Dateien, Tests, private Artefakte, Ressourcen-Caps und
Abnahmekriterien sind für begrenzte Qwen4-Implementierung festgelegt; Parent-
Agent übernimmt unabhängige Prüfung. Die datierten älteren Forschungspläne
unten beschreiben den damaligen Stand, nicht den inzwischen erfolgten Serie-1-Lauf.

## Planungsnachtrag — 27. Dezember 2026: CNN-Forschung

Andreas hat die Ergänzungen zur nächsten Forschungsphase zur Dokumentation
bestätigt. Richtung und Reihenfolge stehen in
[CNN_RESEARCH_SWEEP_ROADMAP.md](CNN_RESEARCH_SWEEP_ROADMAP.md), der noch zu
vervollständigende Planungsrahmen in
[CNN_RESEARCH_PHASE1_CONTRACT.md](CNN_RESEARCH_PHASE1_CONTRACT.md).
Kernpunkte: getrennte technische/statistische/wirtschaftliche Erfolgsstufen,
Forschungsvertrag vor Fits, EMA-/Volumen-Ablation vor N-Sweep, Input-v2 plus
explizite Vergleichsgruppen, zusätzliche Referenzen/Stabilitätsprüfung und
budgetierter Betrieb. 2025 ist seit AP8C beobachtet, kein neuer unberührter
Finaltest. Keine Implementierung, neuen Fits oder Deployments freigegeben.

Für den tatsächlichen AP9-Lieferstand hat [AP9_STATUS.md](AP9_STATUS.md) Vorrang;
die folgenden datierten Abschnitte bleiben historische Nachweise.

## Vorrangiger Liefernachtrag — 22. Dezember 2026

Die ausdrücklich beauftragten lokalen AP9.4-Gesamtgates sind frisch ausgeführt:
Core2679 bestanden/61 Skips, Control3205 bestanden/26 Skips, je148 bestandene
Subtests, Exit0 und alle Pflichtmodule ungeskippt.299 vollständige Quell-/Testeingaben
und14 private/externe Prüfhelfer während der seriellen Gates unverändert;
unabhängiges Quell-/Gatereview ohne offene Befunde. Frisches privates Offline-Wheel
mit77 bytegleichen Appdateien und tatsächlicher installierter Browser1440/390/320,
jetzt exakt an ausgeführte Paket-/Installations-/Quellbytes gebunden.
Optionale Web-/Trainings-/NumPy-Skips sind ausdrücklich keine Trainingsabnahme.

Wirksame lokale Abschlussbilanz nur zusammen mit positivem `closure-review.json`
und finalem `closure.json` unter `acceptance/ap94-final-20261222T112727Z/`;
fünf reine Dokumentationsänderungen und Liveintegrität werden separat geprüft.
Aktuelle Details: `AP9_STATUS.md`, `AP9_RESULT_COMPARISON.md`, `AP94_DEFECT_FIX.md`.
Keine persönliche Geräte-/VPN-Abnahme, kein Forschungsfit, Deploy, Commit/Push
oder neuer Dauerbetrieb. Viewer und17 Berichte bleiben unverändert, Port8087 zu.

Genehmigte tatsächliche Socketnetze bleiben Heimnetz10.10.1.0/24 plus VPN10.6.0.0/24.
Die älteren VPN-only- und AP9.4-Sperr-/Grünstände unten sind historischer Verlauf.
AP9.5/AP9.6 und neue Forschungsumfänge sind dadurch nicht freigegeben.

---

## Zweck und Status

Andreas' Ziel ist eine reproduzierbare Umgebung zum Trainieren, Variieren und Vergleichen neuronaler Modelle auf tabellarischen Marktdaten und/oder Chartbildern. Der vorhandene Backtest ist der gemeinsame Prüfstand, die Webseite die Vergleichsoberfläche und später gegebenenfalls die Bedienoberfläche für Trainingsaufträge. Regelstrategien bleiben Referenzen, nicht der primäre Entwicklungsschwerpunkt.

Dieser Entwurf priorisiert die vorhandenen ROADMAP.md und MODEL_DEVELOPMENT_ROADMAP.md nach der aktuellen Zielklärung. Er ersetzt deren fachliche Verträge nicht und ist noch kein Auftrag, alle Pakete umzusetzen. FastAI ist im bisherigen Modellplan vorgeschlagen; ein konkreter Trainingsstack wird erst nach einem isolierten Kompatibilitäts-/Smoke-Test verbindlich gewählt. Kein Plattform-Neubau und kein Live-Trading in diesem Umfang.

## Current delivery status — 11. Dezember 2026

- AP1–AP7 sind technisch umgesetzt; AP8A/AP8B und die eingefrorene AP8C-Abschlussstudie sind ausgeführt, geprüft und intern als eigenständige Berichte veröffentlicht. AP8C-Code ist mit `5bf1621` auf `origin/main`; Freigaben/Nachweise stehen in [AP8C_STATUS.md](AP8C_STATUS.md).
- AP8C-Live-Einstieg: `http://10.10.1.136:8086/reports/ap8c-abschluss-20261208.html`. 150 Live-Berichtschecks plus 11 Galerie-/Navigationschecks bei Desktop/390px/320px, vollständiger Daten-/Diagrammabgleich und Abruf vom zweiten LAN-Rechner bestanden. Keine neue Modellrechnung oder Viewer-Neustart für dieses Deployment.
- Forschungsfazit: In der finalen 2025-Prüfung sind CNN, MLP und SMA bei Basiskosten negativ; kein profitabler Modellvorteil nachgewiesen. Technisch funktionierende Forschung ist kein belegtes Handelssystem. 2025 ist beobachtet, nicht erneut unberührter Finaltest.
- **Noch offen / bewusst zurückgestellt:** praktische Abnahme des gesamten Ablaufs „Run wählen → Parameter ändern → begrenzt neu trainieren → vergleichen“; Browser-Start/-Abbruch und Jobsteuerung aus AP5 sind ausdrücklich zurückgestellt, nicht bereits geliefert. AP8 als Gesamtforschungsabschnitt braucht noch eine explizite Schlussentscheidung; die Verständlichkeit des AP8C-Berichts ist bestätigt, nicht automatisch jede frühere Studie oder der Gesamtworkflow.
- **Aktuelle Zugangsentscheidung – 9. Dezember 2026:** gesamte Website nur über VPN (`10.6.0.0/24`); LAN-HTTP-Zugriffe abgewiesen, tatsächlicher VPN-Zugriff nach Umstellung bestätigt. AP9 wird ohne zusätzliches Web-Login/SSO geplant; Browseraktionsschutz und begrenzte Jobs bleiben Pflicht. Die positiven LAN-Abnahmen vom 8. Dezember sind historische Deployment-Nachweise, keine aktuelle LAN-Freigabe. Details: [REPORT_VIEWER.md](REPORT_VIEWER.md) und [AP9_BROWSER_EXPERIMENT_CONTROL_ROADMAP.md](AP9_BROWSER_EXPERIMENT_CONTROL_ROADMAP.md).
- **AP9.0 lokal abgeschlossen — 11. Dezember 2026:** ausdrücklich beauftragter Vertrags-/Testvorbereitungsschritt, 92 fokussierte Tests bestanden und 16 zukünftige HTTP-Fälle übersprungen, unabhängiges Review ohne Blocker. Neuer Webdienst, weitere AP9-Implementierung, Training, Git und Deployment sind nicht freigegeben. [AP9_STATUS.md](AP9_STATUS.md), [AP9_CONTROL_CONTRACT.md](AP9_CONTROL_CONTRACT.md). Neue Hypothesen, Ziel-/Featureänderungen, größere Modelle, weitere Daten/Instrumente oder Hardware benötigen einen begrenzten separaten Auftrag. Neue Entwicklungsvergleiche dürfen 2025 nicht rückwirkend zum unabhängigen Test erklären. Die älteren ROADMAP.md / MODEL_DEVELOPMENT_ROADMAP.md enthalten historische Planung; diese AP-Statusübersicht und die Abnahmen haben für den tatsächlichen Lieferstand Vorrang.

## Vorhandene Grundlage

- Offline-Datenverarbeitung und Backtester mit gemeinsamen Ausführungs-/Kostenregeln.
- Chronologische Trainingsdaten, Ridge-Referenz, eingefrorene Modellinferenz und Modell-Backtest.
- HTML-Berichte; lokale Berichtskonsistenzprüfung und interner Viewer wurden ergänzt.
- Letzter ausgeführter Gesamttest nach AP3:891Tests bestanden; ohneTorch885bestanden und6reineTrainingstests übersprungen. Abnahmen: [AP1_RESULTS.md](AP1_RESULTS.md), [AP2_RESULTS.md](AP2_RESULTS.md), [AP3_RESULTS.md](AP3_RESULTS.md).
- Der Report-Service ist auf Hermes installiert und läuft separat aus einem Wheel; Andreas hat Browser- und VPN-Zugriff bestätigt.
- AP1-/Report-/Viewer-Stand ist unter `655b82c` committed und auf `origin/main` verifiziert. Andreas hat anschließend AP2 zur Umsetzung freigegeben; aktueller Stand in [AP2_EXPERIMENTS.md](AP2_EXPERIMENTS.md).

## Reihenfolge der Arbeitspakete

### AP0 — Stand sichern und nächsten Umfang vereinbaren

Änderungen prüfen und dokumentieren, ersten Forschungsmarkt und Datenbestand zuordnen, Entscheidungsspielräume und Freigaben für lokale Entwicklung, Training, Deployment und Git festhalten. Vorhandene Kernfunktionen nicht neu bauen.

**Abnahme:** Klarer Ausgangsstand, ein priorisiertes nächstes Paket und überprüfbare Fertig-Kriterien. Keine vermischten parallelen Änderungen auf denselben Dateien.

### AP1 — Echten Referenzdatensatz und Experimentvertrag herstellen

**Technisch abgeschlossen am 15. November 2026.** Ausgeführte Referenz, Reproduzierbarkeit, unabhängiges Review und interner Bericht: [AP1_RESULTS.md](AP1_RESULTS.md). AP2 wurde anschließend ausdrücklich zur Umsetzung freigegeben; siehe [AP2_EXPERIMENTS.md](AP2_EXPERIMENTS.md).

Einen verfügbaren historischen Datensatz importieren; Instrument, Quelle, Zeitzone, Handelszeiten, Preis-/Mengenraster, Kosten, Auflösung, Zeitraum und Nutzungsbedingungen festhalten. Rohdaten unverändert außerhalb Git lagern, normalisierte Version mit Kennung referenzieren. Trainings-, Validierungs- und finalen Testzeitraum festlegen. Vorhersageziel, Verfügbarkeit und geplante Ein-/Ausstiege abstimmen; die bisherige Close-Label-/Open-Exit-Abweichung bewusst entscheiden, nicht übersehen.

**Abnahme:** Ein wiederholbarer Import und Ridge-/Regel-Referenzlauf auf denselben Daten; fachlich überprüfte Beispiel-Labels, getestete Zeitgrenzen und dokumentierte Datensatzkennung. Keine großen Datensätze oder Secrets im Git-Repo. Ein finaler Testzeitraum wird nicht für laufendes Tuning genutzt.

### AP2 — Einheitliche Experiment-Konfiguration und Laufverwaltung

**Technisch abgeschlossen.** Konfigurierbare lokale CLI, überprüfte Snapshots/Parents/Replays, Status/Logs und explizite Vergleichsbedingungen sind implementiert. Abnahme mit echten Läufen, 786 Tests, unabhängigem Review und installiertem Wheel: [AP2_RESULTS.md](AP2_RESULTS.md). Keine Freigabe für AP3 oder spätere Pakete daraus ableiten.

Ein konfigurierbarer Ablauf für Daten -> Training -> eingefrorenes Modell -> Vorhersagen -> Backtest -> Bericht. Jeder Run erhält ID, optionalen Parent, Hypothese, unveränderlichen Konfigurationssnapshot, Datensatz-/Split-/Feature-/Zielversion, Code-/Dependency-Stand, Seed, Status, Logs und Artefaktpfade. Vorhersageartefakte machen Modell und Handelsregel getrennt auswertbar. Für den Start genügt ein einfacher lokaler Mechanismus statt zusätzlicher Plattform-Infrastruktur.

**Abnahme:** Ein Ridge-Experiment lässt sich mit einem dokumentierten Aufruf ausführen und aus seiner Konfiguration erneut starten. Alte Ergebnisse werden nicht überschrieben. Unterschiedliche Daten-/Kostenbedingungen werden erkennbar und nicht stillschweigend als fairer Modellvergleich behandelt. Reproduzierbarkeit wird geprüft; ein Seed allein ist keine plattformübergreifende Bitgleichheitsgarantie.

### AP3 — Erstes kleines tabellarisches neuronales Modell, Ende-zu-Ende

**Technisch abgeschlossen.** Das festgelegte MLP4→16→8→1 wurde tatsächlich trainiert, sicher gespeichert/geladen, im bestehenden Ledger bewertet und intern als Vergleich zu Ridge/Null/SMA veröffentlicht. Reales Replay,891Tests,885/6ohneTorch und unabhängige Reviews: [AP3_RESULTS.md](AP3_RESULTS.md). Negative Leistung ist dokumentiert;2025 bleibt reserviert. AP4 wurde anschließend ausdrücklich zur Umsetzung freigegeben.

Separates, festgelegtes Trainingsenvironment erproben, das den vorhandenen Backtest nicht destabilisiert. Zunächst dieselben Merkmale, Zieldefinitionen und Zeitgrenzen wie die Ridge-Referenz verwenden. Kleines neuronales Modell trainieren, Training/Validierung protokollieren, Gewichte und Vorverarbeitung speichern, zeitgestempelte Vorhersagen exportieren und im vorhandenen Backtester bewerten.

**Abnahme:** Ein kleiner Trainingslauf ist wirklich ausführbar; Reload-Inferenz funktioniert; Bericht vergleicht NN, Ridge und Nullvorhersage unter gleichen Bedingungen. Der Meilenstein ist eine funktionierende Trainingskette, nicht ein versprochener Renditevorteil. Zunächst begrenzter Smoke-Test statt langer GPU-Jobs.

### AP4 — Webseite als Modell- und Experimentvergleich

**Technisch abgeschlossen und intern veröffentlicht.** Reale/wheelbasierte Browser- und Datenabnahme, 1.028 Tests sowie unabhängige Schlussreviews: [AP4_RESULTS.md](AP4_RESULTS.md). Scope und Schnittstellen: [AP4_WORKBENCH.md](AP4_WORKBENCH.md). Separate Freigabe für Git und Veröffentlichung am 16. November 2026 erteilt; Live-HTTP, zweiter LAN-Rechner und Desktop-/Handy-Browser geprüft. Keine automatische Freigabe für AP5.

Die HTML-Galerie um strukturierte Run-Ansichten erweitern: Datensatz/Zeitraum, Modell, Parameter, Laufstatus und Detailbericht. Mehrere kompatible Runs auswählen, Konfigurationsunterschiede hervorheben, Trainingskurven und Vorhersagegüte separat von Equity, Drawdown, Kosten und Tradeanzahl darstellen. Zunächst lesend; keine beliebigen Shell-Kommandos oder Pfade aus dem Browser.

**Abnahme:** Andreas kann zwei echte Experimentläufe im Browser vergleichen und sehen, was gleich blieb und was geändert wurde. Erfolgskriterien und Datenbasis sind verständlich, unpassende Vergleiche werden markiert oder abgewiesen.

### AP5 — Komfortables Variieren, Neu-Training und begrenztes Tuning

**Lokaler Funktionsumfang technisch abgeschlossen und real abgenommen; unabhängige Schlussreviews ohne offene Befunde.** Varianten/Replay, v3-Modellparameter, private budgetierte CLI-Queue und deklarative Vergleiche bis vier Varianten: [AP5_EXPERIMENT_CONTROL.md](AP5_EXPERIMENT_CONTROL.md). Vier begrenzte echte Fits, bytegleiches Replay, 1.143 Tests und isoliertes Wheel: [AP5_RESULTS.md](AP5_RESULTS.md). Browser-Jobsteuerung bleibt ausdrücklich zurückgestellt. Nach separater Git-/Veröffentlichungsfreigabe ist die AP5-Sammlung intern lesend erreichbar; Live-HTTP, zweiter LAN-Rechner und Desktop-/Handy-Browser erfolgreich geprüft. Keine automatische AP6- oder neue Trainingsfreigabe.

Aus einem bestehenden Run eine neue Konfiguration ableiten. Lernrate, Modellgröße, Regularisierung, Lookback, Trainingsdauer und Daten-/Featureversion bewusst als unterschiedliche Änderungskategorien behandeln. Einfache manuelle Varianten zuerst, danach kleine deklarative Parametersuchen. Modellparameter, Handelsregeln und Hyperparametersuche unterscheiden. Vor Browser-Start/Abbruch eine echte Job-Schicht mit Warteschlange, Zuständen, erlaubten Parametern, Ressourcen-/Zeitbudget, Zugriffsschutz und CSRF-Schutz bereitstellen; den heutigen lesenden Viewer nicht einfach zu einem Kommando-Endpunkt machen.

**Abnahme:** Ein neuer Run kann mit validierten Parametern gestartet und nachvollziehbar verfolgt werden. Parent, Änderungen, Fehler/Abbruch und Budget bleiben sichtbar. Keine unkontrollierten Trainingsschleifen; Auswahl anhand Validierung, nicht finalem Test.

### AP6 — Deterministische Bilddaten aus derselben Historie

**Technisch abgeschlossen, unabhängig abgenommen und intern veröffentlicht am 16. November 2026.** 64 echte Auditbilder, bytegleiches Cache-/Wheel-Replay, 1.295 Tests und Browser-Pixelprüfung sind erfolgreich. Nach den zunächst fehlgeschlagenen Reviews genehmigte Andreas verbindlich private, eigene Ausgabeordner; Rollback-/EMFILE-Bereinigung wurden korrigiert und das Schlussreview ist ohne offene Befunde grün. Die selbstenthaltende AP6-Vorschau ist über die vorhandene Report-Galerie erreichbar. Separate Git-/Website-Freigabe erteilt; Ergebnisse und Grenzen: [AP6_RESULTS.md](AP6_RESULTS.md). Keine automatische AP7-/Trainingsfreigabe.

Chartbilder aus denselben kausalen Fenstern und Zielen erzeugen. Renderer, Ausschnitt, Auflösung, Indikatoren, Achsenskalierung und Cache-Schlüssel versionieren. Zukünftige Kerzen, zukünftige Skalierungsstatistiken und sichtbare Ziel-/Ergebnisbeschriftungen ausschließen. Bilder bei Bedarf zwischenspeichern statt unkontrolliert Rohdaten zu vervielfachen. Echte Plattform-Screenshots sind ein zusätzlicher Daten-/Darstellungsfall; ihre Zeitzuordnung und Abweichung von synthetischen Charts separat prüfen.

**Abnahme:** Für jede Beispielprognose ist das tatsächliche Eingabebild mit historischen Kerzen und Zeitpunkt verknüpft. Tests prüfen Daten-/Cache-Trennung und unzulässige Zukunftsinformationen.

### AP7 — Bildmodell in denselben Experimentablauf integrieren

**Technisch abgenommen, intern veröffentlicht und von Andreas mit „Sieht gut aus“ bestätigt am 22. November 2026. Der abschließende Commit/Push wurde anschließend freigegeben.** Volle Kohorte (18.528 Training/6.192 Validierung), tatsächliches 5.409-Parameter-CNN, zwei budgetierte reale Fits mit 27 bytegleichen Artefakten, 1.460 Tests mit Torch bzw. 1.445/15 ohne, unabhängige Reviews und installiertes frameworkfreies Reload aller Prognosen sind grün. Live-Desktop/390px/320px, erste acht echte Tradebilder mit Pixelprüfung und zweiter LAN-Host geprüft. Bekannte schmale UI-/Audit-Dichte-Grenzen sind dokumentiert; kein Profitabilitätsbeleg, 2025 bleibt reserviert. Ergebnisse: [AP7_RESULTS.md](AP7_RESULTS.md). Website- und abschließende Git-Freigabe wurden separat erteilt; AP8 ist nicht freigegeben.

Ein kleines Bildnetz auf dem vereinbarten Ziel trainieren und als neuen Modelltyp in den vorhandenen Runner integrieren. Kein zweiter Backtester und keine separate Kontoführung. Numerische und visuelle Modelle auf gleichen eligible Entscheidungen, Zeiträumen und Kosten vergleichen; verbleibende unterschiedliche Informationsmengen explizit ausweisen.

**Abnahme:** Trainieren, Speichern, Inferenz, Backtest und Webseitenvergleich funktionieren für Zahlen- und Bildmodell. Die Webseite zeigt zu einem Trade das betrachtete Bild und die zugehörige Prognose.

### AP8 — Robustheitsprüfung und kontrollierte Ausweitung

**AP8A am 26. November 2026 technisch abgenommen und nach separater Freigabe intern veröffentlicht; Commit/Push gehören zum genehmigten Abschluss.** Der veröffentlichte eigenständige Studienbericht enthält die integrierte lesbare Tabellendarstellung; die bestehenden AP2–AP7-Sammlungen und der Viewer-Dienst bleiben unverändert. Frische Vollsuiten: 1.649/22 ohne Torch, 1.671/0 mit Torch; Live-Browser und zweiter LAN-Rechner geprüft. Andreas' eigene Sichtabnahme bleibt offen. Der genehmigte begrenzte Abschnitt umfasst vier neue Fits (CNN/MLP Seeds 1/2), zwei unverändert wiederverwendete Seed-0-Referenzen sowie 2024-Entwicklungsdiagnostik nach Kalender/Uhrzeit und drei Kostenannahmen. Beide Vollsuiten, das frameworkfreie installierte Reload/Replays aller neuen Prognosen/Ledger und der unabhängige tatsächliche Artefaktreview (274 Prüfungen) sind bestanden. Der Originalbericht bleibt unverändert; eine separat geprüfte Darstellungsvorschau behebt dessen schlecht lesbare Handytabellen. Ergebnisse und klare Abnahme-/Darstellungsgrenzen: [AP8_RESULTS.md](AP8_RESULTS.md). Alle sechs Standardkostenergebnisse sind negativ. **2025, rollierende Fits und der gesamte AP8-Abschluss bleiben offen und benötigen eigene Freigabe.**

**AP8B am 30. November 2026 technisch abgenommen und nach separater Freigabe intern veröffentlicht; Commit/Push gehören zum genehmigten Abschluss.** Zwei genehmigte chronologische Expanding-Fenster mit getrennten Fit-/Checkpoint-/Scoring-Phasen und je einem echten CNN-/MLP-Fit wurden vollständig ausgeführt. Genau vier Slots verbraucht; keine weiteren Fits. Vollsuiten 1.823/26 ohne Torch und 1.849/0 mit Torch, vollständiges frameworkfreies Modell-/12-Ledger-Replay, unabhängiger tatsächlicher Artefaktreview mit 213 Prüfungen und tatsächliche Browser-QA mit 33 Prüfungen/18 Aufnahmen bestanden. Alle vier Standardkostenergebnisse negativ; 2024 bleibt retrospektive Entwicklung, zwei getrennte Flat-start-Konten sind kein kontinuierliches Portfolio. 2025 bleibt geschlossen. Ergebnisse/Grenzen: [AP8B_RESULTS.md](AP8B_RESULTS.md); Arbeitsstand: [AP8B_STATUS.md](AP8B_STATUS.md). Live unter `/reports/ap8b-rolling-development-20261130.html`; 33 Live-Browserprüfungen/18 Aufnahmen und bytegleicher Abruf vom zweiten LAN-Rechner bestanden. Website-/Git-Freigabe separat erteilt; die praktische Abnahme des Vergleichs und der Gesamtabschluss von AP8 bleiben offen.

**AP8C am 6. Dezember 2026 lokal technisch abgenommen; nicht veröffentlicht, kein Commit/Push/Deploy.** Nach separater Freigabe wurde genau eine eingefrorene 2025-Evaluation und eine erfolgreiche separate Verifikation ausgeführt, null neue Fits. Vollständiger Same-Code-Replay plus separat implementierte Prognose-/Ledger-Arithmetik für alle neun Szenarien bestanden. Reale Browser-QA bei 1440/390/320 Pixel: 150 Checks / 38 Screenshots; pro Ansicht alle 44 Tabellen mit 12.678 Datenzellen und 18 Diagramme mit 4.568 Linienpunkten gegen die gespeicherte Studie abgeglichen. Alle 695 erfassten Altdateien, vier Website-Antworten und Service-/Release-Zustand unverändert. CNN, MLP und SMA sind bei Basiskosten negativ; kein profitabler Modellvorteil nachgewiesen. 2025 ist jetzt beobachtet und darf nicht für unautorisiertes Finaltest-Tuning oder Wiederholungen benutzt werden. Lokaler Abschlussnachweis, Berichtspaket und Grenzen: [AP8C_STATUS.md](AP8C_STATUS.md). Andreas hat anschließend die Verständlichkeit des Berichts bestätigt und Commit/Push separat freigegeben (Discord `1579886021305442426`); das ist keine Freigabe für Veröffentlichung/Deployment oder weitere Forschung. Der Gesamtabschluss von AP8 und die praktische Abnahme des gesamten Workbench-Workflows bleiben separat. Die Aussagen über geschlossenes 2025 in den AP8A/AP8B-Absätzen sind historische Momentaufnahmen. Die unveränderlichen ursprünglichen Protokoll-/Snapshot-Vorschlagsflags sind durch separat gebundene Freigaben ergänzt, nicht nachträglich umgeschrieben.

Nach eingefrorener Modell-/Regelauswahl auf unberührten Zeiträumen prüfen; zeitlich rollierende Prüfungen und mehrere Seeds mit begrenztem Budget ergänzen. Ergebnisse nach Sitzung/Marktphase und Kostenannahmen aufschlüsseln. Erst dann Datenumfang, automatische Suchen, weitere Instrumente oder Trainingshardware nach tatsächlichem Engpass ausweiten.

**Abnahme:** Aussagekräftiger Abschlussbericht mit Grenzen und negativer Evidenz; kein Finaltest-Tuning. Ergebnisse sind Forschungsbefunde, keine Profitabilitätsgarantie.

### AP9 — MLP-Experimente im Browser (AP9.4 in zusätzlicher Reviewkorrektur; kein produktives Training)

**22. Dezember,07:08 UTC: AP9.4-Abschluss derzeit gesperrt.** Zusätzliche Produktbefunde
sind korrigiert; ein neuer unabhängiger Abschlussgate-Befund zur exakten Browser-/
Paketidentitätsbindung bleibt offen. Nach zwei Korrektur-/Reviewrunden keine automatische
weitere Reparatur. Zwei HTTP409-Fokusfehler ungeklärt, neue Vollsuiten/Paket/Browser
fehlen. Ältere grüne Zahlen unten gehören zum Vor-Reviewstand, nicht zur aktuellen Freigabe.

Andreas hat am 8. Dezember 2026 nach dem erfolgreichen MLP-Weight-Decay-Bedienungsbeispiel einen konkreten Plan für Parameteränderung und begrenzte Trainingsaufträge über die Website angefragt. AP9.0 ist seit dem 11. Dezember abgeschlossen, AP9.1 seit dem 13. Dezember technisch und über echten VPN-Zugriff abgenommen. Die beauftragte AP9.2 ist am 20. Dezember nach technischen Gates, echter Entwurfserstellung/Vorschau über VPN und Andreas' Bestätigung von Darstellung und Neuladeprüfung abgeschlossen: genau eine Parameteränderung mit verbindlicher Vorschau, noch kein Training. Die am 19. Dezember freigegebene Zugangsregel erlaubt Heimnetz plus VPN. Temporärer Control-Zugang wieder geschlossen; Viewer 8086 bleibt verfügbar. Details in [AP9_STATUS.md](AP9_STATUS.md). **AP9.4 wurde anschließend beauftragt und ist lokal technisch geprüft (Abschluss22. Dezember):** Ergebnislink, sichere Referenz-/Variantenansicht mit Diff, gemeinsamen Kurven, Kennzahlen/Monaten und Beispielen; unabhängige Reviews, finale serielle Core-/Control-Suiten und installiertes Paket/Browser1440/390/320 geprüft. Erfolgreiche Läufe vom21. Dezember am22. Dezember gegen unveränderte Anwendungs-/Testbytes verifiziert; keine echten neuen Fits oder permanente Dienste. Details in [AP9_RESULT_COMPARISON.md](AP9_RESULT_COMPARISON.md). **Weitere Umsetzung ab AP9.5, neue Fits, permanentes Deployment und Git-Abschluss bleiben getrennte Freigaben.**

Der Plan steht in [AP9_BROWSER_EXPERIMENT_CONTROL_ROADMAP.md](AP9_BROWSER_EXPERIMENT_CONTROL_ROADMAP.md). Ziel: Referenz wählen → neue Einzelparameter-Variante → Änderungen/Budget bestätigen → geschützter Start/Status/Abbruch → direkter Vergleich auf Handy und Desktop. Bestehende AP5-Konfiguration/Queue/Training wiederverwenden; zunächst MLP, keine automatische CNN-Parametrisierung.

Reihenfolge: AP9.0 Vertrags-/VPN-/Testplanung; AP9.1 VPN-geschützter Lesebereich ohne zusätzliches Web-Login; AP9.2 Formular und verbindliche Vorschau; AP9.3 begrenzte idempotente Jobsteuerung; AP9.4 integrierter Vergleich; AP9.5 technische Abnahme und separat freigegebener Rollout; AP9.6 Andreas' persönliche Workflow-Abnahme. Altdaten/Referenzen und bisheriger Viewer bleiben erhalten. Reale Fitbudgets, Git und Deployment sind eigene Freigabepunkte.

**Abnahme:** Andreas kann eine erlaubte MLP-Variante selbstständig vom Handy aus ändern, starten, verfolgen/abbrechen und gegenüber einer tatsächlich vergleichbaren Referenz auswerten – ohne Terminal und ohne den Agenten als notwendigen Zwischenschritt. CNN-Varianten und weitere Forschungsbedingungen bleiben Folgepakete.

## Priorisierung

Der erste nutzbare vertikale Durchstich ist AP1 -> AP2 -> AP3 -> AP4. Danach ist tabellarisches Training mit Browservergleich verfügbar, ohne auf den Bildzweig warten zu müssen. AP5 verbessert die Iteration, AP6/AP7 erweitern die Eingabemodalität. Zeitgrenzen, Datenleakage-Schutz und Testdisziplin gelten ab AP1, nicht erst in AP8. Keine Dauer- oder Hardwareversprechen vor Dateninventar und Smoke-Test.

## Effiziente Zusammenarbeit mit dem Agenten

- Pro Auftrag ein abgrenzbares Paket mit Ziel, Nicht-Zielen, Abnahmetest, Änderungsfreigabe und Ressourcenbudget. Andreas entscheidet Forschungsfrage, Priorität und Trade-offs; der Agent setzt um, testet und legt Belege vor.
- Projektziel/Roadmap und Entscheidungen im Repo pflegen; aktueller Arbeitsstand in einer kurzen Statusdatei mit fertigen/offenen Punkten, Testkommandos und nächstem Schritt. Geheimnisse gehören nicht in Kontextdateien. Keine Erwartung unbegrenzter Chat-Erinnerung.
- Ein aktiver Implementierungsstrang; unabhängige Subagenten für abgegrenzte Aufgaben/Reviews. Änderungen auf getrennten Dateien oder Worktrees. Nicht mehrere unkoordinierte Editoren auf denselben Branch loslassen.
- Umsetzung lokal mit Tests zuerst, Gesamttests, kurzem unabhängigem Review und nachvollziehbaren Artefakten. Lokale Arbeit, Commit, Push und Deployment haben getrennte Freigaben.
- Lange Trainingsläufe als dauerhafte Jobs mit Logs, Status, Stop und Ressourcenlimits ausführen, nicht an eine offene Chat- oder Subagent-Sitzung binden. Nur freigegebene Laufzeit/Kosten verbrauchen.
- Benötigte Voraussetzungen: ein zugänglicher Datenordner, Metadaten/Beispieldatei, erster Markt/Zeithorizont, Hardware-/Speicher-/Trainingsbudget und Rückmeldung anhand konkreter Berichte. Administrative Installationen bei tatsächlichem Bedarf; kein pauschaler Root-Zugriff erforderlich.
- Die frühere Browserblockade durch fehlende libatk-1.0.so.0 wurde für die AP4-QA ohne sudo gelöst: separat entpackte Bibliotheken und isoliertes Chromium/CDP ermöglichen echte Desktop-/Handy-Screenshots und Bedienabläufe. Die Serving-Umgebung benötigt weiterhin keinen Browser und kein Trainingsframework.

## Historische Ausgangsinventur vor AP1

Die folgende Inventur beschreibt den damaligen Checkout und die unbekannten alten GER30-Daten. Die später beschaffte, separat geprüfte Dukascopy-Referenz liegt außerhalb Git; die maßgeblichen Nachweise sind [AP1_RESULTS.md](AP1_RESULTS.md), [AP2_RESULTS.md](AP2_RESULTS.md) und [AP3_RESULTS.md](AP3_RESULTS.md).

Im aktuellen Checkout gefunden: drei versionierte synthetische CSV-Fixtures unter tests/fixtures. Kein datasets/-Verzeichnis, keine echten historischen CSV-/Parquet-Datensätze und keine gespeicherten Modellgewichte in den geprüften Dateiformaten. Die Regeln ignorieren *.csv mit Ausnahme der Test-Fixtures sowie /datasets/.

Die bestehenden Dokumente beschreiben frühere lokale GER30-Daten und Ergebnisse; die referenzierten datasets/-Artefakte fehlen hier. Diese Ergebnisse sind nicht durch neu gelaufene Experimente auf diesem Server bestätigt.

In der Git-Historie existiert jedoch ein kleiner früherer Datenausschnitt:
- Commit e233b82 führt backtest/data/btc/5min/dev.csv ein.
- Commit 918b6b0 verschiebt ihn nach backtester/data/btc/5min/dev.csv.
- Commit 40b3bd6 entfernt ihn.
- Vorhandener Blob: 15.017 Bytes, 157 Datenzeilen; Zeitstempel laut Datei von 2017-08-17 04:00:00 bis 2017-08-17 17:00:00, ohne explizite Zeitzone. Instrument-/Quellzuordnung aus dem Pfad allein nicht als fachlich verifiziert behandeln.

Der kleine Ausschnitt ist aus Git wiederherstellbar, wurde aber nicht ungefragt in den Checkout zurückgeschrieben. Größere ursprüngliche Datensätze müssen separat bereitgestellt oder auf dem alten Speicher lokalisiert werden.
