# LEARN-1 — Lernfähigkeit vor EMA-Ablation prüfen (Qwen-Vertrag)

## Aktueller Qwen-Einstieg — 1. Januar 2027: zuerst LEARN-1R

**Vorrangiger Nachtrag:** [LEARN1_REPAIR_PLAN.md](LEARN1_REPAIR_PLAN.md),
Andreas `1588533465958326396`. Der Harness existiert inzwischen; der erste
A/input-Run ist ausgeführt, nach neuem Review aber nur teilweise abgenommen.
Eingabesensitivität am untrainierten Modell ist belegt, Lernfähigkeit nicht.
Vor B/C zuerst R1–R5: echte Bildänderungs-Coverage, wirksames VRAM-Limit,
persistenter finaler Parent-Bericht, striktes A+B-Gate und unabhängige Tests.
Aktueller Befund: [LEARN1_RESULTS.md](LEARN1_RESULTS.md).

**Jetzt nur Dokumentation beauftragt.** Umsetzung gesondert freigeben; danach
R-Paket liefern und stoppen. Ein A-Rerun und jede B-/C-Stage brauchen eigene
Manifeste/Run-Freigaben. Kein automatischer Übergang, EMA-Sweep oder H-Neulauf.
Die folgenden Abschnitte bleiben der ursprüngliche Forschungsvertrag; die
vier neuen Reparaturanforderungen präzisiert der verlinkte Nachtrag.

Stand: 31. Dezember 2026. Andreas, Discord `1588154025273204861`.
**Aktuelle Priorität vor Wiederholung der Serie 1. Dieser Auftrag ist Planung,
keine Implementierungs-, Installations-, Run-, Deployment- oder Git-Freigabe.**

## Ausgangspunkt und Forschungsfrage

PERF-1H ist abgeschlossen: `perf1h-hm4run6144/perf1h_ab.json`, Exit 0,
H-Abnahme und Diagnose bestanden; primäre warme Epoche Legacy 149,63 s versus
Array 23,42 s, exakte Parität bei Toleranz 0.0. Nachweis und private Pfade:
[PERF1_RESULTS.md](PERF1_RESULTS.md). Nicht erneut H bauen oder ausführen.
Das belegt Performance und Backend-Äquivalenz, nicht ausreichendes Lernen.

Aktives Rezept laut `scripts/serie1_ablation.py`, `numeric_input.py` und
`cnn_v2_training.py`: acht M15-Kerzen im Bild, Ziel zwei Kerzen voraus,
EMA50 aus kausaler Historie (SMA-Initialisierung, mindestens 50 abgeschlossene
Kerzen). Genau EIN aktueller EMA-Wert, train-only-zscore-normalisiert, geht
in einen separaten Dense-Head; keine EMA-Linie, kein Verlauf, kein expliziter
Kursabstand/Steigung. Das Bild ist fensterrelativ skaliert. Untersucht wird
zunächst dieser bestehende `candles+ema50`-Arm, nicht die Qualität aller
EMA-Darstellungen. Bestehende Normalisierung und Modellklasse bleiben gleich.

Andreas' Hypothese: Ein unzureichend lernendes/optimiertes oder unempfindliches
Modell könnte einen EMA-Nutzen verdecken. **Underfitting ist offen, nicht
bewiesen.** Keine Diagnose aus 30 Epochen oder nullnahen Prognosen allein.

## Reihenfolge, Dateien und Schnittstellen

Qwen implementiert nach gesondertem Go begrenzt LEARN-1A–D mit Tests;
Hauptagent definiert/prüft die Gates, führt Tests selbst aus und nimmt ab.
Echte Diagnose-Stufen werden anschließend einzeln mit Manifest freigegeben.
Keine komplette 2-Arme/3-Seeds-Serie und keine Lernraten-/Architektursuche.

Im ursprünglichen Plan vorgeschlagene, inzwischen vorhandene Dateien
(nicht neu bauen; nach R-Freigabe gezielt reparieren):
- `src/market_trader/learning_readiness.py`: deterministische Auswahl,
  Eingabetraces, kleine Diagnosefits, Metriken und maschinenlesbarer Bericht.
- `scripts/serie1_learning_readiness.py`: explizite Stage-CLI/Supervision.
- `tests/test_learning_readiness.py`: winzige synthetische Fixtures und Fehlerfälle.

Vorhandene Einstiegspunkte, nicht neu bauen:
- `scripts/serie1_ablation.py`: Spec, Seeds/Recipe, vorhandene Array-Anbindung.
- `cnn_v2_training.py`: `_batch_tensors`, `_mse_over`, `fit_v2_model`,
  `_ema_vector`, `NUMERIC_SEMANTIC_VERSION`, train-only Stats/Checkpointregeln.
- `cnn_v2_model.py`: `CnnV2Model.forward`, CNN-/Numeric-Head und Fusion.
- `numeric_input.py`, `image_pixels_v2.py`, `v2_array_cache.py`: echte
  Feature-/Pixelpfade und Cache-Identitäts-/Trust-Prüfung.
- `performance_probe.py`: vorhandener begrenzter Supervisor; H-Diagnose-
  Helfer nur wiederverwenden, wenn ihr Lifecycle zu diesem Job passt.

CLI-Vertrag (GEPLANT, noch kein ausführbarer Befehl): erforderliche
`--stage input|tiny-fit|curves`, `--source-run`, `--array-cache-dir`,
`--output-dir`, `--device cpu|cuda`, `--seed 0`, `--max-wall-seconds`,
`--max-rss-mib`, `--max-vram-mib`, `--max-output-bytes`. Kein implizites
`all`, kein stiller CPU-Fallback und keine automatischen Folge-Stages.
Ein nicht unterstützter Modus oder fehlende Quellen scheitert vor dem Fit.

Bei unvermeidlicher Trainer-Erweiterung nur optionale Messung mit Default
`None`: vorgeschlagen `learning_observer=None` an `fit_v2_model`, mit
`observer(model, epoch_index, validation_mse)` nach epochaler Validation und
vor dem nächsten Update. Vor dem ersten Update einmal mit `epoch_index=-1`
und `validation_mse=None` aufrufen; der Beobachter misst dort Initial-TRAIN/Val
am tatsächlichen Modell, nicht an einem nachgebauten Zustand. Restaurierten
Bestzustand anschließend am zurückgegebenen Modell im Wrapper bewerten.
Callback darf keine Updates/RNG-Verbrauch auslösen,
Modellzustand/-Modus nicht dauerhaft verändern; Fehler müssen propagieren.
Bei `None` kein Zusatz-Eval und identische Updates/Rückgaben wie bisher.
Der bestehende `phase_observer` allein übergibt kein Modell und reicht für
Lernkurven nicht aus. Keine umfassende Trainer-Umschreibung.

## LEARN-1A — Eingabeänderung bis zur Prognose nachvollziehen

- [ ] Deterministisch 16 eligible TRAIN-Beispiele anhand gespeicherter
  Source-IDs auswählen. Nur Source-Historie bis zum jeweiligen decision_at;
  Source-/Spec-/Statistik-/Modellidentität und Indexreihenfolge sichern.
- [ ] Pro Beispiel Ausgangsbild, rohen EMA, verwendete TRAIN-Stats, tatsächliche
  Bild-/Numeriktensoren und feste Modellprognose nachvollziehbar protokollieren.
  Gewichte und Normalisierungsstatistik zwischen Varianten unverändert.
- [ ] Physikalisch gültige OHLC-Änderung im sichtbaren Fenster so wählen, dass
  Bildgeometrie tatsächlich verändert wird. Bildtensordifferenz nachweisen;
  native EMA-Neuberechnung dabei getrennt ausweisen, nicht als isolierte
  Bildintervention verkaufen. Zukunft niemals zur Featureberechnung nutzen.
- [ ] Zusätzlich isolierte Tensorinterventionen: Bild fest/EMA-Numerik ändern
  und Numerik fest/Bild ändern. Diese sind ausdrücklich künstliche Branch-
  Probes, keine neuen Marktbeispiele und keine gelabelten Ablationsdaten.
- [ ] Invarianz-Kontrolle: geeignete gemeinsame Preistransformation kann das
  fensterrelativ normalisierte Bild unverändert lassen. EMA bei festen globalen
  TRAIN-Stats kann trotzdem variieren; keine Ganzmodell-Invarianz unterstellen.
  Unverändertes Bild ist hier kein Bug, Quantisierung ist zu berücksichtigen.
- [ ] Rohänderungen in isolierter Kopie über den echten Preprocessing-Pfad
  rechnen. Kein alter Arrayeintrag unter falscher Identität, keine Manipulation
  bestehender Caches, keine Abschaltung der Trust-Prüfung. Keine Neubauten des
  vollen Caches. Falls nötig nur den begrenzten Diagnosesample neu aufbereiten.
- [ ] Vorhandenen trainierten Checkpoint nur mit verifizierter Identität und
  passendem Loader verwenden; bei fehlendem Checkpoint einen frisch initialisierten
  Seed-0-Modellzustand ausdrücklich als UNTRAINIERT kennzeichnen. Keine historische
  Modellreaktion rekonstruieren/erfinden. Später denselben Test mit LEARN-1B-
  Modell wiederholen, soweit dessen Artefakt wirklich vorhanden ist.
- [ ] Input-/Tensoränderung, Prognosedelta und Branch-Gradienten/Nullgradienten
  quantitativ berichten. Keine vorgegebene Richtung oder Mindestgröße der
  Marktprognose erzwingen. Delta allein beweist weder sinnvolles Lernen noch
  Vorhersagequalität. Bekannte Gewichte in Unit-Positivkontrollen müssen dagegen
  den konstruierten Signalpfad nachweislich durchlassen.

## LEARN-1B — Begrenzter Tiny-Set-Fit und synthetische Positivkontrollen

- [ ] Erste 64 unterschiedliche vorbereitete TRAIN-Eingaben innerhalb der ersten
  512 eligible TRAIN-Zeilen fest auswählen; Hash der tatsächlichen Tensorinputs
  zur Duplikaterkennung. Gleiche Inputs mit widersprüchlichen Targets sichtbar
  machen. Bei zu wenigen unterschiedlichen Inputs oder konstanter Zielgröße
  `inconclusive` statt endloser Suche/erzwungener Memorization. Keine Validation-
  Zeilen für Updates und keine Auswahl nach Validationserfolg.
- [ ] Bestehenden geprüften EMA-Arraycache für diese Auswahl read-only verwenden;
  Stats bleiben die auf vollständigem TRAIN gefitteten Referenzstats. Keine
  Feature-/Target-Neuskalierung für den echten Tiny-Fit. Kein voller `candles`-
  Cache nötig; der Zweigvergleich der Forschung folgt erst nach Diagnose.
- [ ] Neuer wegwerfbarer Modell-/Adam-Zustand, Seed 0, Batch 32, feste Reihenfolge,
  vorhandene MSE und Lernrate 0.01. Maximal **200 Optimizer-Updates pro Fit**;
  keine Auto-Verlängerung, anderen Seeds oder größeren Netze zum Grünmachen.
  Drei getrennte Fits maximal: echter Tiny-Satz und die beiden Kontrollen unten.
- [ ] Für den Tiny-Fit dieselbe `CnnV2Model`-Klasse und echte `_batch_tensors`-
  Eingaben nutzen. Ein isolierter Diagnose-Loop mit identischem Adam-/MSE-
  Schritt ist zulässig; keine zweite Produktions-Trainingsimplementierung,
  kein Umgehen der Arraycache-/Splitprüfungen durch manipulierte Counts.
  Ein-Schritt-Äquivalenz zur bestehenden Trainingsroutine auf kleiner Fixture
  testen. TRAIN-Evaluation ist keine unabhängige Validation und entsprechend benannt.
- [ ] Vorab festes Lernkriterium: initiale/endgültige Tiny-TRAIN-MSE bei festen
  Gewichten auswerten; Ziel `final_mse <= 0.1 * min(initial_mse, constant_mse)`.
  `constant_mse` ist die MSE des auf dem Tiny-TRAIN gefitteten Mittelwerts;
  nur Verbesserung gegenüber einer riesigen Anfangsprognose genügt nicht.
  Positiver endlicher Baselinewert erforderlich; Zeitpunkt des ersten Erreichens
  melden und dann stoppen. Das ist ein Diagnosekriterium, kein Marktgüte-Gate.
- [ ] Zwei klar SYNTHETISCHE Kontrolltasks mit unverändertem Modell: (1) Bild
  konstant, Numerik deterministisch variierend, künstliches Target proportional
  zum normalisierten EMA-Eingang; (2) Numerik konstant, einfach variierendes
  Bildintensitätsmuster, Target proportional zum Bildmittelwert. Je 64 Beispiele,
  feste Generator-Spec/Seed, Zielmaßstab 0.01, keine Marktaussage. Anwendbares
  Reduktionskriterium wie oben, maximal 200 Updates, Artefakte strikt getrennt.
- [ ] Initial/alle 10 Updates/am Ende Loss, Null-/Mittelwertbaseline, Prognose-
  Mittel/Streuung, finite Gradienten je Branch und tatsächliche Parameterdeltas
  sichern. NaN/Inf ist technischer Fehler; Nullgradienten nicht pauschal als
  Beweis eines kaputten Features werten (z.B. inaktive ReLU dokumentieren).
- [ ] Bei Nicht-Erreichen kein EMA-Urteil: Ausrichtung der Targets, Gradienten,
  Updateverdrahtung, Optimierung und mögliche Input-Mehrdeutigkeit untersuchen.
  Synthetischer Erfolg zeigt nur grundsätzliche Lernfähigkeit des Signalpfads;
  echter Tiny-Erfolg zeigt Anpassungsfähigkeit auf diesen Beispielen, nicht
  Generalisierung. Bei ungeklärtem Fehler vor LEARN-1C stoppen und Review einholen.

## LEARN-1C — Interpretierbare Lernkurven statt bloßer Abschluss-MSE

- [ ] Erst nach Interpretation von A/B und eigener Ausführungsfreigabe EINEN
  bestehenden `candles+ema50`-Fit, Seed 0, maximal 30 Epochen, Batch 32,
  Lernrate 0.01 und unveränderte Checkpoint-/Reihenfolgeregeln ausführen.
  Kein zweiter Arm, Epochen-/LR-Sweep oder Verlängern über das Budget.
- [ ] TRAIN- und Validation-MSE vor Updates, nach jeder Epoche und nach Restore
  des besten Checkpoints auswerten. Je Paar exakt derselbe Modellzustand und
  dieselbe MSE-Definition (`_mse_over`); Online-Batchloss ist KEIN Ersatz für
  End-of-Epoch-TRAIN-MSE. Zusatz-Auswertung nur mit deaktivierten Gradienten,
  mini-batchweise; kein Zurückhalten aller Aktivierungen/kompletter Bildtensoren.
- [ ] Für beide Splits die Nullreturn-MSE separat sowie die konstante Prognose
  aus dem vollständigen TRAIN-Targetmittelwert berichten. Validation beeinflusst
  weder Stats noch Updates/konstante Baseline; bestehende Checkpointauswahl bleibt.
  Epochennummer, Modellidentität, aktuelle/beste MSE, Prognosemittel/-streuung und
  tatsächlich konsumierte Updates speichern. Zusätzliche Evalkosten getrennt messen.
- [ ] Keine Daten aus 2025 für diese Diagnose; 2025 ist bereits früher ausgewertet
  und wird nicht zum unberührten Holdout umdeklariert. Lernkurven sind Development-
  Diagnose, kein unabhängiger Schlussnachweis.

## LEARN-1D — Tests, Befund und Stopppunkte

- [ ] RED/GREEN-Unit-Tests mit winzigen Fixtures: Roh-/Tensor-Provenienz,
  erwartete Bildinvarianz versus echte Änderung, getrennte Branch-Probes,
  stale/wrong-source-Cache abweisen, Checkpoint fehlt → ehrlich untrainiert;
  keine geänderten Targets/Validation-Leaks durch Perturbation.
- [ ] Reproduzierbare Auswahl, widersprüchliche Duplikate, Nullvarianz-/nichtfinite
  Baselines, Updateschritt-Äquivalenz, echte Parameteränderung versus eingefrorener
  Optimizer, beide positiven Kontroll-Signalpfade und 200-Update-Stop testen.
  Unit-Tests benutzen kleinere eigene Schrittlimits, nicht die realen GPU-Fits.
- [ ] Kurven-Tests: Train/Val gleicher Checkpoint, expliziter Best-Restore,
  konstante Baseline TRAIN-only, Beobachter-Default ohne Semantikänderung,
  Callbackfehler propagiert; keine Kurven aus historischen Abschlusswerten erfinden.
- [ ] CLI-/Supervisor-Tests: Pflichtargs, fehlende Quelle, falscher Cache, Caps,
  eigener Child-Lifecycle/Teilbericht bei Kill, Output-Budget und keine Auto-Retries.
  Technischer Fehler/Cap-Abbruch → Nichtnull-Exit und Teil-Evidenz, kein Erfolgssiegel.
- [ ] Valider negativer Lernbefund ist KEIN technischer Absturz: Bericht trennt
  `execution_status`, `learning_readiness_passed`, `inconclusive` und Begründung.
  Ein vollständig gemessener negativer Befund darf Exit 0 haben, aber niemals
  automatisch die EMA-Ablation freischalten. Fehlende Evidenz nicht als bestanden.
- [ ] Hauptagent führt fokussierte und relevante bestehende Trainer-/Array-/H-
  Regressionen unabhängig aus, prüft Originalberichte und aktualisiert Graphify
  nach Codeänderungen. Qwens Testmeldung allein ist keine Abnahme.

## Ressourcen, Bericht und Entscheidung

Budgetvorschlag, **noch NICHT freigegeben**: A/input 900 s, B/tiny-fit 900 s,
C/curves 1800 s, je separat beauftragtem Job inklusive Setup/Finalisierung.
Je Job 6144 MiB RSS / 4096 MiB eigener GPU-Allocator-Speicher / 256 MiB gesamter
Output inklusive Modelle, Reports, Kurven und Logs. Der für H genehmigte 6144-
Cap gilt nicht automatisch für neue Forschungsjobs. Vorher echter Zielhost,
freier RAM/VRAM, Platte, cgroup-Grenzen, vorhandene Checkpoints/Caches und
konkurrierende Qwen-Arbeit prüfen; Manifest und Budget explizit freigeben lassen.
Schritt- UND Wallgrenzen gelten, nur eigener erfasster Prozessverband beenden.
Keine fremden Jobs stoppen, kein globaler Cacheflush oder Reclaim-Trick.

Neuer privater Output je Stage: `learning_readiness.json`, Sample-/Code-/Daten-
Manifest, Perturbationstraces, `learning_curves.jsonl` soweit ausgeführt,
Baseline-/Gradient-/Update-/Ressourcenbelege und echte Exitcodes; Diagnosemodelle
mit passendem Format/checksummenbasiertem Reload getrennt von H speichern.
Report enthält Stage, Arm/Encoding/Statistikidentität, seed, device, caps,
completed_work, Messwerte, fehlende/optionale Evidenz, Befund und nächste Entscheidung.
Während des Laufs begrenzt persistieren; letzter Marker/Messung auch bei Abbruch
bleibt erhalten. Keine Öffentlichkeit, keine Veränderung frozen Daten/Caches/H-
Artefakte, der Forschungsvereinbarung oder vorhandener Resultate.

Entscheidung nach unabhängiger Prüfung:
- Input kommt nicht korrekt an → kleiner Ursachenfix, nicht mehr Epochen.
- Tiny-Fit/Kontrolltask scheitert → Optimierung/Signalpfad/Representation
  eingrenzen; nicht automatisch Underfitting behaupten oder EMA ausschließen.
- Train gut, Validation schlecht → Generalisierung untersuchen; bloß länger
  trainieren ist daraus nicht begründet.
- Train weiterhin schwach → Optimierung, Kapazität und Informations-/Target-
  Mehrdeutigkeit bleiben Kandidaten. Erst EINEN begründeten Faktor unter neuem
  Budget variieren, keine pauschale Architektur-/EMA-/LR-Suche.
- Diagnostik ausreichend geklärt → zur korrigierten Serie 1 (gleiche Cohort,
  Seeds und Rezept pro Arm) zurückkehren, mit getrenntem Cache-/Runbudget.
  Darstellung ändern nur als versionierten neuen Forschungszweig.

**Aktueller Stopppunkt:** Plan lesen → separat beauftragte begrenzte Umsetzung
mit Tests → unabhängiges Review → explizite Freigabe je realer Diagnose-Stage.
Kein Commit/Push, Deployment, Vollcache-Build, Sweep oder Shutdown aus diesem
Dokumentationsauftrag ableiten.
