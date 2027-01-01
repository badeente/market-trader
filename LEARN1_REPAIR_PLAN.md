# LEARN-1R — begrenztes Reparaturpaket für Qwen vor weiterem Training

Stand: **1. Januar 2027**. Dokumentationsauftrag Andreas, Discord
`1588533465958326396`; Grundlage: unabhängiges Review des ersten Input-Runs.

**Aktueller Qwen-Einstieg.** Dieser Nachtrag hat für die vier Review-Befunde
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
