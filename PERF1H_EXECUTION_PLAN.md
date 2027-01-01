# PERF-1H — ausführbarer Implementierungs- und Messvertrag für Qwen

## Aktueller Verweis — 1. Januar 2027: H abgeschlossen, A-DEVICE zuerst

Qwen liest **[LEARN1_REPAIR_PLAN.md — A-DEVICE-1–3](LEARN1_REPAIR_PLAN.md)**,
Andreas `1588613920589877319`. Echter A-Versuch mit Exit 2 vor Proben
abgebrochen; internen Torch-Device-Index und wahrheitsgetreuen Limiter-Status
gezielt korrigieren/testen, AMD/ROCm nicht austauschen. Umsetzung separat
freigeben, unabhängig abnehmen/STOPP; weiterer A-Versuch nur mit neuem
Manifest/Go. [Befund](LEARN1_RESULTS.md). Jetzt nur Doku, kein H-/B-/C-Run.

## Vorheriger Verweis — 1. Januar 2027: H abgeschlossen, A-CORRECTED vorbereiten

Die beiden R-S-Lücken sind im geprüften synthetischen Umfang geschlossen.
Qwen liest **[CNN_LEARNING_READINESS_PLAN.md — A-CORRECTED-1–4](CNN_LEARNING_READINESS_PLAN.md)**,
Andreas `1588577328206839950`: konkretes Manifest/Pfade/Codeidentität/Caps
zur Freigabe vorlegen. Erst nach eigenem Go genau ein echter GPU-Input-Lauf,
unabhängige Auswertung/STOPP; B/C separat. [Stand](LEARN1_RESULTS.md). Dieser
Dokumentationsauftrag startet nichts; H und die Reparaturen nicht neu bauen.

## Vorheriger Verweis — 1. Januar 2027: H abgeschlossen, LEARN-1R-S zuerst

Qwen liest **R-S1–R-S3** in [LEARN1_REPAIR_PLAN.md](LEARN1_REPAIR_PLAN.md),
Andreas `1588554708812046458`: GPU-Report/Gate-Schema und vollständigen
Readback samt Übergabe-/Mutationstests reparieren, unabhängig prüfen und
stoppen. [Abnahme derzeit eingeschränkt](LEARN1_RESULTS.md); kein R1–R5-
Neubau und kein H-Neulauf. Nur Dokumentation beauftragt; Umsetzung sowie
echte A-/B-/C-Runs und Budgets separat bestätigen lassen.

## Vorheriger Verweis — 1. Januar 2027: H nicht wiederholen, zuerst LEARN-1R

**H ist abgeschlossen.** Der aktuelle Qwen-Einstieg ist das begrenzte
[LEARN-1R-Reparaturpaket](LEARN1_REPAIR_PLAN.md), Andreas
`1588533465958326396`, mit [neuem Review-Befund](LEARN1_RESULTS.md).
Vor B/C zuerst Bildproben-Coverage, wirksame GPU-Grenze, persistente finale
Supervisor-Evidenz und striktes A+B-Gate reparieren, unabhängig prüfen und
stoppen. Umsetzung/echte Runs benötigen eigene Freigaben; dieser Auftrag
ändert nur Dokumentation. Keine erneute H-Arbeit oder Nutzung seines Caps
als pauschale Genehmigung. Ältere Einstiege darunter sind historisch.

Stand: 30. Dezember 2026. Dokumentationsauftrag Andreas, Discord
`1587852519919329315`. **Neue Änderungen sind noch keine Umsetzung oder Run-Freigabe.**
Dieser Vertrag präzisiert H aus [SERIE1_PERFORMANCE_PLAN.md](SERIE1_PERFORMANCE_PLAN.md).
Ergebnisstand und erfolgreiche G-/Warm-Adapter-Nachweise:
[PERF1_RESULTS.md](PERF1_RESULTS.md), insbesondere G-S2 und G-S3.

## Abschlussstand — 31. Dezember 2026: H bestanden, weiter mit LEARN-1

`perf1h-hm4run6144/perf1h_ab.json`: completed/Exit 0, H-Abnahme und Diagnose
bestanden, primäre warme Epoche 149,63 s Legacy versus 23,42 s Array,
Parität exakt bei Toleranz 0.0, Reload-/GPU-Belege vorhanden. Der RSS-Cap
6144 MiB galt für diesen ausdrücklich freigegebenen Versuch, nicht pauschal
für weitere Forschungsjobs. Originalbefunde: [PERF1_RESULTS.md](PERF1_RESULTS.md).

**Die Abschnitte darunter sind historische Implementierungs-/Messverträge,
keine erneuten offenen Qwen-Aufträge.** Neuer Einstieg nach Andreas' Auftrag
`1588154025273204861`: [LEARN-1](CNN_LEARNING_READINESS_PLAN.md), Lernfähigkeit
vor EMA-Ablation prüfen. H nicht wiederholen; keine Modellgüte aus Parität ableiten.

## H-M4 — Vorheriger Qwen-Auftrag: instrumentierter Speicherdiagnoseversuch

Nachtrag Andreas, Discord `1587975659836411927`, 30. Dezember 2026.
**Dieser Abschnitt hatte damals Vorrang. H-M1–M3 und H-MR1–MR3 sind implementiert;
nicht erneut bauen.** Die nächste Arbeit ist Messung und Auswertung, kein
weiteres vorsorgliches Optimierungs-/Refactor-Paket. Dieser Dokumentationsauftrag
ist **keine Run-Freigabe**; zuerst das folgende konkrete Run-Manifest zur Freigabe
vorlegen, bei fehlender Freigabe dort stoppen.

### Verifizierter Ausgangspunkt

- [x] H-MR-Code gezielt geprüft; Hauptagent führte die 14 H-MR-Regressionstests
  selbst aus: **14 passed / 64 deselected, Exit 0, 47,22 s**. Reproduktion auf
  dem Hermes-Host aus dem Repo: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
  /home/hermes/workspace/.venvs/market-trader-ap3/bin/python -m pytest -q
  -p no:cacheprovider tests/test_perf1h_ab.py -k hmr` (als ein Shell-Befehl).
  Das ist der fokussierte Parent-Nachweis, nicht eine neue vollständige Suite.
- [x] Weitere H-/Supervisor-/G-Regressionsergebnisse sind in
  [PERF1_RESULTS.md](PERF1_RESULTS.md) §6/§7 dokumentiert. Implementierungsbasis:
  `39c2ab8`; der zum Review saubere HEAD `4efec87` enthält zusätzlich die Doku.
  Zielkopie vor Ausführung an diese getestete Codebasis binden, nicht still
  irgendeinen älteren Nobara-Checkout verwenden. Bei Abweichung vor dem Run
  stoppen und nötigen Transfer separat klären, kein Ziel-Checkout überschreiben.
- [ ] Echter instrumentierter H-M4-Nachweis: **offen**. Lokal zuletzt nur
  `perf1h-calibrate` und `perf1h-paired`, keine neue `memory.jsonl`-Spur.
  CPU-/synthetische Tests belegen keine reale RAM-/VRAM-Eignung und keinen
  Epochen-Speedup. Ein neuer tatsächlich vorhandener Bericht ist zunächst zu
  prüfen, bevor versehentlich ein weiterer Versuch gestartet wird.

### H-M4-A — Vorbereiten und genau einen Versuch freigeben lassen

- [ ] Auf dem bestehenden Nobara-GPU-Ziel Host, Code-/Dateihashes, Interpreter,
  Torch-/ROCm-Version und echtes GPU-Gerät erfassen; keine CPU-Ersatzmessung,
  keine Installation, kein Neustart/Shutdown und kein stiller Zielwechsel.
  Freien RAM, `/data`-Platz, konkurrierende Arbeit und cgroup-/Containergrenzen
  lesen. Bei unzureichendem Host-Spielraum oder anderem Jobkonflikt stoppen;
  weder fremde Prozesse beenden noch die 4096-MiB-Messgrenze erhöhen.
- [ ] Konkrete absolute Pfade aus den vorhandenen erfolgreichen G-S3-/H-
  Referenzen verifizieren: Source-Run `serie1-20261228T085004Z`, dessen
  vollständiger passender Legacy-Rendercache sowie der **korrigierte train-only-
  zscore**-Arraycache für `candles+ema50` (Arm-Verzeichnis, nicht Cache-Elternordner).
  Kein alter raw-EMA-Cache, Neubau, Nachladen oder stiller Fallback. Source,
  Referenzcaches und historische Ergebnisse vor/nach dem Versuch unverändert.
- [ ] Manifest mit diesen geprüften Pfaden, Zielhost/Interpreter/Codeidentität,
  **einem** neuen privaten Output-Verzeichnis und den folgenden fixen Parametern
  zur expliziten Run-Freigabe vorlegen. Modus `paired-epoch`, GPU `cuda` auch bei
  ROCm, warm gegen warm, `candles+ema50`, Seed 0, Batch 32, eine Epoche je Backend,
  kein Shuffle; 18496 Train-/6192 Validation-Zeilen und Toleranz 0.0 unverändert.
- [ ] Harte Gesamtgrenzen: **1800 s / 4096 MiB RSS / 4096 MiB eigener GPU-
  Speicher / 268435456 Bytes Output (256 MiB)**. Das bestehende Telemetrie-
  Teilbudget **8388608 Bytes (8 MiB)** zählt mit, nicht zusätzlich. Setup,
  interne Kalibrierung, beide Backends und Abschlussprüfungen innerhalb dieses
  einen Budgets; kein vorgeschalteter zusätzlicher Kalibrierlauf. Der interne
  Budget-/Warmcache-/GPU-Gate darf den Versuch regulär stoppen, nie umgehen.

### H-M4-B — Bestehenden Runner benutzen, keine neue Instrumentierung

Die folgenden Variablen müssen zuvor im freigegebenen Manifest mit **echten
Zielpfaden** belegt sein. Kein ausführbares Default auf diesem Hermes-Host und
keine Platzhalter als vermeintlich verifizierte Pfade ausgeben. CLI-Optionen sind
gegen `scripts/serie1_perf1h_ab.py` geprüft. **Erst nach separater Run-Freigabe:**

```sh
cd "${REPO_DIR:?verifiziertes Ziel-Checkout fehlt}" || exit 1
PYTHONPATH=src "${TRAINING_PYTHON:?verifizierter Zielinterpreter fehlt}" -u \
  scripts/serie1_perf1h_ab.py \
  --source-run "${SOURCE_RUN:?verifizierter Source-Run fehlt}" \
  --legacy-render-cache "${LEGACY_RENDER_CACHE:?verifizierter Warmcache fehlt}" \
  --array-cache-dir "${ARRAY_CACHE_DIR:?verifizierter zscore-Armcache fehlt}" \
  --output-dir "${OUTPUT_DIR:?neues privates Output-Verzeichnis fehlt}" \
  --mode paired-epoch --device cuda --cache-state warm \
  --arm candles+ema50 --seed 0 --batch-size 32 --epochs 1 \
  --min-history 50 --expected-train-rows 18496 \
  --expected-validation-rows 6192 \
  --max-wall-seconds 1800 --max-rss-mib 4096 --max-vram-mib 4096 \
  --max-output-bytes 268435456
```

- [ ] Supervised Haupt-CLI starten, **nie** das interne `--_execute` direkt.
  Bestehende Pflichttelemetrie/Fail-closed-/Kill-Priorität aktiv lassen. Bei
  SSH-Ausführung Verbindungslaufzeit berücksichtigen und den genehmigten Job
  kontrolliert im Hintergrund mit erfasstem eigenen PID/Exitcode und begrenztem
  Log sichern; ein Transport-Timeout ist kein gemessener Job-Abbruchgrund.
- [ ] Genau ein Versuch, keine Auto-Retries, weiteren Seeds/Epochen oder
  Cache-Reparaturen. Nach Jobende echten CLI-/Child-Status, Prozessbeendigung
  und begrenztes Sampler-Cleanup prüfen. Teil-Evidenz auch bei Cap-Kill bewahren.

### H-M4-C — Tatsächliche Speicheranteile und Evidenzqualität auswerten

- [ ] `perf1h_ab.json`, `progress.json`, `memory.jsonl`, vorhandene GPU-Belege,
  Logs, Manifest/Codeidentität und echte Exitcodes privat sichern. Dateigrößen
  einschließlich Telemetrie/Logs gegen das Output-Budget prüfen; keine fremden
  oder historischen Ergebnisdateien überschreiben, keinen Erfolg nachträglich
  in den versiegelten Runner-Bericht hineineditieren.
- [ ] Phasenchronologie rekonstruieren: Setup/Cache-/Normalisierungsaufbau,
  interne Kalibrierung, Legacy-/Array-Training, Validation und Abschluss/Reload,
  jeweils nur soweit wirklich erreicht. Beobachtete RSS/Peak-RSS, Anon/File/
  Shmem, optional PSS, Host-MemAvailable und eigenen GPU-Speicher zuordnen.
  Peakwerte verschiedener Zeitpunkte nicht zu einer fiktiven Summe addieren.
- [ ] Bei Cap-Abbruch Cap, beobachteten Wert, Zeit, letzte Phase/Backend und
  **Alter/Abstand des letzten Speichersamples** berichten. Nicht behaupten,
  Anon/File sei exakt zum Killzeitpunkt gemessen worden, wenn die letzte
  Messung älter ist. Fehlende Werte `unavailable`, nicht Null; Erfassungslücken
  oder Telemetriefehler ausdrücklich von einem normalen Cap-Abbruch trennen.
- [ ] Die Bild-Memmap von rund 2,54 GiB ist eine zu prüfende Residency-Hypothese.
  File-Anstieg belegt keinen Leak; Anon-Anstieg allein ebenso wenig. Aus den
  erreichten Phasen keine sichere Peakgrenze für den noch nicht gelaufenen Rest
  extrapolieren. Instrumentierte Zeiten als solche kennzeichnen; Projektionen
  bleiben Projektionen, keine gemessenen vollständigen Epochen.

### H-M4-D — Entscheidung und verpflichtender Stopppunkt

- [ ] **Verwertbarer Cap-Abbruch:** Diagnosebefund separat vom fehlgeschlagenen
  H-Job melden. Der Versuch kann Erkenntnisse liefern, obwohl `aborted`/
  Nichtnull-Exit/`h_acceptance_passed=false` korrekt bleiben. Aussagekraft anhand
  echter Phasen-/Speicherdaten benennen, nicht jedes Abbruchartefakt automatisch
  zur vollständigen Diagnose erklären.
- [ ] Bei überwiegend file-backed Residency und realem Host-Spielraum einen
  konkreten begründeten Cap-Vorschlag zur Entscheidung vorlegen; **nicht selbst
  erhöhen**. Bei belegtem vermeidbarem Anon-Wachstum einen kleinen separaten
  Ursachen-/Fixauftrag vorschlagen; kein pauschaler Refactor, Reclaim-/Flush-Trick
  oder anderer Trainingsvertrag. Bei schlechter Evidenz zunächst genaue Lücke
  melden; auch ein Diagnose-Rerun braucht Freigabe.
- [ ] **Falls der Versuch vollständig durchläuft:** H nur anerkennen, wenn der
  vorhandene Runner tatsächlich sämtliche H-Gates inklusive finaler exakter
  Parität, Reload, GPU- und Pflichtdiagnosebelegen besteht. Dann diesen Lauf
  verwenden, keinen automatisch redundanten zweiten H-Lauf starten. Ein einzelnes
  gültiges Paar liefert einen instrumentierten Einzelvergleich, keine Streuung
  oder automatisch produktionsreife Speedup-Zusage.
- [ ] Datierter Nachtrag in `PERF1_RESULTS.md` mit privaten Artefaktpfaden,
  Messung versus Hypothese, Exitcodes, offenen Punkten und Entscheidungsvorschlag;
  Roadmap-Status nur anhand der tatsächlich erreichten Gates aktualisieren.
  Hauptagent prüft Originalartefakte unabhängig. **Danach stoppen**: weiterer
  Run, Cap-/Codeänderung, Commit/Push, Deployment oder Shutdown nur separat.

## H-MR — Erledigtes Reparaturpaket vor H-M4 (historischer Vertrag)

Nachtrag Andreas, Discord `1587945357042778143`, 30. Dezember 2026. **Dieser
Abschnitt war der damalige Einstieg. H-M1–M3 sind implementiert; nicht die ganze Telemetrie
erneut bauen.** Die neuen dokumentierten Resultate sind bislang CPU-/synthetische
Tests der Instrumentierung. Ein neuer realer instrumentierter H-M4-Bericht mit
`memory.jsonl` und `progress.json` liegt im geprüften lokalen Stand noch nicht
vor. Daraus keine neue Speicherursache, Cap-Eignung oder H-Abnahme ableiten.

### Befund und eng begrenzter Scope

1. `MemoryTelemetrySampler.pre_kill` wartet auf denselben Lock wie die
   Diagnosereads/-writes und führt selbst synchrone I/O aus. `supervise` ruft
   den Hook **vor** `os.killpg` auf. Ein einfacher stdlib-Lock-Test bestätigte
   die Verzögerung; „best effort“ in einem Kommentar verhindert diese nicht.
2. Schreib-/Teilbudgetfehler stoppen bislang nur Sampler/Journal. Der CLI kann
   schon bei fehlgeschlagenem Sampler-Start mit Warnung weiterlaufen. Die harten
   Caps bleiben aktiv, aber der beauftragte Pflicht-Diagnosenachweis geht verloren.
   Das ist kein fail-closed **Diagnoselauf**, auch wenn der Sampler selbst stoppt.

Scope: `src/market_trader/perf1h_ab.py`, `scripts/serie1_perf1h_ab.py`,
`src/market_trader/performance_probe.py` nur für den nötigen opt-in Supervisor-
Vertrag sowie zugehörige H-/Supervisor-Tests. Trainer, Daten, Konversion,
Normalisierung, Reihenfolge, Toleranz 0.0 und Ressourcen-Caps nicht ändern.

### H-MR1 — Kill-Priorität statt blockierendem Vorab-Snapshot

- [ ] Im H-Pflichtdiagnosepfad darf zwischen festgestellter Wall-/RSS-Verletzung
  und SIGKILL des **eigenen erfassten Child-Prozessverbands** kein Diagnose-
  Callback, Sampler-Lock, Thread-Join, `/proc`-/smaps-Read, Flush oder fsync liegen.
  Kill hat Vorrang; insbesondere den bisherigen `pre_kill`-Snapshot hier nicht
  synchron vor dem Kill ausführen. Bestehende Enforcement-Pollfrequenz erhalten.
- [ ] Bericht aus dem zuletzt bereits gesicherten Fortschritt und Speicher-
  Snapshot ergänzen. Nach dem Kill darf dessen Alter/Sequenz und der aktuelle
  Cap-Grund protokolliert werden; keine frische Prozessmessung behaupten, wenn
  das Kind schon tot oder die Erfassung blockiert ist. Letzte Peak-Phase bleibt
  gegebenenfalls nur ein Beobachtungsintervall, kein bewiesener Verursacher.
- [ ] Cleanup/Report-Finalisierung ebenfalls begrenzen: kein unbeschränktes
  Warten auf denselben I/O-Lock nach abgelaufenem Join-Timeout. Letzte persistierte
  Teil-Evidenz erhalten, Erfassungslücke/gestörtes Cleanup ehrlich melden und
  keine neuen Hintergrundjobs erzeugen. Harte Cap-Ursache nicht durch einen
  nachfolgenden Diagnosefehler überschreiben.

### H-MR2 — Pflichttelemetrie auf Jobebene fail-closed durchsetzen

- [ ] Für H-Diagnose Telemetrie als Pflicht konfigurieren, nicht best-effort
  Warnung: fehlgeschlagene Sampler-/Staging-Initialisierung → Nichtnull-Exit,
  **kein Child-Start**. Fehler bei späterer PID-Bindung oder unerwartetem Sampler-
  Stopp/Schreib-/8-MiB-Teilbudgetfehler → den eigenen laufenden Job abbrechen;
  keine unbemerkte Fortsetzung bis zur fertigen Epoche.
- [ ] Minimaler opt-in Vertrag für den gemeinsamen Supervisor: geplantes
  `observer_required=False` als verhaltensneutraler Default; H setzt `True`.
  Der H-Beobachter liefert per `poll_failure()` einen **nichtblockierenden,
  rein speicherbasierten** fatalen Fehlerstatus (`None` oder Grund). In jedem
  vorhandenen Supervisor-Tick nach den harten Cap-Prüfungen prüfen; bei Fehler
  nur eigenes Kind stoppen, Grund sichern, keine Auto-Retries. `poll_failure`
  darf weder I/O ausführen noch auf den Sampler-I/O-Lock warten. Ohne Observer/
  ohne Pflichtmodus bleiben bisherige Nutzer und Rückgabeverträge unverändert.
- [ ] ProgressJournal-Fehler im Child dürfen nicht bei ignoriertem `False`
  enden: der H-Aufrufer/komponierte Observer muss einen dokumentierten Fehler
  auslösen und abbrechen. Rückwärtskompatibilität außerhalb dieses H-Pflichtpfads
  bewahren. Bereits erhaltene Records und Marker nicht löschen/überschreiben.
- [ ] Pflichtumfang von optionaler Zusatzdiagnose trennen: nicht vorhandenes
  `smaps_rollup` bzw. optionale PSS-Felder bleiben `unavailable`, kein künstlicher
  Fatalfehler. Normaler Child-Exit/PID-Verlust **nach** Ende ist kein Telemetrie-
  Defekt. Pflichtmarker/-Grundwerte an dokumentierten Initialisierungs-/Phasen-
  Punkten prüfen; fehlender Marker während des legitimen Python-Bootstraps ist
  nicht automatisch ein Schreibfehler. Echte Erfassungsausfälle dennoch sichtbar.
- [ ] Nach Child-Exit und nach Telemetrie-Finalisierung Pflichtdiagnose erneut
  prüfen, bevor Job-/H-Erfolg endgültig versiegelt oder CLI-Exit 0 zurückgegeben
  wird. Child-Exit 0 allein genügt nicht: ein erst am Ende erkannter Schreib-/
  Teilbudget-/Finalisierungsfehler darf keinen grünen H-Bericht zurücklassen.
  Bestehende Teilrecords/GPU-Belege bewahren und Diagnosefehler separat ergänzen.
- [ ] Bei Pflichtdiagnosefehlern `failed`/`aborted` mit stabilem Nichtnull-Exit,
  `diagnosis_complete=false` und `h_acceptance_passed=false` sichern. Bei zugleich
  eingetretener Cap-Verletzung bleibt der Cap der primäre Abbruchgrund;
  Telemetriefehler zusätzlich ausweisen. Ein allein erfolgreiches Training macht
  den Auftrag nicht erfolgreich, wenn seine verpflichtende Diagnose fehlt.

### H-MR3 — Supervisor-/Job-Regression statt nur Sampler-Unit-Tests

- [ ] RED-Reproduktion mit absichtlich gehaltenem Sampler-I/O-Lock bzw.
  blockierter smaps-/fsync-Fixture: eigener Test-Child muss nach Cap-Verletzung
  **vor Freigabe der Blockade** beendet werden. Test per Events/Handshakes mit
  begrenztem Timeout, ohne echten GPU-Lauf oder riesige Speicherallokation.
- [ ] Fehler schon beim Telemetrie-Start → null gestartete Mess-Children.
  Laufender Sampler mit Write-/Teilbudgetfehler → eigener Child gestoppt,
  Nichtnull-Exit und Teilbericht; keine fortgesetzten Trainings-/Validierungs-
  Schritte bis zum erfolgreichen H-Siegel. Journal-Schreibfehler separat injizieren.
- [ ] Einen Job mit ansonsten erfolgreichen Trainings-/Paritäts-/GPU-Stubs,
  aber fehlender Pflichtdiagnose testen: keine Erfolgsversiegelung. Ein Test,
  der nur `sampler.active == False` prüft, reicht ausdrücklich nicht aus.
- [ ] Positivfälle: gesunde Telemetrie lässt den Job regulär fertig werden;
  optionale smaps-Felder fehlen ohne falschen Abbruch. Bestehender
  `observer=None`-/Nichtpflichtpfad, normale Child-Exits, Cap-Priorität und
  vorhandene H0-/H-/G-/Warm-Adapter-Tests bleiben korrekt. Eigene Children
  zuverlässig aufräumen, letzte Teil-Evidenz erhalten, kein fremder Prozesskill.

### H-MR4 — Abnahme und Übergabe an die echte Speicherdiagnose

- [ ] Parent reviewt die begrenzten Änderungen und führt fokussierte sowie
  relevante Bestandstests unabhängig mit echten Exitcodes aus. Graphify nach
  Codeänderungen aktualisieren; synthetische Tests nicht als realen GPU-/RAM-
  Befund oder abgeschlossenen H-M4-Lauf ausgeben.
- [ ] Erst danach den bisherigen H-M4-Diagnoseumfang mit expliziter Run-Freigabe
  ausführen. Caps unverändert: 1800 s / 4096 MiB RSS / 4096 MiB eigener GPU-
  Speicher / 256 MiB Output, Telemetrie-Teilbudget 8 MiB eingeschlossen. Kein
  automatischer 6144-MiB-Cap, kein spekulativer Retention-/Renderer-Refactor.
- [ ] Ergebnis mit `progress.json`, `memory.jsonl`, Jobstatus und Cap-/Phase-
  Zuordnung privat sichern und in `PERF1_RESULTS.md` datiert verlinken. Erst die
  echten Anon/File-/Verlaufsdaten begründen eine Cap- oder Speicherfix-Entscheidung.

**Historischer Stopppunkt (inzwischen geprüft):** H-MR1–M3 implementieren/testen, unabhängig prüfen; reale Diagnose
separat beauftragen. Dieser Roadmap-Auftrag selbst startet weder Implementierung
noch Run, Installation, Commit/Push, Deployment oder Shutdown.

## H-M — Bisherige Qwen-Todos nach dem RSS-Abbruch

Nachtrag Andreas, Discord `1587900939501838377`, 30. Dezember 2026.
**Aktueller Einstieg ist das neue H-M4-Paket oben. H0 nicht erneut reparieren.**
Der reale `paired-epoch`-Versuch wurde vom Supervisor wegen RSS 4216,6 MiB über
dem Cap 4096 MiB beendet (SIGKILL, Exit −9). Original privat:
`var/market-trader/experiments/perf1h-paired/perf1h_ab.json`. Phasen/Backend am
Peak sind unbekannt; es gibt keine H-Abnahme, Epochenzeiten oder Speedup daraus.
Die rund 3 % beobachtete Überschreitung belegen nicht, dass der Restlauf mit
3 % mehr Speicher auskäme. Fehlende GPU-Belege nach dem Kill sind kein neuer
Nachweisfehler. Alle alten Berichte und Quell-/Referenzcaches erhalten.

### H-M1 — Dauerhafte Phasenmarker und leichte Speichertelemetrie

Scope: `scripts/serie1_perf1h_ab.py`, `src/market_trader/perf1h_ab.py`,
`tests/test_perf1h_ab.py`. Gemeinsam genutzte Supervisor-Helfer in
`performance_probe.py` nur bei Bedarf durch eine optionale, für Bestandsnutzer
verhaltensneutrale Beobachtungsschnittstelle erweitern; dann deren Tests ergänzen.

- [ ] Im **eigenen neuen privaten Run-Verzeichnis** atomare Fortschrittsdatei
  `progress.json` führen: monotone Zeit/UTC, Sequenz, Child-PID/Prozessidentität,
  Modus, Backend, Phase und `started|completed|failed`. Vor/nach Setup, Stats-/
  Trust-Prüfung, Kalibrierung, jedem Backend-Start, Training, epochaler/finaler
  Validierung, Checkpoint/Reload und Export/Report aktualisieren. Nur tatsächlich
  erreichte Arbeit melden; keine Batchzahlen aus verstrichener Zeit erraten.
- [ ] Bestehenden `PhaseRecorder` **mit** Persistenz zusammensetzen, nicht durch
  einen reinen Logging-Observer ersetzen. Primäre Phasenmessung, RNG, Updates,
  Backend-Reihenfolge und Trainersemantik unverändert lassen. Keine vollständigen
  Tensoren/Modelle oder Rohdaten in Fortschrittsdateien schreiben.
- [ ] Im Supervisor den **erfassten eigenen Child-PID** beobachten, solange er
  lebt: jede Sekunde monotone Zeit, letzte beobachtete Fortschrittssequenz/Phase,
  `VmRSS`, `VmHWM`, `RssAnon`, `RssFile`, `RssShmem` aus `/proc/<pid>/status` und
  freien Host-RAM (`MemAvailable`) in `memory.jsonl` sichern. PID-Wiederverwendung
  ausschließen; keine Suche nach Prozessnamen, keine fremden Prozesse abfragen.
- [ ] Ergänzend alle fünf Sekunden `/proc/<pid>/smaps_rollup` auswerten, **wenn
  verfügbar und lesbar**: vorhandene RSS-/PSS-/Anonymous-/File-Anteile mit ihren
  tatsächlichen Feldnamen speichern. Fehlende Felder/Leserechte ausdrücklich als
  `unavailable` kennzeichnen, nicht 0 setzen oder anonymen Speicher aus einer
  unbegründeten RSS-Differenz ableiten. Keine Root-/Installationspflicht.
- [ ] RSS aktuell und Hochwasserstand getrennt benennen; die vorhandene harte
  Cap-Prüfung nicht auf PSS/Anonymous umstellen oder dateibasierte Seiten davon
  ausnehmen. Sampling ist Diagnose, kein Ersatz für die bestehende Enforcement-
  Frequenz; langsame Diagnosereads dürfen die Cap-Prüfung nicht blockieren.
  Beim Cap-Treffer letzte mögliche Momentaufnahme sichern, ohne die
  sofortige Beendigung des eigenen Child-Prozessverbands zu verzögern.
- [ ] Telemetrie während des Laufs flushen, damit SIGKILL des Kindes sie nicht
  vernichtet. Kleines festes Telemetrie-Teilbudget **8 MiB**, eingeschlossen im
  bestehenden Gesamtoutput-Cap 256 MiB. Bei Schreib-/Budgetfehlern sichtbar
  fail-closed stoppen, nicht unbegrenzt weiterloggen oder Output-Caps erhöhen.
  Keine systemweite Cache-Löschung, kein globaler Sampler/Dauerjob.

### H-M2 — Abbruchbericht erhält Teil-Evidenz statt sie zu ersetzen

- [ ] Supervisor-Abbruchbericht mit letztem dauerhaftem Fortschritt und
  Speicherverlauf/-maximum verbinden. Vorhandene kalibrierungs-/epochenbezogene
  Teilberichte nicht durch einen generischen leeren Bericht überschreiben.
- [ ] Bericht nennt primären Abbruchgrund, Cap, beobachteten Wert, Zeit und die
  **zuletzt beobachtete** Phase/Backend. Beobachtungsintervall und mögliche
  Verzögerung ausweisen; keine exakte Peak-Ursache behaupten, wenn nur das
  Intervall/der letzte Marker bekannt ist. Fehlende/defekte Marker als unbekannt.
- [ ] Bereits abgeschlossene Phasen getrennt von unbekannter Restarbeit melden.
  Nie nach externem Kill ein erfolgreiches H-Siegel oder nachträgliche fehlende
  GPU-/Paritätsbelege erfinden. `status=aborted`, Nichtnull-Exit und
  `h_acceptance_passed=false` beibehalten, bis der ganze H-Vertrag erfüllt ist.

### H-M3 — RED/GREEN-Tests vor realer Diagnose

- [ ] Kleine synthetische Child-Prozesse/Fixtures: SIGKILL bzw. simulierte RSS-
  Überschreitung nach einem Phasenmarker → persistierte Marker/Messzeilen und
  richtige Teilabbruchklassifikation bleiben erhalten; nur eigener Child gestoppt.
- [ ] Parserfälle: aktuelle vs. Peak-RSS, Anon/File/Shmem, fehlende/inkonsistente
  Felder, nicht lesbare oder verschwundene `/proc`-Dateien, PID-Wechsel. Fehlende
  Diagnosedaten niemals als gemessene Null ausgeben; bestehendes Cap bleibt aktiv.
- [ ] Fortschritt mitten im atomaren Update und Schreib-/Teilbudgetfehler dürfen
  weder vorhandene Teil-Evidenz zerstören noch einen Erfolg erzeugen. Sampler
  beendet sich mit dem Job, hinterlässt keinen Hintergrundprozess.
- [ ] Observer-Komposition bewahrt Trainings-/Validierungszeiten, Endzustände,
  Parität und Callback-Fehlerverhalten. Relevante H-/H0-/G-/Warm-Adapter-Tests
  unabhängig mit tatsächlichen Exitcodes ausführen; frozen Artefakte unverändert.
  CPU-/Mock-Tests nicht als bestandenen echten GPU-Speichernachweis bezeichnen.

### H-M4 — Belegter Speicherbefund, dann Cap-/Run-Entscheidung

- [ ] Nach Code-/Testreview einen **separat beauftragten** Diagnoseversuch mit
  vorab festgehaltenen Pfaden, Caps und eigenem Output-Verzeichnis ausführen.
  Zunächst gelten 1800 s / **4096 MiB RSS** / 4096 MiB eigener GPU-Speicher /
  256 MiB Gesamtoutput weiter. Ein höherer RSS-Cap braucht ausdrückliche Freigabe;
  insbesondere 6144 MiB ist keine automatisch genehmigte neue Standardeinstellung.
- [ ] Vor Ausführung freien RAM der Zielmaschine, konkurrierende Arbeit und
  gegebenenfalls wirksame Container-/cgroup-Grenzen prüfen. H-Setup und beide
  Backends innerhalb des Gesamtbudgets belassen; keine Auto-Retries, neuen
  Vollcache-Builds, zusätzlichen Seeds/Epochen oder fremden Jobabbrüche.
- [ ] Verlauf auswerten: Phase/Backend, aktuelle und maximale RSS, Anon/File/PSS
  soweit verfügbar, eigener GPU-Speicher und Host-Spielraum. Die Bild-Memmap
  enthält rechnerisch rund **2,54 GiB** Rohpixel; resident werdende Dateiseiten
  sind eine **zu prüfende Hypothese**, kein schon bewiesener Leak oder Beweis für
  unvermeidlichen Bedarf. Zusätzliche Modellzustände/Prognosen ebenso wenig ohne
  Messung als Ursache behaupten. Telemetrie-Overhead und Erfassungslücken benennen.
- [ ] Bei überwiegend dateibasierter Residency und ausreichend realem Headroom
  einen konkreten begründeten Cap zur Entscheidung vorlegen. Bei wachsendem
  anonymem Speicher zuerst Lebensdauer/Retention eingrenzen und einen kleinen
  separaten Fix nur bei belegtem vermeidbarem Wachstum vorschlagen; ein Anon-
  Anstieg allein beweist ebenfalls keinen Leak. **Kein** pauschaler Refactor, Flush/Reclaim-Trick
  oder erzwungenes Trimmen auf 4 GiB, nur um das Gate grün zu machen.
- [ ] Danach passenden H-Lauf ausdrücklich freigeben lassen. Mit Telemetrie
  gemessene Zeiten als instrumentiert kennzeichnen; Diagnose ersetzt weder beide
  vollständigen Epochen noch finale Parität/Reload. Alter Fehlschlag bleibt
  unverändert, neuer Befund als datierter Nachtrag in `PERF1_RESULTS.md`.

**Historischer Stopppunkt (Implementierung erledigt):** H-M1–M3 implementieren/testen und unabhängig prüfen;
reale Diagnose und Cap-Entscheidung danach gesondert beauftragen. Dieser Auftrag
ergänzt nur Todos, startet keinen Code, Run oder Git-Abschluss. Der ältere H0-
Abschnitt darunter dokumentiert den inzwischen erledigten Nachweisfix.

## H0 — Vorheriger Qwen-Auftrag: modusabhängigen GPU-Nachweis reparieren

Nachtrag Andreas, Discord `1587878664387821599`, 30. Dezember 2026. **Vorheriger
Auftrag; aktueller Einstieg ist H-M oben. H1–H4 nicht neu bauen.**
Der bisherige reale Versuch war ausschließlich `calibrate-only`, keine volle
Epoche: Bericht privat unter `var/market-trader/experiments/perf1h-calibrate/`.
Status `failed`, Exit 4, `h_acceptance_passed=false`; beide Epochen `not_started`.
Kalibrierung, Warm-Cache-Zugriffe und Budgetberechnung liegen dennoch als echte
Teilergebnisse vor. Historischen Bericht unverändert erhalten.

### H0.1 — Minimaler Nachweisfix, keine Umgehung

Scope: `src/market_trader/perf1h_ab.py` (insbesondere
`_collect_gpu_evidence_for_h`, Kalibrierung und Versiegelung),
`tests/test_perf1h_ab.py`; CLI nur bei tatsächlich erforderlicher Anpassung.
Trainer, Backend-Konversion, Lernrezept, Toleranz und harte Caps nicht ändern.

- Der aktuelle Sammler zählt nur Epochen-`phase_spans`. `calibrate-only` hat
  definitionsgemäß keine Epochen; seine realen Kalibrierungs-Spannen werden
  unterschlagen. Zusätzlich sind dort bislang keine ausgeführten Modell-/
  Tensor-Gerätezuordnungen im gesammelten Nachweis enthalten. Daher nicht nur
  einen Zähler hochsetzen, sondern die tatsächlich ausgeführte Arbeit belegen.
- Während der Kalibrierung pro Backend abgeschlossene GPU-Ereignis-Messspannen
  und Gerätezuordnungen des **ausgeführten** Modells und der **verwendeten**
  Tensoren erfassen, bevor die wegwerfbaren Kalibrierungszustände entsorgt werden.
  Bestehende echte Event-/Synchronisations- und Evidenzhelfer wiederverwenden.
  Warmup getrennt ausweisen; er ersetzt keine gemessenen Kalibrierungsschritte.
- GPU-Belege nach Phasen trennen: `calibration` und `paired_epoch` mit jeweils
  tatsächlichen Backend-/Operationszahlen, Geräten, Messmethode, Erfassungsstatus
  und Fehlerursache. Nicht ausgeführte Epochen als `not_started` kennzeichnen,
  nicht die Kalibrierung fälschlich als `collected_from_phase=paired_epoch`.
- `event_timed_operations` aus tatsächlich abgeschlossenen Messspannen ableiten,
  nicht aus den angeforderten Schrittzahlen oder einer Konstanten. Zähldefinition
  dokumentieren; ein Start-/Endeventpaar ist eine Messspanne. Nie Belege allein
  aus `cuda_available=true`, fremden historischen Reports, synthetischen Test-
  Blobs oder einem neu konstruierten unbenutzten Modell erzeugen.
- Teilnachweise auch bei frühem Fehler behalten. Ein generisches Sammelflag
  `collected=true` genügt nicht: vollständige modusspezifische Geräte-/Event-
  Belege validieren; fehlende oder inkonsistente Nachweise bleiben Nicht-Erfolg.

### H0.2 — Modusvertrag und Reihenfolge verbindlich prüfen

- `calibrate-only`: vollständige Kalibrierung und deren gültige echte GPU-
  Nachweise plus Budgetbericht erlauben `completed`/Exit 0. **Immer**
  `h_acceptance_passed=false`, beide Epochen `not_started`, kein gemessener
  Epochen-Speedup. Ein negatives Epochen-Budgetverdikt ist im Kalibrierbericht
  ein Ergebnis, keine H-Freigabe; tatsächliche Cap-/Messfehler bleiben Fehler.
- `paired-epoch`: zunächst Kalibrierungsbelege validieren, **dann** das
  Restbudgetgate prüfen, **erst danach** echte Epochen starten. Fehlende
  Kalibrierungsnachweise dürfen nicht durch den Verweis auf spätere Epochen
  umgangen werden. Vor Backend 2 bleibt das erneute Restbudgetgate bestehen.
- Beim Abschluss eines `paired-epoch`-Laufs zusätzlich die Belege der tatsächlich
  ausgeführten Epochen validieren. Ein guter Kalibrierungsnachweis ersetzt keine
  Epochen-/Paritäts-/Reload-Prüfung. Das bestehende H-Abschlussgate bleibt intakt.
- Kalibrierungszustände verwerfen und für die Epochen wie bisher identisch neu
  initialisieren. Keine neue Kalibrierungsschleife, kein automatisches Mehrbudget,
  kein zusätzlicher Seed/Arm und keine Lockerung von Toleranz 0.0.

### H0.3 — RED/GREEN-Regression und unabhängige Abnahme

Mindestens diese Fälle in `tests/test_perf1h_ab.py` ergänzen:

1. Reproduktion des Fehlers: gültige abgeschlossene Kalibrierung, keine
   Epochen-`phase_spans` → modusspezifisch erfolgreiche Kalibrierungsversiegelung,
   H bleibt false. Erfasste Phasen/Operationszahlen stimmen mit der Arbeit überein.
2. Kalibrierung ohne echte Eventbelege oder mit CPU-Modell/-Tensoren bei CUDA-
   Anforderung → Nichtnull-Exit; im Paired-Modus kein Epochenstart. Positive
   Counterwerte allein dürfen diesen Negativfall nicht grün machen.
3. Paired-Modus mit guten Kalibrierungsbelegen, aber fehlendem Backend-/Epochen-
   Nachweis, falscher Parität oder fehlgeschlagenem Reload → H nicht bestanden.
   Positiver vollständiger Paired-Pfad bleibt mit allen bisherigen Gates erreichbar.
4. Fehler nach nur einem Backend oder mitten in der Messung → vorhandene
   Records/Belege erhalten, fehlende Arbeit nicht erfunden, konsistente Exitcodes.
5. Budgetverweigerung und echte Wall-/RAM-/VRAM-/Output-Überschreitung bleiben
   fail-closed. Kalibrierung oder bloße Projektion kann niemals H-Abnahme werden.

Parent prüft Diff und führt fokussierte sowie relevante bestehende H-/G-/
Warm-Adapter-Tests unabhängig aus. CPU-/Mock-Tests ausdrücklich als solche
ausweisen; echten positiven GPU-Nachweis erst im separat beauftragten Run erhalten.
Graphify nach Codeänderungen aktualisieren. Kein bereits bestandener GPU-Paired-
Nachweis behaupten: dessen bisherige Nichtbetroffenheit ist nur Codebefund.

### H0.4 — Zeitprojektionen richtig benennen; nächster realer Lauf

Die bisher berichteten ca. **228 s Legacy / 28 s Array** sind konservative
Backend-Arbeitsprojektionen mit **drei** Validation-/Auswertungspässen: epochale
Validierung, zusätzliche finale Trainer-Validierung und Vorhersage-/Metrikpass.
Sie sind **keine** gemessenen primären Epochenzeiten. Die zugehörigen ca. 8× sind
kein gemessener Epochen-Speedup. Budgetposten/Reserve und primäre Epochenprojektion
(Training + genau eine epochale Validierung) im Bericht getrennt benennen.

Nach H0-Fix und Tests kann ein **ausdrücklich genehmigter** `paired-epoch`-Job
direkt den bestehenden Ablauf Kalibrierung → gültige Kalibrierungsbelege →
Budgetgate → beide echte Epochen durchlaufen. Eine zusätzliche separate
`calibrate-only`-Wiederholung ist nicht zwingend; sie bleibt als Diagnoseroute
möglich, aber nicht zusätzlich automatisch starten. Die vorhandenen H-Caps
(1800 s / 4096 MiB RSS / 4096 MiB eigener GPU-Speicher / 256 MiB Output) gelten
unverändert, falls genau dieser Umfang freigegeben wird. Jeder Fehler stoppt
vor bzw. innerhalb der betreffenden Phase; keine Auto-Retries.

Neues privates Ergebnis und datierten Nachtrag in `PERF1_RESULTS.md` sichern;
Kalibrierungsfehlschlag nicht rückwirkend umdeuten. Dieser Roadmap-Auftrag selbst
führt **keine** Codeänderung, reale Kalibrierung, Epoche oder Git-Veröffentlichung
aus. Die folgenden H1–H4-Regeln gelten weiter, soweit durch H0 nicht präzisiert.

## 1. Ziel, Voraussetzungen und klare Nicht-Ziele

Auf derselben freigegebenen Ziel-GPU die reale Warm-Trainings-/Validierungszeit
von Legacy und Array messen, unter identischer korrigierter train-only Z-Score-
Semantik. G und Warm-Referenz sind bereits erfolgreich geprüft; nicht erneut
implementieren. H ist kein Modellgüteexperiment, Sweep oder Auftrag zur weiteren
Optimierung. Historische Roh-EMA-Ergebnisse sind keine Paritätsreferenz.

Fix: `candles+ema50`, Seed 0, Batchgröße 32, kein Shuffle, identische bestehende
Architektur/Loss/Adam/Lernrate/Dtypes und Runtime-Einstellungen. Je Backend genau
**eine** vollständige Trainingsepoche mit epochaler Validierung, nacheinander in
fester Reihenfolge **Legacy → Array**, nicht parallel. Nur Development-Daten des
bekannten Source-Runs; keine neue Nutzung von 2025.

Quell-/Cache-Identitäten, numerische Semantik, vollständige eligible TRAIN-Stats,
Zeilenreihenfolge und Splits vor Ort prüfen. Bekannte Kohorte: 18.496 Train /
6.192 Validation; bei Batch 32: 578 Train- und 194 Validation-Batches, letzter
Validation-Batch 16 Zeilen. Laufzeit-Recount muss diese erwartete Kohorte bestätigen;
bei Abweichung stoppen, nicht still Umfang/Rezept anpassen.

## 2. H1 — echter Runner statt des alten Projektionshelfers

**Bereits implementierte H-Dateien** (für H0 gezielt ergänzen, nicht neu bauen):

- `scripts/serie1_perf1h_ab.py`: schmaler CLI-/Supervisor-Einstieg.
- `src/market_trader/perf1h_ab.py`: Preflight, Kalibrierung, Budgetentscheidung,
  tatsächliche A/B-Ausführung, Paritätsprüfung und privater Bericht.
- `tests/test_perf1h_ab.py`: die unten festgelegten Tests.

`scripts/serie1_whole_epoch_ab.py` bleibt historischer Projektionshelfer, **nicht**
der H-Runner. H führt den vorhandenen `fit_v2_model` wirklich einmal je Backend
und die vorhandene `v2_evaluate`-Abschlussauswertung aus. Kein zweiter Trainer,
keine Array-Zeit aus `Legacy minus Input plus Array` ableiten.

Vorhandene G-S-Mechanismen wiederverwenden: `WarmLegacyRenderCache`, unabhängige
Cache-Trust-Prüfung, Geräte-/GPU-Nachweise und harte Prozesslimits. Legacy strikt
read-only aus explizitem Rendercache, Array aus geprüftem normalisiertem Memmap.
Cache-Miss/falsche Semantik/Quelle → Fehler, kein Render-/Write-Fallback oder Build.

Für saubere Phasenmessung im bestehenden Trainer nötigenfalls einen optionalen
`phase_observer=None` ergänzen, durch dessen Abwesenheit der Bestandspfad
unverändert bleibt. Vorgesehener Callback-Vertrag:
`observer(phase, event, epoch_index)`, Event `start|end`; Phasen `train_epoch`,
`validation_epoch`, `checkpoint_restore`, `final_validation`. Nicht-epochale
Phasen erhalten `epoch_index=None`; Epochenindizes sind nullbasiert (in H nur 0).
Observer misst nur, verändert keine Gewichte,
RNG, Reihenfolge oder fachlichen Prüfungen; Callback-Fehler führen zum Abbruch.

Harness-Wallmessung: monotone Zeit mit GPU-Synchronisation an Phasengrenzen.
GPU-Events ergänzend getrennt ausweisen, nicht überlappende CPU-/GPU-Zeiten
aufsummieren oder pro Zeile neue Synchronisationen einbauen. Primäre Epochenzeit
ist Training plus genau die epochale Validierung. Die zusätzliche finale
Validierung des Trainers, Best-State-Restore, Vorhersageexport/Reload, Setup und
Report-I/O separat; gesamte Job-Wallzeit zusätzlich vollständig ausweisen.

CLI-Vertrag: Pflichtpfade `--source-run`, `--legacy-render-cache`,
`--array-cache-dir`, `--output-dir`; explizit `--device cuda --cache-state warm`.
Arm/Seed/Epochen/Batchgröße nur mit den oben fixierten Werten akzeptieren;
insbesondere kein stiller CPU-Fallback und keine zusätzlichen Epochen.
`--mode calibrate-only|paired-epoch` ist Pflicht, kein automatischer Start durch
Import oder fehlenden Modus. Budgetparameter siehe H2; keine unbeschränkten Defaults.

## 3. H2 — feste Kalibrierung und numerischer Budgetvorschlag

**Vorschlag für eine spätere ausdrückliche Ausführungsfreigabe:**

- `--max-wall-seconds 1800` für den ganzen Job einschließlich Setup/Kalibrierung,
  beider Backend-Läufe, Abschlussprüfungen und Berichtsicherung.
- `--max-rss-mib 4096`, `--max-vram-mib 4096`, `--max-output-mib 256`.
- Einmaliger Job, keine Auto-Retries, keine parallelen Volljobs. GPU-Cap bezieht
  sich auf den eigenen Torch-Allocator; Allocated/Reserved und freie Ressourcen
  getrennt berichten. Fremde Arbeit nicht beenden und keine Maschine abschalten.

Dies ist ein **neuer H-Budgetvorschlag**, keine stillschweigende Erhöhung des
früheren G-Limits und noch keine Zusage, dass er reicht. Vor Start tatsächliche
freie Ressourcen prüfen; bei unzureichendem Spielraum ablehnen. Andere Caps
brauchen explizite Entscheidung. Harte Supervisor-Grenzen gelten von Beginn an.

### Kalibrierungsablauf, für beide Modi gleich

1. Setup/Identitäten/Stats/Cache-Prüfung getrennt messen. Kein Vollkohorten-
   Vorwärm- oder Neurender-Pass. Anwendungs-Warmcache heißt nicht nachgewiesen
   warmer Betriebssystem-Cache; Zustand und Messreihenfolge offenlegen.
2. Je Backend ein ungemessener Trainings-Warmup auf wegwerfbarer Modell-/Optimizer-
   Kopie; zählt trotzdem zu Jobbudget und realen Ausführungszahlen.
3. Je Backend **vier gemessene warme Trainingsschritte** auf wegwerfbaren Modellen.
   Auswahl: vier gleichmäßig verteilte vollständige Train-Batchpositionen aus
   der kanonischen Batchliste, Randpositionen eingeschlossen, ganzzahlig abgerundet;
   konkrete Zeilen-/Batch-IDs vor der Ausführung speichern. Dieselbe Auswahl für
   beide Backends. Keine Behauptung, dies sei eine gemessene volle Epoche.
4. Je Backend zwei gemessene kurze Validierungsbatches: erster vollständiger und
   letzter tatsächlicher Teilbatch der kanonischen Validation-Liste (hier 32/16).
   Gleiche Reihenfolge und Sample-IDs; `no_grad`, keine Optimizer-Updates.
5. Warmup und Kalibrierung vollständig verwerfen. Für jeden eigentlichen
   Epochenlauf **dasselbe gespeicherte Initialmodell**, frischen Adam und denselben
   CPU-/GPU-RNG-Zustand herstellen. Initialgewichte per Digest/Gleichheit prüfen;
   Kalibrierungs- oder Legacy-Updates dürfen nicht in den Array-Lauf gelangen.

### Budgetgate vor den vollen Epochen

Pro Backend konservativ mit dem maximalen gemessenen warmen Train-Schritt und
dem maximalen gemessenen Validation-Batch rechnen; tatsächliche vollständige
Batchzahlen verwenden, den Teilbatch dabei konservativ wie einen vollen zählen.
Für die bestehende zusätzliche finale Trainer-Validierung UND den nachfolgenden
Vorhersage-/Metrikdurchlauf jeweils einen weiteren Validation-Pass budgetieren.
Wenn der tatsächliche Pfad mehr Auswertungen vorsieht, diese explizit mitzählen.

Restkosten über **beide** Backends addieren, plus Sicherheitsreserve **50 %**
auf die projizierte Restarbeit und feste **60 Sekunden** für Checkpoint-/Reload-/
Export-/Reportabschluss. Bereits verstrichene Gesamtzeit einschließlich Setup
und Kalibrierung nur einmal vom harten Walllimit abziehen. Keine fehlenden oder
nichtendlichen Zeiten als Nullkosten/Go einsetzen. Vor dem zweiten Backend mit
der tatsächlichen Restzeit erneut prüfen; dann nur dessen Restumfang budgetieren.

- Passt die Restarbeit samt Reserve nicht: `aborted`/Nichtnull-Exit, kein Start
  der vollen Epoche bzw. des zweiten Laufs, keine automatischen Mehrbudgets.
- `calibrate-only`: nach vollständigem Kalibrierungs-/Budgetbericht stoppen,
  `completed` bedeutet nur Kalibrierung, niemals H-Abnahme.
- `paired-epoch`: nur mit vorab ausdrücklich genehmigtem Gesamtumfang und Caps
  automatisch in die Epochenphase übergehen, wenn das Gate passt. Separate
  nachträgliche Run-Freigabe durch den Agenten ist kein Ersatz für diese Zustimmung.

Gate-Zahlen, Annahmen, Verbrauch, Reserve und Entscheidung vor einem Fehler
persistieren. Alle Projektionen getrennt von tatsächlichen Epochenzeiten halten.

## 4. H3 — Bericht, Vergleich und eindeutiges Abschlussgate

Bestehendes H-Format: `market-trader.serie1-perf1h-ab.v1`, private Datei
`perf1h_ab.json` in einem neuen Output-Verzeichnis, keine historischen Updates.
Bericht enthält Modus/abgeschlossene Phasen, `h_acceptance_passed`, Status/Exitcode,
Code-/Quell-/Cache-/Semantikidentitäten, vollständige Stats, Gerät/Runtime/RNG-/
Thread-Einstellungen, Caps, Kalibrierung, Budgetgates, Cache-Hits/-Misses/-Writes/
Renders, tatsächlich ausgeführte Zeilen/Batches, Phasenzeiten, Speicher/GPU-Belege
und Paritätsresultate. Auch bei Abbruch bereits ausgeführte Arbeit erhalten.

Initial- und beide finale Modellzustände, train-only Vorverarbeitung sowie
zeitpunktgeordnete finale Validation-Prognosen mit rohen Zielwerten und Prüfsummen
privat sichern. Bestehende sichere Speicher-/Ladeverfahren nutzen, keine
beliebigen Python-Objekte deserialisieren. Reload des finalen Zustands mit den
persistierten TRAIN-Stats auf den beiden oben festgelegten Kalibrierungs-
Validation-Batches prüfen und Fehler
berichten. Keine neue Modellrechnung mit fremden/neu gefitteten Validation-Stats.

**Vorab fixer Paritätsvertrag:** exakte Initialgewichte/Inputs/rohe Ziele;
finale Modellgewichte und zeitpunktgeordnete Prognosen beider Pfade bit-identisch;
Auswahl-MSE und rohe-Ziel-MSE jeweils mit derselben Definition/Reduktionsreihenfolge
backendübergreifend exakt gleich. Die beiden unterschiedlichen MSE-Definitionen
nicht miteinander verwechseln. Toleranz bleibt **0.0**, keine automatische
Lockerung nach einem Fehlschlag. Maximalfehler je Parameter/Prognose/Metrik und
betroffene IDs auch bei Fehler speichern; dann stoppen und separat beurteilen.

**H bestanden** nur bei `paired-epoch`, beiden tatsächlich vollständig gemessenen
Train-/Validierungsepochen, kompletter Abschlussauswertung/Reload, positivem
Paritätsvertrag, echten GPU-Belegen, unveränderten Quellen/Referenzcaches und
eingehaltenen Caps: `completed`, Exit 0, `h_acceptance_passed=true`.
Teilabbruch/übersprungenes Backend/Kalibrierung allein ist keine H-Abnahme.

Speedup aus den beiden gemessenen primären Epochen-Wallzeiten berichten; zusätzlich
Setup- und Gesamtjobkosten ausweisen. `array_faster_observed` getrennt vom technischen
Abschluss: auch ein ausbleibender Gewinn ist ein gültiges Messergebnis, nicht
Anlass für geschönte Werte/Auto-Retries. Ein A/B-Paar liefert keine abgesicherte
Streuung oder Aussage zur Modellgüte. Keine Folge-Serie daraus automatisch starten.

## 5. H4 — Testauftrag und Qwen-Stopppunkte

Vor Produktionsänderungen RED-Tests auf winzigen synthetischen Fixtures:

- Beide Backends werden über den bestehenden Trainer wirklich trainiert; ein
  projizierter/übersprungener Array-Lauf kann H niemals bestehen. Exakt eine
  Epoche je Backend, keine Kalibrierungsupdates im Mess-Initialzustand.
- Warm-Vertrag: Cache-Miss, falsche Quelle/Semantik und doppelte Normalisierung
  scheitern ohne Render-/Write-Fallback; keine Vollcache-Erzeugung im Import.
- Phasen-Observer ohne Callback unverändert; echte epochale Validierung von
  finalen Zusatzpasses trennen; monotone GPU-synchronisierte Wallzeit nachweisen.
- Budgetgate: Setup nur einmal abgezogen; beide Backend-Restkosten, zusätzliche
  Auswertungen, 50-%-Reserve/60-s-Abschluss zählen. Zu wenig Restbudget verhindert
  Laufstart, Supervisor stoppt tatsächliche Überschreitung weiter fail-closed.
- Beide Modi unterscheiden: erfolgreicher Kalibrierbericht ist keine H-Abnahme;
  fehlende GPU/Teilabbruch/fehlende Prognosen/Reloadfehler bleiben Nicht-Erfolg.
- Bewusst veränderte Gewichte, einzelne Prognose/Zielwerte und falsche Reihenfolge
  lösen den fixen Paritätsvertrag aus; Teilberichte/GPU-Belege bleiben erhalten.
- Relevante G-/Warm-Adapter-/Backend-/Normalisierungs-Bestandstests grün; frozen
  v1/Serie-1-Dateien unverändert. CPU-/Mock-Tests nicht als GPU-Abnahme ausgeben.

Qwen implementiert H1–H4 begrenzt, Parent prüft Code und führt Tests unabhängig
mit tatsächlichen Exitcodes aus. Graphify nach Codeänderungen aktualisieren.
Dann anhalten: reale Kalibrierung oder `paired-epoch` braucht ausdrückliche
Freigabe der angegebenen Pfade, Zielhardware, Modi und numerischen Caps.

Dieser Dokumentationsauftrag führt weder Implementierung noch Messungen aus.
Keine Installationen, Commits/Pushes, Deployments, Dauerjobs oder Shutdowns;
keine neuen Seeds/Arme/Epochen und keine historischen Artefakte überschreiben.
