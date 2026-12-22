# AP9.4 – Ergebnisvergleich im privaten Workflow

## Vorrangiger Abschlussstand — 22. Dezember 2026

Der reparierte Referenz-/Variantenvergleich ist frisch lokal technisch geprüft:
**Core2679/61 Skips, Control3205/26 Skips**, jeweils148 bestandene Subtests,
Exit0, keine Fehler, alle Pflichtmodule ungeskippt. Die optionalen Web-/Trainings-
und NumPy-Skips sind keine Trainingsabnahme. Vollständige299 Quell-/Testeingaben
und14 private/externe Prüfhelfer blieben während der seriellen Gesamtgates identisch.
Unabhängiges Codex-Quell-/Gatereview `review-v3.json` ohne offene Befunde.

Frisches privates Offline-Wheel, Quelle und Installation stimmen in77 Appdateien
überein. Der tatsächliche installierte Browser bei1440/390/320 prüft Kennzahlen,
Monatswerte/Beispiele und gemeinsame SVG-Achsen gegen echte synthetische
HTTP-Projektionen; Auswahl, Joblinks, Reload/Fehlerrückkehr, Warnungen und
fehlendes Feld gegenüber explizitem JSON-null ebenfalls. Mobile Tabellen/Kurven
scrollen bewusst lokal.19 Screenshots sind erhalten. Owner/Bridge binden vor und
nach der Ausführung reale Paket-/Installationsbytes, gesamten Quellstand,
Modulursprung und frische Ausführungs-ID; Node bindet die gelesenen Readybytes.
Kein bloßes Wiederverwenden älterer Browserbelege; Negativtests verwerfen sie.

Private Nachweise: `acceptance/ap94-final-20261222T112727Z/`. Wirksamer Abschluss
erfordert positives `closure-review.json` plus nachfolgendes `closure.json` mit
separater Prüfung der fünf reinen Dokumentationsänderungen und Liveintegrität.
Viewer/17 Berichte unverändert, Fixture beendet, Port8087 geschlossen.
Kein echter Forschungsfit, Deploy, Commit/Push oder persönliche Geräte-/VPN-Abnahme.

**Alle folgenden älteren Sperr-/Grünbilanzen sind datierte historische Stände;
die neue Bilanz und ihre erforderlichen Abschlussreceipts haben Vorrang.**

---

**Abschluss gesperrt (22. Dezember,07:08 UTC):** Vier zusätzliche Produktbefunde
und der `//`-Pfadrandfall sind korrigiert; jüngstes unabhängiges Review ohne offene
Produkt-/Sicherheitsbefunde, aber FAIL wegen fehlender exakter Browserausführungs-
bindung an Wheel-/Anwendungsbytes im geplanten Abschlussgate (`AP94-C2-E1`).
Nach zwei Korrektur-/Reviewrunden automatische Reparatur gestoppt. Breiter Fokus
217 bestanden/2 HTTP409-Fehler bleibt FAIL; deren historische Ursache ist offen.
Letzte kanonische Pfadkontrollen8 bestanden. Neue Vollsuiten/Paket/Browser auf
aktuellen Produktbytes fehlen. Nachfolgende grüne Bilanz ist ausdrücklich historisch
für Vor-Reviewbytes und keine aktuelle Gesamtabnahme.

## Umfang und aktueller Status

AP9.4 ergänzt `GET /control/api/v1/jobs/{job_id}/result` um den überprüften
Referenz-/Variantenvergleich und die Ergebnisansicht auf `/control/jobs`.
Grundlage ist AP9.3-Fixcommit `dbb8ece`. Vertragsmatrix, Trainingsbudgets sowie
abgeschaltete Trainings-/Workerschalter bleiben unverändert.

**Lokal technisch geprüft, Abschlussstand 22. Dezember 2026:** Auf dem endgültigen
Anwendungs-/Testinventar sind beide seriellen Suiten am 21. Dezember erfolgreich
beendet: Core2647 bestanden/60 Skips und Control3162 bestanden/26 Skips,
je148 bestandene Subtests. Am 22. Dezember wurden diese gebundenen Originalnachweise
und die unveränderten Anwendungs-/Testbytes erneut geprüft, nicht die Vollsuiten
nochmals ausgeführt. Eine zusätzliche frische AP9.4-Auswahl bestand52 Fälle ohne Skips.
Unabhängige Quell-/Delta-Reviews ohne Blocker; offline installiertes Wheel mit77
bytegleichen Appdateien; tatsächlicher Browser-/HTTP→DOM/SVG-Abgleich bei1440/390/320.
Die Loopbackfixture ist beendet, keine echte VPN-/Geräte- oder persönliche Abnahme.
Abschlussdokumente sind separat vom getesteten Codeinventar gebunden.
Frühere fehlgeschlagene Vollversuche bleiben FAIL; Details in `AP94_DEFECT_FIX.md`.
Kein Fit, Deploy, Commit oder Push wird durch diese Phase automatisch freigegeben.

## Verifizierte Ableitung (RESULT-01)

1. Strikte Job-ID, dauerhafte Intent-/Jobbindung und begrenztes
   `read_job_metadata`. Unbekannt:404; wartend/laufend/unklar:409. Fehler-,
   Abbruch-, Timeout- und unterbrochene Läufe sind sichtbar, aber keine Kandidaten.
2. Zwei descriptor-relative Aufnahmen ausschließlich unter `JobControl.runs`.
   Keine HTTP-Eingabe wählt Registry, Pfad oder beliebige Runliste. Keine
   Admission-Sperre, Schreiboperation, Quell-CSV oder Ausführung im Ergebnisrequest.
3. Private Registry-/Runroots; no-follow-Verzeichnisse und reguläre Dateien des
   aktuellen Users, ohne Mehrfach-Hardlinks oder Gruppen-/Welt-Schreibrechte.
   Config-, Record-, Manifest-, Inventar- und Summarybindung werden geprüft.
   Stat-/Inventargrenzen greifen vor dem Hashen großer Artefaktinhalte.
4. Modelle/Reports werden gestreamt gehasht, nicht als Displaydaten behalten.
   Summary, Backtest, Trainingshistorie und begrenzte Vorhersagen werden aus
   aufgenommenen Bytes gelesen. Die Elternkopie muss weiterhin den im Speicher
   genehmigten Config-/Manifestpins entsprechen; die Originalregistry wird nicht
   gelesen oder verändert. Variantenconfig und Eltern-ID müssen zum Job passen.
5. Reine Vergleichslogik über `experiment_registry._compare_verified_records`.
   Der bisherige `compare_runs`-Einstieg liest wie zuvor und delegiert daran.
   `WorkbenchData._verified_projection` verwendet optional einen keyword-only
   `read_json`-Callback über aufgenommene Objekte; ohne Callback bleibt das bisherige
   Readerverhalten erhalten. Keine globale Reader-Manipulation, kein Cross-Request-Cache.
6. Beide Aufnahmen werden nach der Berechnung auf FD-/Verzeichniseintragsidentität
   erneut geprüft. Alle Reader-FDs schließen auch bei Fehlern. Keine Mischung
   getrennt nachgeladener Generationen; keine Legacy-Dateileser im Control-Ergebnispfad.
7. Feste sanitiserte `result_not_ready`-Meldungen statt Rohlogs/Pfaden/Tracebacks.
   Inkompatible Signaturen warnen ausdrücklich. Parameter-, Bedingungen- und
   Metadatendifferenzen bleiben sichtbar; kein Gewinner oder Ranking.

Same-UID bleibt eine Vertrauensgrenze, keine Sandbox. Hashes belegen gespeicherte
Identität, nicht externe Datenwahrheit oder wirtschaftliche Aussagekraft.

## Feste Lese-/Darstellungsgrenzen pro Run

- Config64KiB; Record und Manifest je256KiB; Summary8MiB.
- Einzelartefakt32MiB; Gesamt128MiB; maximal256 Einträge inklusive Verzeichnissen,
  Tiefe maximal vier. Keine Quell-CSV-/Modellladeoperation.
- Optionale Beispielquelle maximal8MiB im Displayspeicher, höchstens12 Punkte mit
  ursprünglicher Anzahl und Samplinghinweis. Fehlende/größere Quellen ergeben eine
  sichtbare Leeranzeige; ungültige aufgenommene Beispiele werden abgewiesen.
- Beispiele haben endliche Werte und explizite Zeitzonen; Sortierung nach
  tatsächlichen Zeitpunkten statt lexikalischen Offsetstrings.
- Monatstabelle maximal120 validierte Zeilen; Überzahl wird abgewiesen, nicht
  still abgeschnitten. Kurven übernehmen das bestehende WorkbenchData-Limit;
  Samplinghinweise und Kennzahlen aus vollständigen Summaries bleiben getrennt.

## Oberfläche

- Dauerhafte Toolbar mit Reload, abgeschlossenem Jobpicker und Cursor-Paginierung
  über die vorhandene API (25 Einträge pro Abruf, Cursor bis1000).
- Abgeschlossene Jobzeilen mit exakter Ergebnisreferenz erhalten **Ergebnis ansehen**.
  `/control/jobs?result=job-…` ist direkt aufrufbar und neu ladbar, auch außerhalb
  der ersten Listenseite. Keine Übernahme beliebiger Antwort-URLs.
- Ein Vergleich zur Zeit, endliche Requests und ein Sequenzguard gegen verspätete
  Antworten. Fehler entfernen keine Bedienelemente. Kein automatischer Trainings-
  oder Mutation-Retry.
- Identität, Hypothese und Zeiträume beider Seiten; Forecast- und Handelskennzahlen
  einschließlich Netto/Kosten/Drawdown/Trades; Monatswerte und Beispiele.
- Beide Equity-/Drawdownlinien je auf gemeinsamen Zeit-/Wertachsen. Beide Läufe
  mit Trainings-/Validierungsverlust auf gemeinsamen Epochen-/MSE-Achsen.
  Sichtbare Einheiten/Legenden; undatierte Startkonten erhalten keine erfundenen
  Zeitpunkte. Zahlen mit Dezimalkommas, keine erfundene Euroeinheit.
- Tabellen/Kurven scrollen lokal mit lesbaren Zellen/Beschriftungen; lange IDs
  dürfen die 320-/390-px-Seite nicht aufweiten. Sichere DOM-Konstruktion und
  `textContent`, kein `innerHTML`. Entwicklungsdaten sind kein Zukunftstest.

AP9.3 liefert weiterhin keine Ergebnisreferenz und bindet `results.js` nicht ein.
Netzwerk-/Host-/Origin-/CSRF-/Headergrenzen bleiben erhalten. Ein endliches privates
Loopback-Browserfixture nutzt ausschließlich synthetische Jobs und simulierte
WSGI-Identität: kein echter VPN-/Gerätenachweis oder produktiver Dienst.

## Aktuelle Nachweise und noch offene Gates

Privat: `acceptance/ap94-resume-20261221T130453Z/`.

- `before.json`/`before/`: exakte ursprüngliche WIP-Bytes und Viewer-/Reportzustand.
- `baseline-focused.result.json`:22 frische ursprüngliche Fokusfälle bestanden.
- `safety-red.result.json`:11 erwartete Fehler,2 vorhandene Schutzkontrollen.
- `baseline-producer.json`: echte HTTP-Projektionen aus dem eingefrorenen alten
  Sourcecheckout, ausschließlich synthetische gespeicherte Artefakte.
- `ui-red.json`/`ui-green.json`:6 Consumerfälle vor/nach UI-Korrektur gegen genau
  diese Producerdaten; keine handgeschätzte Kartenstruktur.
- `integration-green.result.json`:52 bestandene Fälle mit dem neuen Backend,
  echtem HTTP→JS/DOM-Pfad und AP9.3-Regressionsfällen, ohne Skips.

- `core-focused.result.json`:216 bestandene Fälle, ohne Skips, einschließlich
 5 Grenz-/FD-Cleanupfälle und bestehender Registry-/Workbench-Projektion.
- `package-result-v2.json`:frisches offline installiertes Wheel,77 bytegleiche
 Appdateien und sechs synthetische feste Worker-/Deadline-Regressionsszenarien.
- `browser-result.json`/`browser/qa.json`:tatsächlicher installierter Browser bei
 1440/390/320 mit Daten-/SVG-Abgleich, beendetem Fixture und geschlossenem Port.
 Zwei fehlgeschlagene Harnessversuche bleiben separat erhalten (Startreihenfolge
 und falsche erwartete Warnformulierung); keine Produktänderungen dafür.

Finale zweite Gatefolge unter `final2-20261221T150657Z/`: unabhängiges FD-Test-
Delta-Review bestanden; Core2647 bestanden/60 Skips und Control3162 bestanden/26
Skips, je148 Subtests, echte Exitcodes0 und unveränderte vollständige296-Dateien-
Eingaben. Keine Pflichtmodule geskippt. Die Vollsuiten wurden am21. Dezember
vollständig ausgeführt; am22. Dezember sind ihre Originalbelege und die identischen
Anwendungs-/Testbytes erneut geprüft. Separate aktuelle AP9.4-Auswahl:52 bestanden.

Abschluss unter `acceptance/ap94-close-20261222/`: Die ursprüngliche rohe
systemd-Stringgleichheit schlägt fehl, weil ExecStart-Ausführungsbuchführung
zurückgesetzt angezeigt wird. Eine eng begrenzte ergänzende Prüfung verifiziert
unveränderten MainPID, ursprünglichen Start, tatsächliche Prozessargumente,
Konfiguration und17 Reporthashes; Ursache des Buchführungsresets nicht behauptet.
Die fünf Abschlussdokumente sind die einzigen Änderungen gegenüber dem getesteten
Inventar. Kein neuer Browser-/Vollsuitenlauf für diese reinen Dokumentänderungen.

Offen bleiben persönlicher Geräte-/VPN-Workflow, produktives Training und Rollout
(AP9.5/AP9.6), jeweils separat freizugeben. Git-Veröffentlichung ebenfalls separat.
