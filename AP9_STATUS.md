# AP9 — aktueller Lieferstand

## Nachtrag AP9.7b/c — 26. Dezember 2026: Legacy-Namen, RecursionError-Fix, Hypothese in Details

Andreas wollte die vergebenen Namen aller Runs sehen (`1586342904039735326`)
und dann die Hypothese statt der Job-ID in den Details (`1586350646433523788`).
Commits `6705ad0` (Namen-Recovery aus der eigenen config.json, read-only),
`8484aac` (Review-Blocker: RecursionError im Fallback-Tuple), `10f0433`
(Hypothese in Metadata + Details; Job-ID nur noch als data-job-id/interne
Text-Eigenschaft) — alle auf origin/main; Wheel `225e889d…` deployed
(Bytes == Tree), Backups `pre-ap97b-…`/`pre-ap97c-…`, Control neu gestartet,
Viewer unverändert.

**Gates:** fokussiert 15/15, Node-Harnesses 6/6 (inkl. gefrorener AP9.3-Stale-
Response-Regression), unabhängiges Review PASS (0 Befunde), **Volle Control-
Suite 3212 bestanden / 26 Skips / 148 Subtests, Exit 0** (finale Bytes,
`PYTHONPATH=src`). Live verifiziert: alle 4 Legacy-Jobs liefern Name +
Hypothese über die API.

---

## AP9.7 — menschenlesbare Auftrags-Labels — 25. Dezember 2026, 22:16 UTC: committet, gepusht, deployed

Andreas konnte 32-Stellen-Job-IDs in UI/Auswahl nicht unterscheiden
(`1586104558398996660`) und den Umbau freigegeben (`1586108008046403709`).
Commit `846f5a0` auf `origin/main`; Wheel `54a30b97…` in Control- + Web-Env
installiert (Bytes == committed Tree), Backup `releases/pre-ap97-20261225T221528Z`,
Control-Dienst neu gestartet (PID 686557), Viewer unverändert (PID 385472).

**Geliefert:** Jobs tragen beim Einreichen den Entwurfs-Namen + eine normalisierte
Einzel-Änderungszusammenfassung (kanonische Plain-JSON-Metadata, graceful
Degradation); die Auftragsliste rendert Karten (Name/Short-ID-Fallback,
Status-Badge, Änderungszeile, Datum/Dauer, abgebrochene gebündelt, neueste
zuerst); Ergebnis-Auswahl + Überschrift nutzen den Namen. Legacy-Metadata
bleibt kompatibel; alle Guards (Cancel-Regex, CSRF, comparison_url-Exaktmatch,
Polling-Sequenz, kein Gewinner/Ranking) unverändert; Harness-Prüfung rekursiv
und tag-bewusst verstärkt.

**Gates:** RED 3 Tests → GREEN (11/11 fokussiert); delegierte Implementierung
(Qwen); Review Runde 1 FAIL (2 Blocker: Harness zu seicht; Epoch-Datum-Fallback)
→ behoben → Review Runde 2 PASS; Node-Harness 6/6; **Volle Control-Suite
3208 bestanden / 26 Skips / 148 Subtests, Exit 0** (kanonisch `PYTHONPATH=src`).
Core nachweislich unbetroffen (Import-Oberfläche: `control_jobs` nur in
control_worker/control_web; statische Dateien nur control_web/control_drafts).

**Umgebungs-Belege (ehrlich dokumentiert):** (1) `test_neural_experiment`
schlägt unter bare pytest fehl, weil der Lock-Pfad `Path(__file__).parents[2]`
aus site-packages nicht auflösbar ist — vorbestehend, unabhängig von AP9.7
(`experiment_pipeline.py` bytegleich in beiden Bäumen); mit `PYTHONPATH=src`
grün. (2) Der Worker-Dienst loggte zwei isolierte „pass failed (1/5 consecutive)"
(21:04, 21:58 UTC) — konsistent mit Konflikten auf der gemeinsamen Host-Lease
gegen echte Worker-Tests laufender Suiten; selbstheilend, kein Job blockiert
(Queue ohne queued-Einträge), Guard-Streak max 1/5, Dienst seither >30 stille
Erfolgs-Pässe.
(3) Zwischenstand vor Deploy: venv-site-packages hatte Vor-Fix-jobs.js (Sync-
Lücke des Parent) → Source-Identitäts-Check (Draft vs. aktuell) schlug korrekt
fehl; Trees jetzt byte-identisch, Deploy-Bytes verifiziert.

**Hinweis für Andreas:** Bestehende Jobs haben keine Namen (Legacy-Metadata)
→ Short-ID-Fallback; neue Entwürfe zeigen den eingegebenen Namen. Browser
hart neu laden (gespeichertes altes JS).

---

## Vorrangige Bilanz — 25. Dezember 2026, Abend: AP9.6 persönliche Abnahme bestanden; Worker für echte Runs freigegeben

Andreas hat die persönliche VPN-/Handy-Abnahme bestätigt („Sieht gut aus",
`1586081190354624513`): Zugriff via VPN, Entwurf mit neuen Parametern angelegt,
Job submitted und wieder abgebrochen, Ergebnis-/Jobs-Ansicht geprüft. **Damit ist
AP9.6 (persönliche Workflow-Abnahme) bestanden** und die gesamte AP9-Reihe
technisch abgeschlossen.

**Zwischenfall CSRF (dokumentiert, clientseitig):** Beim ersten Erstreiten-Versuch
auf dem iPhone lieferte der POST `403 csrf_failed` (`1586040132186931310`).
Serverseitig nachgestellt (Session-Cookie + CSRF-Token → Draft-POST): die
CSRF-Prüfung läuft durch (422-Validierungsfehler, nicht 403) — der Server ist
nicht die Ursache. Ursache am Gerät: der Browser sendete den Session-Cookie
nicht mit (Safari-Cookie-Einstellung/veraltete Seite). Nach frischem Laden +
Cookie-Prüfung hat Andreas den vollen Workflow erfolgreich durchlaufen. Die
Cookie-Policy (`SameSite=Strict`, `Path=/control/`, `HttpOnly`) bleibt unverändert.

**Neue Freigabe (`1586083534985873458`):** Alles committen, pushen und deployen;
danach echte Runs über die UI ermöglichen („ein paar runs probieren"). Freigegeben:
- Commit + Push des Doku-Stands (AP9.5-Abschluss + AP9.6-Abnahme).
- **Worker-Aktivierung** für echte Fits als begrenzter operativer Dienst:
  fester Ap3-Interpreter, `umask 077`, max. 1 Job gleichzeitig, 330 s pro
  Aufruf, keine Auto-Wiederholungen, **Budget-Cap 5 Runs** („ein paar"; mehr nur
  auf explizite Nachfrage). Web-Dienst bleibt wie geprüft: Training/Worker im
  Prozess deaktiviert — der Worker ist der separate, explizit approvierte Pfad.

**Umsetzung (operativ, außerhalb des Repo):**
- Approval-Config `experiments/worker-approval.json` (kanonische Bytes via
  `_encode`, 0600, exakt die vier erlaubten Schlüssel; per `jobs._read` verifiziert).
- Loop-Wrapper `var/market-trader/bin/worker-loop.py` (0700): Budget-Zähler
  `experiments/worker-budget.json` (`used`/`cap`, 0600), 30 s-Poll, Aufruf-
  Timeout 420 s, Stop nach 5 aufeinanderfolgenden Controller-Fehlschlägen,
  sauberes Ende bei Budget-Erschöpfung; Log `experiments/worker-loop.log` (0600).
- User-Dienst `market-trader-worker.service` (aktiv + enabled seit
  25.12. 18:04 UTC): `UMask=0077`, `MemoryMax=6G`, `CPUQuota=200%`, `Nice=10`,
  `Restart=on-failure` mit Start-Limit. Ein einziger Wrapper-Prozess, keine
  verwaisten Controller.
- Verkabelung vor Aktivierung bewiesen: manueller Aufruf
  `ap3-python -m market_trader.control_worker --approval-config …` (leere Queue)
  → `{"processed": 0}`, Exit 0, Queue unverändert — **kein Training verbraucht**.
  Budget steht bei **0/5**; der erste echte Fit ist Andreas'.

---

## Vorrangige Abschlussbilanz — 25. Dezember 2026: AP9.5 lokal technisch geprüft (Deploy läuft)

Andreas hat Push + Deployment und anschließend AP9.5 ausdrücklich beauftragt
(`1585965160567279627`, `1585978906207322133`). AP9.4 ist auf `origin/main`
(`b5e7597`). Der **Control-Dienst läuft** auf `http://10.10.1.136:8087/control/`
(Heimnetz `10.10.1.0/24` + VPN `10.6.0.0/24`, echte Socket-Quelle, kein
implizites localhost); der Viewer `:8086` bleibt unverändert read-only.

**Abgeschlossene AP9.5-Nachweise (privat: `acceptance/ap95-20261225T103000Z/`):**

- **Unabhängiges Review** (`review-deployment.json` FAIL → 2 Blocker behoben →
  `review-round1.json` PASS): D1 (falscher Parent unter `mlp-reference-20261208`,
  max_epochs=100 → jeder Draft 422) auf den Vertrags-Parent `run-b85c5d75…`
  (max_epochs=20) korrigiert — **funktional bewiesen: Draft-POST HTTP 201**;
  D2 (manueller Worker ohne umask) als `umask 077`-Launch-Garantie etabliert.
- **Vollsuite MIT Trainingsframework** (Ap3/Torch 2.15, Checkout `b5e7597`):
  V2-Lauf **2704 bestanden / 1 Fehler / 35 Skips** (2740 Fälle), Eingaben unverändert.
  Der 1 Fehler ist ein **dokumentiertes Umgebungs-Artefakt** (Andreas-Entscheidung A):
  `test_fixed_controller_requires_separate_approval_and_fixed_runtime` prüft die
  Interpreter-Guard, die nur in einem Nicht-Trainings-Interpreter greift — in der
  Ap3-Umgebung (der Trainings-Interpreter selbst) ist ihre Prämisse umgekehrt.
  Die Eigenschaft ist in den AP9.4-Nicht-Trainings-Suiten grün bewiesen. Keine
  Produkt-/Code-Schwäche; 13 vorherige Workbench-Fehler waren ein Harness-Bug
  (Node fehlte im PATH), behoben.
- **Worker + echte begrenzte Fits** (Budget **2/2**, keine automatischen
  Wiederholungen): `control_worker` mit `umask 077`, fester Ap3-Interpreter.
  Job 1 `weight_decay 0.0001→0.001` → Run completed (~44 s); Job 2
  `learning_rate 0.001→0.002` → Run completed. Je `mlp` + `ridge_control` + `sma`.
  Die Queue enthält zusätzlich **8 synthetische, nie trainierte Jobs** (alle
  `cancelled`, `run_id`/`started_at` null) aus den Browser-Lebenszyklus-Tests —
  kein zusätzlicher Fit, kein Budgetverbrauch.
  `test_metrics_computed: False` — in diesen beiden Läufen wurde **keine neue
  2025-Auswertung** berechnet; der in AP8C bereits beobachtete 2025-Finaltest
  bleibt damit beobachtet und wird durch diese Läufe nicht „unbenutzt". Kein
  profitabler Modellvorteil; alle net-Werte negativ (Kosten dominiert).
- **D2-Rechte-Verifikation (Pflicht-Nachweis):** alle vom Worker geschriebenen
  Run-/Queue-Dateien **0600/0700**, keine Gruppen-/Fremdrechte.
- **Browser-Abnahme auf dem Live-System** (`browser/acceptance.json`, **74/74**):
  echter LAN-Source-Pfad (10.10.1.136), Draft→Vorschau→Submit→Jobs→Cancel→
  Ergebnisvergleich **beider** echter Jobs (WD+LR) bei **1440/390/320** mit
  Result-API-Bindung (Run-Identität + exakte Diff-Werte), Reload-Persistenz,
  echtes sanitisiertes Fehler-Element, kein horizontaler Overflow, **kein
  Gewinner/Ranking**, cumulative QA-Fehlerprüfung über alle Seiten leer.
  Visuelle ScreenShot-Prüfung durch den Parent. (Erste Fassung 34/34 hatte nach
  Closure-Review C1–C3: QA-Fehler nur letzte Seite, nur WD-Job/Feldname, lasche
  Fehler-Prüfung — alles verstärkt auf 74 Checks.)
- **Zweiter Heimnetz-Host** (docker-01, 10.10.1.20): Control + Viewer positiv
  (HTTP 200) über echten LAN-Pfad; fremder Host-Header → 400.

**Worker-Anomalie (dokumentiert, behoben):** die ersten zwei CLI-Worker-Aufrufe
scheiterten VOR jeder Verarbeitung an nicht-kanonischer Approval-Config
(`jobs._read`: „queue JSON must use canonical bytes"). Fix: Config via
`registry_api._encode` kanonisch (0600). Danach Exit 0. Kein Job transitioniert,
kein Budget verloren.

**Grenzen:** keine persönliche VPN-/Handy-Abnahme (Nutzer-Gate AP9.6, offen);
Chromium-Reap-Nachweisgrenze besteht; Same-UID ist keine Sandbox; der statische
Header „Aufträge · AP9.3" in `job_controls.html` ist ein festes Label (cosmetisch).
Kein Commit/Push/Deploy aus AP9.5 hinaus (AP9.4-Commit `b5e7597` ist bereits
auf origin/main; weitere Git-Abschlüsse separater Freigabe).

**Historischer Verlauf:** Die folgenden früheren Stände (AP9.4-Abnahme,
AP9.3-Fixes, HTTP409-Diagnose etc.) bleiben als datierte Nachweise erhalten;
sie werden durch diese AP9.5-Bilanz nicht aufgehoben, sondern setzen sie fort.

---

## AP9.4 — lokal technisch geprüft — 22. Dezember 2026

Andreas hat die restlichen Abnahmeschritte ausdrücklich beauftragt
(`1584894596716961843`). Frische, **seriell ausgeführte** Gesamtgates auf dem
reparierten Ergebnis-/HTTP-Stand sind abgeschlossen:

- Core: **2679 bestanden / 61 Skips**, Control: **3205 bestanden / 26 Skips**;
  jeweils **148 bestandene Subtests**, echte Exitcodes0, keine Fehler/Timeouts.
  Alle Pflichtmodule vorhanden und ungeskippt. Core hat keine optionalen
  Web-/Trainingsabhängigkeiten; Control hat die Webabhängigkeiten, aber ebenfalls
  kein Torch. Optionale Trainings-/NumPy-Skips sind keine Trainingsabnahme.
- Alle **299 vollständigen Quell-/Testeingaben** und **14 privaten/externen
  Prüfhelfer** blieben während der Gesamtgates unverändert. Unabhängiges
  Codex-Quell-/Gatereview `review-v3.json` ohne offene Befunde;14 getrennte
  Hilfsprüfmethoden bestanden. Diese Zählungen nicht zu den Vollsuiten addieren.
- Frisches offline gebautes, privat und nicht editierbar installiertes Wheel:
  **77 Anwendungsdateien** stimmen mit Quelle und Installation überein;
  sechs synthetische native Lifecycleprüfungen erfolgreich.
- Tatsächlich ausgeführter installierter Browser bei **1440/390/320 px**:
  HTTP→DOM/SVG-Zahlen, Monats-/Beispieltabellen, gemeinsame Kurvenachsen,
  Auswahl/Joblinks, Reload/Fehlerrückkehr, Inkompatibilitätswarnung und
  **fehlendes Feld gegenüber JSON-null** geprüft;19 Screenshots erhalten.
  Mobil bleiben breite Tabellen/Kurven bewusst lokal scrollbar.
- `AP94-C2-E1` ist nicht nur durch eine nachträgliche Paketprüfung geschlossen:
  unabhängige Vorher-/Nachheraufnahmen in Owner und installiertem Bridgeprozess
  binden vollständiges Quellinventar, reale Wheel-/Installationsbytes,
  tatsächlichen Modulursprung und frische Ausführungs-ID. Node bindet die
  tatsächlich gelesenen Ready-Dateibytes; der Finalizer prüft diese Verknüpfungen
  erneut. Veraltete/veränderte Belege werden in den Negativtests abgewiesen.
- Synthetisches Loopbackfixture beendet,0 Kanäle/Dispatcherworker/Requests,
  Listener geschlossen. Viewer weiter gesund mit ursprünglichem MainPID385472,
  unveränderter Startzeit und17 bytegleichen Berichten; Port8087 geschlossen.

Private Originalnachweise: `acceptance/ap94-final-20261222T112727Z/`.
`pre-docs.json` prüft die ausgeführten Gates und Liveintegrität vor dieser
Dokumentationsänderung. Diese Abschlussbilanz wird **erst mit positivem
`closure-review.json` und anschließendem `closure.json` wirksam**; der finale
Aufruf verlangt das separate Dokumentationsreview. Nur die fünf benannten
Abschlussdokumente dürfen vom ausgeführten Inventar abweichen; keine Verhaltensänderung.

Der zusätzliche private Runnerfehler `AP94-FINAL-L1` wurde vor den teuren Läufen
im Review erkannt, durch einen echten Kindprozess RED/GREEN geprüft und minimal
repariert: der sanitiserte Prozesskontext übergibt den aufgelösten Checkoutpfad,
nicht beliebige Elternvariablen. Das ursprüngliche FAIL-Review bleibt erhalten.
Auch alle historischen Vollsuiten-/HTTP409-FAILs bleiben FAIL. Der deterministische
Vorfahrenmechanismus ist repariert; damalige konkrete Verursacher bleiben unbewiesen.

**Grenzen:** rein lokale technische Abnahme, kein echter Forschungsfit, kein Deploy,
kein Commit/Push, kein neuer dauerhafter Control-/Workerbetrieb und keine persönliche
Handy-/VPN-Abnahme. Der read-only Viewer bleibt getrennt; erlaubte tatsächliche
Socketnetze sind weiterhin ausschließlich Heimnetz10.10.1.0/24 und VPN10.6.0.0/24.
Same-UID ist keine Sandbox; die dokumentierten Kernel-D-State- und begrenzten
Chromium-Reapnachweisgrenzen bleiben bestehen. AP9.5/AP9.6 sind nicht beauftragt.

**Historischer Verlauf:** Alle folgenden früheren Stand-/Sperr- und Grünabschnitte
beschreiben ihre damaligen Bytes und Nachweise. Sie ersetzen weder diese neue
Bilanz noch die erforderlichen positiven Abschlussreceipts.

---

## Nachtrag22. Dezember 2026: enger HTTP409-Vorfahrenfix lokal geprüft, nicht ausgerollt

Nach Diagnose (`1584831574812270703`) hat Andreas die gezielte Korrektur ausdrücklich
freigegeben (`1584835822916608034`). `_ParentReader` und `_SnapshotReader` prüfen
Verzeichnisse **oberhalb** der konfigurierten Registry jetzt auf stabile FD-/Pfadidentität
(Device/Inode, vollständiger Modus und UID), statt fremde Geschwisteraktivität über
Verzeichniszeitstempel/Linkzahl als Artefaktänderung zu behandeln. Die Registry selbst,
Runs, Artefaktverzeichnisse und Dateien behalten vollständige Generationserfassung,
Inventar-, Hash-/Pin-, No-follow-, Rechte- und abschließende Identitätsprüfungen.
Keine automatische Wiederholung oder Änderung der Einreichungs-/Workerbudgets.

Parent-RED:6 erwartete Fehler/10 strenge Kontrollen; anschließend25 Fälle grün
inklusive aller9 HTTP-Fälle, dann2 zusätzliche Symlinkkontrollen grün. Unabhängiges
Codex-Review des exakten Vier-Dateien-Deltas ohne Sicherheits-/Logik-/Umfangsbefunde.
Abschließende **serielle, gezielte** Regressionen auf identischen299 Eingaben:
**Core65 bestanden, Control198 bestanden**, jeweils Exit0, keine Fehler/Skips,
alle ausgewählten Module vorhanden. Überlappende Zwischenzählungen nicht addieren.
Keine vollständigen Projektsuiten oder installierte Paket-/Browserabnahme daraus ableiten.

Nachweise: `acceptance/ap94-ancestor-fix-20261222T073320Z/`; vorausgehende Diagnose
`acceptance/ap94-http-diagnosis-20261222T071617Z/`. Der deterministische Auslöser
ist repariert; die konkreten Verursacher der zwei historischen Ablehnungen bleiben
mangels damaliger innerer Stat-/Fehlerprotokolle unbewiesen. Alte FAILs bleiben FAIL.

Nur Quellstand und Regressionstests geändert, kein Deploy/Commit/Push/Dienstneustart
und kein echter Fit. Viewer und17 Berichte bleiben unverändert, Port8087 geschlossen.
**AP9.4 insgesamt bleibt offen:** Die separate Browserausführungs-/Paketidentitätsbindung
(`AP94-C2-E1`) und frische vollständige Gesamtgates sind durch diesen engen Auftrag
weder repariert noch abgenommen. Der folgende07:08-Stand ist historische Vor-Fixbilanz.


**Vorrangiger Stand22. Dezember 2026,07:08 UTC: Abschluss gesperrt.** Die vier
zusätzlichen Produktbefunde und der anschließende `//`-Pfadrandfall sind implementiert;
das jüngste unabhängige Review meldet keine offenen Produkt-/Sicherheitsbefunde,
aber einen **Blocker in der geplanten Nachweisbindung**: Browserausführung ist noch
nicht an exakt das geprüfte Wheel-/Anwendungsinventar gebunden (`AP94-C2-E1`).
Nach zwei Korrektur-/Reviewrunden wird nicht automatisch weitergepatcht.

Aktuelle Tests: vier Reviewbereiche zuerst14 Fehler/2 Kontrollen; erste Korrekturauswahl
168 bestanden/1 verbleibender Quellpfadfehler, danach ebenfalls behoben. Breitere
Auswahl217 bestanden/**2 HTTP409-Einreichungsfehler**, weiter FAIL; historische Ursache
nicht bewiesen. Ein separater kontrollierter Test zeigt Ablehnung bei Änderung eines
geteilten Vorfahrenverzeichnisses, identifiziert aber nicht die historischen Verursacher.
Der letzte `//`-Randfall wurde RED1/7 Kontrollen, GREEN8 geprüft (je16 abgewählt).
Ein zeitbegrenzter und ein durch Transportabbruch unvollständiger Fokusversuch bleiben
separat erhalten. **Keine neuen Vollsuiten, kein neues Paket und kein Browserlauf auf
den aktuellen Produktbytes abgeschlossen.** Frühere grüne Belege unten gelten nur für
den Vor-Reviewstand; keine aktuelle Gesamtfreigabe. Kein Deploy/Commit/Push.

## AP9.4 — Ergebnisansicht lokal technisch geprüft — 22. Dezember 2026

Implementiert auf AP9.3-Fixcommit `dbb8ece`, weiterhin **uncommitted und nicht
ausgerollt**. Abgeschlossene Jobs führen direkt zum geprüften Referenz-/Variantenvergleich:
Parameter-/Bedingungs-/Metadatendifferenzen, Prognose- und Handelskennzahlen,
Monatswerte, gemeinsame Equity-/Drawdown-/Verlustachsen und chronologische Beispiele.
Dauerhafte Toolbar, Auswahl/Paginierung, Reload und direkte Joblinks sind vorhanden.
Inkompatible Signaturen warnen, ohne Gewinner oder Rangfolge.

Begrenzte descriptor-relative Artefaktaufnahmen prüfen beide Ergebnisgenerationen
und genehmigte Elternpins erneut; keine Legacy-Dateileser, Quell-CSV oder Modelllade-
operation im Ergebnisrequest. Frameworkfreie Viewer-Standardprojektion bleibt erhalten.

**Ausgeführte Gates:**
- Finale Suiten vom 21. Dezember, am 22. Dezember gegen die exakten aktuellen
  Anwendungs-/Testbytes und Original-Logs/JUnit erneut verifiziert:
  Core **2647 bestanden / 60 Skips**, Control **3162 bestanden / 26 Skips**,
  jeweils **148 bestandene Subtests**, echte Exitcodes0 und keine Fehler.
  296 vollständige Eingaben waren während beider Läufe unverändert; nachfolgend
  ausschließlich diese separat geprüften Abschlussdokumente geändert.
- Alle Pflichtmodule einschließlich AP9.4 und Control in der Controlumgebung
  vorhanden und ungeskippt. Beide Umgebungen ohne Torch; Core zusätzlich ohne
  optionale Webabhängigkeiten. Die Trainingsskips sind keine Trainingsabnahme.
- Unabhängiges Codex-Quellreview und anschließendes FD-Test-Delta-Review ohne
  Blocker. Am 22. Dezember zusätzlich die aktuelle AP9.4-Fokussuite erneut
  ausgeführt: **52 bestanden, keine Skips**. Überlappende Zählungen nicht addieren.
- Offline installiertes Wheel: **77 Anwendungsdateien** stimmen vollständig mit
  Source und privater Installation überein. Installierter Browser bei1440/390/320:
  tatsächliche HTTP→DOM/SVG-Kennzahlen, Monats-/Beispieltabellen, Auswahl/Joblinks,
  Reload, Fehlerrückkehr und Warnungen geprüft. Tabellen und Kurven scrollen auf
  dem Handy lokal; nicht alle Spalten liegen gleichzeitig im sichtbaren Ausschnitt.
  Synthetisches Loopbackfixture beendet,0 Kanäle/Worker/Requests und Port geschlossen.
  **Kein echter VPN-/Gerätenachweis und keine persönliche Nutzerabnahme.**

Fehlversuche bleiben erhalten: historische Control-Suite mit fünf Fehlern;
Browser-Harnessfehler; erster neuer Volllauf mit einem ungeeigneten globalen
FD-Zähler22→19. Letzterer wurde durch Prüfung der tatsächlich geöffneten Reader-FDs
mit EBADF-Negativkontrolle ersetzt, ohne Produktänderung oder Skip. Beide vollständigen
Suiten wurden danach erfolgreich neu ausgeführt; keine Flakinessbehauptung.

Nachweise: `acceptance/ap94-resume-20261221T130453Z/final2-20261221T150657Z/`;
Abschlussprüfung `acceptance/ap94-close-20261222/`. Die ursprüngliche rohe
systemd-Stringgleichheit scheiterte am zurückgesetzten ExecStart-Buchführungsblock
(`start_time=[n/a]`, `pid=0`). Separat verifiziert: gleicher MainPID385472,
gleicher ursprünglicher Startzeitpunkt, unveränderte Konfiguration und tatsächliche
Prozessargumente, Viewer gesund,17 Berichte bytegleich. Keine Ursache des
Buchführungsresets behauptet und keine Dienständerung vorgenommen.

**Nicht enthalten:** echte Fits, reservierte CSV-Zugriffe, Dienst-/VPN-/Routeränderungen,
Deployment, Commit oder Push. Port8087 bleibt geschlossen. AP9.5-Rollout und AP9.6-
persönliche Workflowabnahme benötigen eigene Freigaben; ältere datierte Abschnitte
unten bleiben historische Zustände und ersetzen diesen Stand nicht.

## AP9.3 — begrenzter Start, Status und Abbruch — technisch abgenommen, echter Heimnetztest bestanden — 20. Dezember 2026

**Stand:** Umsetzung abgeschlossen, unabhängig geprüft, vollständige Suiten, installiertes
Paket und Browser (Desktop/390/320, lokale Simulation) bestanden; Andreas hat Entwurf, Vorschau,
Neuladen, Start (genau ein Job, `queued`), wiederholten Start mit gleichem Schlüssel (derselbe Job)
und Abbruch im Heimnetz (Client 10.10.1.128, Fenster 18:58–19:17 UTC) bestätigt
(`1584287999951380624`, `1584288436523761685`). **Es lief kein Worker und kein Training.**

- Vollsuiten auf den endgültigen Bytes: Core 2599 bestanden / 57 Skips / 0 Fehler (1107 s);
  Control 3092 bestanden / 26 Skips / 0 Fehler (1553 s von 1800 s Budget — knapp). 173 Eingaben unverändert.
- Unabhängige Reviews: Queue/Admission (zwei Blocker, behoben), Worker/UI (Blocker behoben),
  Abschluss-Review, CSS-Delta, `jobs.js`-Delta ohne Blocker. Fehlgeschlagene Zwischenstände
  (u.a. Reviews wegen Nutzungslimit, erste Browserprüfung wegen Überlauf) bleiben als Belege erhalten.
- Behoben im Verlauf: dauerhaft blockierende Reservierung nach Fehler vor der Allokation (jetzt
  terminal `rejected`), 1-s-Sperrlimit im Controller/Worker, Mehrfacheinreichung pro Entwurf
  (serverseitig `draft_already_submitted`), quadratischer Vorabcheck, Importbyte-Reservierung,
  Dateideskriptor beim Kopieren, Layoutüberlauf auf schmalen Bildschirmen, `csrf_failed`-Meldung und
  Wiederaufnahme der Statusabfrage nach Sichtbarwerden. Legacytest `tests/test_experiment_jobs.py` nur
  an den gemeinsamen Rechner-Lease angepasst (ausdrücklich freigegeben; exakte Erwartungswerte unverändert).
- **Grenzen / offen:**
  - Echte Gerätebeobachtung: Abbruch von der bereits offenen Vorschauseite lieferte dreimal 403
    `csrf_failed` (Mobile Safari, Seite war vermutlich im Hintergrund); frische Seite: 200. Lokal nicht
    reproduziert; Cookie-Verlust erzeugt dasselbe Muster. Ursache am Gerät nicht bewiesen. Die Oberfläche
    zeigt jetzt eine klare Meldung; Wahrscheinlichste Ursache: Cookie nicht mitgesendet.
  - Nicht echt getestet: doppelter Start mit neuem Schlüssel aus zweitem Tab (nur lokaler Browser),
    Zugriff über VPN für AP9.3 (nur AP9.2 belegt), Abbruch eines **laufenden** Jobs über HTTP mit echtem Fit.
  - Stirbt der Prozess genau zwischen Speichern der Einreichung und deren Ablehnung, bleibt der Eintrag
    fail-closed blockierend; Klärung nur per manueller SQLite-Bearbeitung (kein Werkzeug). Abgelehnte
    Einreichungen zählen weiter zu den Kontingenten.
  - Einreichung dauerte lokal 1,6–9,6 s (Importkopie, Kapazitätsprüfung); `channel_timeout` 10 s ist knapp;
    ein Browser-Wiederholungsversuch kann 503 „Privater Zustand belegt“ erzeugen (sicher behandelt).
  - Kein dauerhafter Control-/Worker-Dienst, keine echten Fits, Worker nicht installiert; die echte
    Parent-Referenz wurde nur in einen Testordner kopiert (Original unverändert).
  - Backlog: Entwurfsliste/Link zurück zum Entwurf, klarere Formularfehler (z. B. Zeilenumbruch in der
    Hypothese), Timeout-Reserve, Lease-Pfad nicht von `$HOME` abhängig.

### Historischer Zwischenstand (Umsetzung beauftragt)

- Freigabe: Andreas, Discord `1584224660126564543`: abgenommenen Stand committen,
  danach mit AP9.3 fortfahren. AP9.2 lokal als
  `249281cef2ddadef3d7acf22040217b1cbcc45be` committed; 31 explizite Dateien,
  unabhängige Commit-Closure bestanden, Arbeitsbaum unmittelbar danach sauber.
  Kein Push. Frühere Nichtfreigaben unten sind datierte historische Zustände.
- Jetzt beauftragt: idempotente Queueübergabe mit dauerhafter Intent-/Jobbindung,
  begrenzter separater Worker, Status und Abbruch, synthetische Lebenszyklusprüfung.
  Implementierung mit vertikalem RED/GREEN läuft; noch keine technische Abnahme.
- Keine echten Fits oder neue Evaluation, keine GPU-Änderung, kein permanenter
  Control-/Worker-Dienst, kein neues Netzwerkfenster oder Viewer-Eingriff.
  Bestehende Heimnetz+VPN-Grenze und Ressourcenbudgets bleiben bestehen.
- Private Nachweise: `acceptance/ap93-20261220/`; AP9.2-Commit-Closure unter
  `acceptance/ap92-commit-20261220T150837Z/`.

## AP9.2 — abgeschlossen und persönlich abgenommen — 20. Dezember 2026

- Technische Abnahme einschließlich neuer LAN+VPN-Regel bestanden: Core 2583
  bestanden / 51 Skips; Control 3025 bestanden / 26 Skips, keine Fehler,
  erforderliche Control-Module ohne Skips. Unabhängige Reviews, frisches
  Offlinepaket und Desktop-/Mobilbrowserprüfung an akzeptierte Bytes gebunden.
- Tatsächliche LAN-Leseprüfung sowie echter VPN-Zugriff von `10.6.0.2`
  erfolgreich. Testentwurf über Browser mit HTTP 201 erstellt; gespeicherte
  Vorschau anschließend vom VPN-Client mit HTTP 200 gelesen.
- Öffentliche Vorschau nachgeprüft: genau `model.weight_decay`,
  `0.0001` → `0.001`, Budget unverändert. Andreas bestätigt Darstellung sowie
  die ausdrücklich angefragte Vorschau-/Neuladeprüfung (`1584218448244908186`).
  Abgrenzung: ein VPN-Vorschau-GET protokolliert; persönliche Reloadbestätigung
  stammt aus Nutzerfeedback, nicht aus behaupteten zwei Netzwerkaufrufen.
- Temporären Zugang nach Bestätigung sauber beendet: 8087 geschlossen,
  keine Channels/Maps/Dispatcher-Worker/wartenden Requests, keine Fehler;
  Referenzen und 157 akzeptierte Eingaben unverändert. Viewer 8086 bleibt mit
  Heimnetz+VPN-Freigabe aktiv. Browserwechsel half beim Zugriff; exakte Ursache
  im zuvor verwendeten Browser ist nicht bewiesen. VPN/MTU nicht verändert.
- Kein Training, dauerhafter Control-Rollout oder Commit/Push. AP9.3
  (begrenzter Start/Status/Abbruch) ist nächster Planpunkt, noch nicht freigegeben.
- Gebundener Abschluss: `acceptance/lan-vpn-20261219/final-20261219T175553Z/ap92-final-acceptance.json`.

Nachfolgende datierte Abschnitte halten den früheren Verlauf fest; ihre damaligen
offenen Punkte und Betriebszustände ersetzen diesen aktuellen Abschluss nicht.

## Zugangsänderung — Heimnetz plus VPN — 19. Dezember 2026

- Andreas erlaubt zusätzlich direkten Heimnetzzugriff (`1583901908647809155`):
  nur `10.10.1.0/24` und `10.6.0.0/24`, kein öffentlicher Zugriff oder implizites
  localhost. Das ersetzt die frühere ausschließlich auf VPN beschränkte Entscheidung.
- Viewer 8086 bereits umgestellt, nach Backup des alten Zustands über das neue
  Drop-in `40-private-lan-vpn.conf`. Tatsächliche lokale und zweite LAN-Quelle
  erhalten Seite/Health/Experimentliste/Bericht mit HTTP 200; Berichtsbytes
  unverändert, fremder Host/POST/private Dateien/Traversal bleiben abgewiesen.
  Der erste kurze API-Abruf nach Neustart lief ins Clienttimeout; späterer Abruf
  erfolgreich, Diagnose und fehlgeschlagener Versuch nicht als grün umgedeutet.
- Control 8087: eng begrenzte Code-/Testanpassung implementiert, 457 fokussierte
  Tests ohne Skips bestanden; Quell-/Logidentitäten geprüft. Frisches Offlinepaket
  mit 70 bytegleichen Anwendungsdateien und Chromium-Prüfung bei 1440/390/320
  bestanden; vom Hauptagenten nachgeprüft, kein echter Netzbeleg daraus abgeleitet.
  Review v1 fand keine Sicherheits-/Produktlogikfehler, blieb jedoch wegen fehlender
  exakter Altvertragsbytes auf FAIL. Akzeptierte Altfassung aus gespeicherter
  Historie rekonstruiert und vollständig auf den bekannten SHA256 abgeglichen;
  unabhängige Nachprüfung v2 bestanden, Blocker geschlossen; V1 bleibt unverändert
  erhalten. V2 readback-/hashverifiziert, alle 23 Reviewbindungen und 157 Eingaben
  unverändert. Frische Vollsuiten seriell als `proc_bdf28d471c50` mit Exit 0
  abgeschlossen: Core 2583 bestanden / 51 Skips; Control 3025 bestanden / 26 Skips,
  keine Fehler. Alle sieben erforderlichen Control-Module vorhanden und ohne Skips.
  Vollständige XML-/Log-/Runner-/Reviewbindungen und aktuelle Source-/Paketbytes
  nachgeprüft. Lokale technische Abnahme der neuen Policy bestanden.
  Reale neue Control-LAN-Leseprüfung am 19. Dezember aus lokaler Quelle und vom
  zweiten LAN-Host bestanden: Formular/Health/Eltern/JS vollständig HTTP 200,
  fremder Host HTTP 400. Im Testfenster 20:12–20:42 UTC wurden ausschließlich
  diese Agentenproben beobachtet, kein persönlicher Formularaufruf oder POST.
  Persönlicher Formular-/Vorschaudurchlauf bleibt offen. Fenster nach 30 Minuten
  automatisch fehlerfrei beendet, alle Channels/Maps/Worker/Requests null;
  Referenzen und Inputs unverändert. Port 8087 geschlossen;
  Viewer 8086 weiterhin mit freigegebener LAN+VPN-Konfiguration aktiv.
  Abschluss der lokalen Gates: `final-20261219T175553Z/local-acceptance.json`.
  Reales Fenster: `final-20261219T175553Z/network-qa-20261219T201227Z/network-window-result.json`.
  Vorige Source-/Paket-/Suitenbelege bleiben historische Belege der alten Policy,
  ersetzen keine Prüfung oder Installation des geänderten Control-Codes.
- Kein Training, dauerhafter Control-Rollout, Router-/Firewallumbau oder Git-Abschluss.
- Neue Nachweise: `acceptance/lan-vpn-20261219/`.

## AP9.2 — lokal technisch abgenommen — 15. Dezember 2026

- Variantenformular, unveränderliche Vorschau und privater Entwurfszustand
  implementiert; unabhängige Code-/Runnerreviews ohne offene Befunde.
- Beide frischen Vollsuiten bestanden: Core 2582 bestanden / 47 Skips,
  Control 2905 bestanden / 26 Skips, keine Fehler, unveränderte Eingaben.
  Erforderliche Control-Module tatsächlich ausgeführt, dort keine Skips.
- Paket mit 70 bytegleichen Anwendungsdateien und bestehende Browserbelege
  bei Desktop/390/320 Pixeln erneut gebunden. Keine Behauptung neuer VPN-QA
  aufgrund der ausdrücklich simulierten privaten Browserbrücke.
- Persönlicher Formular-/Vorschaudurchlauf über echten VPN-Zugang noch offen.
  Alle bisherigen QA-Fenster beendet, zuletzt am 19. Dezember um 17:35 UTC.
  Port 8087 geschlossen, Ressourcen vollständig bereinigt, Viewer/Referenzen/
  Inputs unverändert. Kein automatisches Verlängern oder Wiederöffnen.
- Diagnose des letzten Fensters: echte Socket-Peers `10.10.1.126` und
  `10.10.1.128` beobachtet, keine zugelassenen HTTP-Aufrufe. Die LAN-Quellen
  liegen außerhalb der unveränderten VPN-only-Zulassung `10.6.0.0/24`;
  Verbindungsabweisung ist damit erwartet. Andreas bestätigt WLAN-Nutzung.
  Ob der Client-VPN ausgeschaltet ist oder direktes LAN-Routing greift,
  wird daraus nicht abgeleitet. Entscheidung VPN-only oder LAN+VPN angefragt;
  bisher keine Freigabe zur Policyänderung und keine Policyänderung erfolgt.
  Nachweis: `vpn-qa-20261219T170452Z/vpn-window-result.json` und
  `source-policy-diagnosis.json`; frühere Fensterbelege bleiben erhalten.
- Kein Training, Workerstart, permanentes Deployment, Git-Abschluss oder AP9.3.

- Aktuelle Evidenz: `acceptance/ap92-20261213T152853Z/ap92-full-attempt3-20261215T165154Z/`.
  Details und erhaltene Fehlversuche: [AP9_DRAFT_PREVIEW.md](AP9_DRAFT_PREVIEW.md).

## AP9.1 — technisch und über echten VPN-Zugang abgenommen — 13. Dezember 2026

- Testreparatur und LOGIC-03-Korrektur unabhängig geprüft, keine offenen Codeblocker.
- Frische vollständige Core-Suite: **2582bestanden,44übersprungen**; vollständige
  Control-Suite: **2795bestanden,26übersprungen**. Beide Exit0, keine Fehler,
  identische eingefrorene Quell-/Test-/Template-/Lockinventare. Die Skips betreffen
  optionale Trainings-/Control-Abhängigkeiten; die327Control-Fokustests liefen
  ausdrücklich ohne Skips. Keine neuen Forschungsläufe oder Rohdatenänderungen.
- R4-Anwendungswheel samt65Dateien unverändert und neu gegen den aktuellen Stand
  gebunden; echte Offlineinstallation der fehlenden Metadaten nur im getrennten
  Control-Testenvironment. Paket-/Browserbelege und deren Grenzen bleiben erhalten.
- Das erste 30-minütige QA-Fenster endete ohne zugelassenen Client-Aufruf.
  Das zweite Fenster wurde mit Andreas abgestimmt (`1581647193423487129`),
  unveränderte Quell-/Review-/Paketbindungen vor Öffnung erneut geprüft.
  Echte Socketzulassung ausschließlich für `10.6.0.0/24`, kein Identitätssimulator.
- Am 13. Dezember ab 12:33 UTC lieferte der neue Control-Bereich Seite und CSS
  vollständig mit HTTP 200 an den tatsächlichen VPN-Peer `10.6.0.2` aus.
  Andreas bestätigt den erfolgreichen Seitenaufruf (`1581650359925997660`).
  Damit ist der zuvor offene positive VPN-Lesetest bestanden; keine Aussage
  über einen bereits verfügbaren Trainings-/Variantenworkflow.
- Den temporären QA-Listener nach dieser Bestätigung vorzeitig sauber beendet;
  Port 8087 ist nachweislich geschlossen. Keine verbleibenden Channels,
  Socket-Map-Einträge, Dispatcher-Worker oder wartenden Requests, keine Fehler.
  Keine dauerhafte Unit oder Trainings-/Queue-/DB-Aktivierung.
- Tatsächlicher zweiter LAN-Host `10.10.1.20` und lokale LAN-Quelle wurden für
  Seite/Health/Eltern/Jobs abgewiesen, auch mit gefälschtem VPN-Header.
- AP9.1-Abschlussnachweis: `vpn-window2-20261213T122207Z/vpn-window-result.json`;
  enthält Bindungen an lokale Gates, echte VPN-Responses, Nutzerbestätigung und
  die überprüfte Bereinigung. Der erste erfolglose Teilnahmeversuch bleibt erhalten.
- AP9.2 Variantenformular und verbindliche Vorschau ist anschließend ausdrücklich
  beauftragt (`1581694199793975327`) und in Umsetzung; noch nicht abgenommen.
  Umfang und offene Gates: [AP9_DRAFT_PREVIEW.md](AP9_DRAFT_PREVIEW.md).
  Der gesamte AP9-Workflow ist nicht fertig.
- Live-Viewer `:8086` unverändert; kein Commit/Push, kein permanentes Deployment,
  keine AP9.3-/Trainings-/GPU-Freigabe.

Aktuelle gebundene Evidenz: `acceptance/ap91-20261211T124623Z/final-r5-20261213T084123Z/`.
Die folgenden Abschnitte halten den früheren Verlauf und fehlgeschlagene Versuche
fest; ihr damaliger Lauf-/Blockerstatus ersetzt diesen aktuellen Stand nicht.

## AP9.1 freigegeben und in Arbeit — 11. Dezember 2026

Andreas hat AP9.1 ausdrücklich beauftragt (`1580928491665367222`). Der getrennte
lesende Control-Bereich und vorgezogene Socket-Guard sind lokal implementiert;
**die vollständige Phase ist noch nicht abgenommen**. Details/Bediengrenzen:
[AP9_CONTROL_READONLY.md](AP9_CONTROL_READONLY.md).

- Separate gehashte Flask-/Flask-WTF-/Waitress-Umgebung, ohne Torch/NumPy;
  bisheriger Viewer und dessen VPN-only-Regel unverändert.
- Erste unabhängige Sicherheitsprüfung fand drei Blocker; diese wurden mit
  Regressionstests korrigiert. Das danach gefundene Admission-/Shutdown-Rennen
  LOGIC-02 ist inzwischen korrigiert und im dritten Review als behoben bestätigt.
- **LOGIC-03 behoben — 12. Dezember 2026:** Die zusätzliche Korrekturrunde war
  ausdrücklich bestätigt (`1581403531406090301`). Deterministischer RED-Test
  reproduzierte den verwaisten Queueeintrag nach Shutdown. Ein separater kurzer
  Task-Gate synchronisiert nun Schlusszustand und tatsächliches Dispatcherenqueue;
  nach Shutdown werden späte Aufgaben verworfen. Beide Reihenfolgen sind getestet.
- Unabhängiges Exact-Byte-Review der korrigierten Version: **PASS, keine offenen
  Sicherheits-/Logikblocker**,23Hashbindungen verifiziert. Auch die bestehende
  Service-Requeue-Interleaving-Probe endete ohne Queue/Threads/Channels/Requests.
- Aktuelle fokussierte Prüfung: **254 Tests bestanden, keine Skips**, mit
  Warnungen als Fehlern. Frisches R4-Wheel separat offline/hashgeprüft installiert;
  alle65Anwendungsdateien identisch, ohne Torch/NumPy/pytest. Neuer Browserlauf bei
  1440/390/320Pixeln prüfte je29Referenzwerte, gültigen CSRF bis phase_disabled und
  Screenshots von Seitenanfang/-ende. Private Loopbackbrücke beendet; keine echte
  VPN-Probe daraus ableiten. R3 bleibt Vorversionsnachweis vor LOGIC-03-Behebung.
- Der erste Vollsuitenlauf wurde vor weiteren Quelländerungen kontrolliert beendet;
  Logs unter `interrupted-full-attempt1/`, kein akzeptierter Gesamtsuitenbeleg.
  Der frische Core-Lauf ist nach999,17s vollständig beendet: **2573bestanden,
  44übersprungen,1Fehler**, keine Quelländerung während des Laufs. Fehler im
  unveränderten Bestandstest `test_actual_running_cancel_and_worker_exclusion`:
  Jobstatus cancelled und Runstatus failed stimmen; gespeicherte Fehlerkennung
  JobInterrupted bei Prozessstatus -9 statt erwarteter JobTerminated. Queue-,
  Worker-, Registrycode und Test sind bytegleich mit HEAD. Die unabhängige Diagnose
  ist abgeschlossen: der vorhandene TERM→KILL-Pfad darf bei ausbleibender rechtzeitiger
  Fehlerpersistenz korrekt JobInterrupted/cancelled speichern. Kontrollierte Probe
  reproduziert dies auch nach bereits erkanntem JobTerminated; die genaue historische
  Verzögerungsursache ist nicht bewiesen. Kein belegter AP9.1-Produktfehler.
  Erforderlich ist eine gesondert bestätigte Reparatur nur des Bestandstests mit
  strikt nachgewiesenem kooperativem und eskaliertem Abbruchpfad. Andreas hat diese
  reine Testreparatur ausdrücklich bestätigt (`1581591248878313604`). Sie ist nur
  in `tests/test_experiment_jobs.py` umgesetzt: native FIFO-Readerbereitschaft,
  strenge signal-/exit-/linkageabhängige Tupel, separate deterministische Tests
  für kooperative Persistenz und eskalierte Run-Zuordnung. Core-Modul67bestanden.
  Die Control-Testumgebung hatte vorher keine market-trader-Distribution registriert;
  nach echter Offlineinstallation des bereits geprüften R4-Wheels sind dort
  **321fokussierte Tests ohne Skips unter -W error bestanden**. Kein erfundenes
  dist-info, kein Produktcode-/Limitwechsel. Das unabhängige Testreview bestätigt
  die strengen Abbruchassertionen, fand aber zwei Hilfscode-Blocker: der FIFO-FD
  kann bei Cleanup-Ausnahme offenbleiben, und ThreadPoolExecutor.__exit__ kann
  trotz Futuretimeout unbegrenzt warten. Beide Hilfscodefehler sind korrigiert:
  unbedingtes FD-finally, unabhängig begrenzter Testowner und Fehlerpfadregressionen.
  Der anschließende Core-Modullauf zeigte noch das bisher nicht abgedeckte gültige
  Tupel aus gespeichertem JobTerminated plus späterem SIGKILL. `_settle_run` erhält
  bereits fehlgeschlagene Runrecords; der Prozess-Exit allein bestimmt nicht die
  gespeicherte Fehlerkennung. Ein gezielter deterministischer Persistenz-/KILL-
  Nachweis und die eng begrenzte dritte Tupelprüfung sind in derselben Datei
  ergänzt. Keine pauschale Fehler-Ausnahmeliste; Produktcode bleibt unverändert.
  Die ursprünglichen321/326Tests bleiben Vorversionsnachweise. Der endgültige
  Teststand prüft zusätzlich Signalverbot nach bereits erfolgtem Reap bei Ctrl-C;
  diese Lücke wurde per realem Kindprozess RED→GREEN nachgewiesen und geschlossen.
  Abschließende fokussierte Prüfungen: **73Core-Modultests und327kombinierte
  Control-Tests bestanden**, ohne Skips unter -W error. Vollständiges unabhängiges
  Testreview und ergänzendes Exact-Byte-Deltareview sind grün. Beide Vollsuiten
  laufen nun frisch/seriell gegen die eingefrorenen aktuellen Eingaben.
  Keine Produkt-/Friständerung, pauschale Fehler-Ausnahmeliste, Skips oder
  Wiederholen-bis-grün. Echte VPN-QA startet erst nach beiden grünen Vollsuiten;
  aktuell noch kein Listener. Der frühere Timeoutversuch bleibt nicht akzeptiert.
- Echte VPN-Positiv-/zweite-LAN-Negativprüfung am neuen Dienst steht aus. Andreas
  hat am12.Dezember einen **höchstens30Minuten laufenden lesenden QA-Listener nach
  grünen lokalen Prüfungen** bestätigt (privater Beleg `qa-authorization.json`).
  Diese Voraussetzung ist noch nicht erfüllt: Port8087 bleibt geschlossen.
  Keine dauerhafte Dienstinstallation.
- Keine Trainings-/Evaluationsläufe, keine GPU-Anbindung, keine Queue/DB,
  kein Staging/Commit/Push/Deployment. AP9.2 und spätere Funktionen bleiben aus.

Private Nachweise: `acceptance/ap91-20261211T124623Z/`. Erst nach erneutem grünem
Review, frischen passenden Suiten und echter VPN-Abnahme darf AP9.1 vollständig
als abgeschlossen markiert werden. Der folgende AP9.0-Stand bleibt historische
Abnahme dieses früheren Vertrags-/Testvorbereitungsschritts.

## AP9.0 lokal abgeschlossen — 11. Dezember 2026

Freigabe: Andreas, Discord `1580873825766215683`, ausdrücklich AP9.0.
**Geliefert ist der Vertrags-/Testvorbereitungsschritt, kein neuer Webdienst.**

### Artefakte

- [AP9_CONTROL_CONTRACT.md](AP9_CONTROL_CONTRACT.md): Frameworkentscheidung,
  VPN-/Host-/Origin-/CSRF-Grenze, private Elternfreigabe, schmale API,
  Einzelparameterregeln, Ressourcen/Quoten, Dateirechte, Workerübergabe,
  Idempotenz-/Crashvertrag, Rollbackziel und Freigabegrenzen.
- `specs/ap9_control_acceptance.json`: maschinenlesbarer Vertrag, Routen,
  Parameter, Grenzen, vorbereitete HTTP-Szenarien und spätere Abnahmematrix.
- `tests/test_ap9_contract_plan.py`: ausführbare statische Vertragsgates und
  synthetische reale AP5-Prerequisite-Tests; zukünftige HTTP-Tests sind bei
  fehlendem Control-Dienst ausdrücklich übersprungen.

### Wirklich geprüft

- Graphify-Abfrage vor Quellenprüfung; Graph nach neuem Testmodul aktualisiert.
  Codegraph2732Knoten/9603Kanten/104Communities; Dokumente nicht indexiert.
- Bestehende Queue-/Variantentests vor Änderungen: **78 bestanden**.
- Abschließender fokussierter Lauf mit dem neuen Vertragsmodul: **92 bestanden,
  16 übersprungen**, Exit0,72,14s. Kein vollständiger Gesamtsuitenlauf behauptet.
- Die16Skips sind ausschließlich zukünftige AP9.1-HTTP-Fälle: **keine bestandene
  HTTP-, Socket-, VPN-, Browser- oder Produktionsabnahme des neuen Dienstes**.
- Bestehende Elternartefakte vollständig über Registry/Manifest geprüft;
  Weight-Decay-Ableitung nur im Speicher, kein Job, keine Roh-CSV geöffnet.
- Reale LAN-Ablehnung am alten Viewer einschließlich gefälschtem VPN-Header
  bestätigt. Positive echte VPN-Evidenz stammt aus dessen früherer Abnahme am
  9.Dezember, nicht aus einem neuen Control-Dienst.
- Unabhängiger Queueaudit und anschließend unabhängiges Vertragsreview bestanden;
  Review: keine blockierenden Sicherheits-/Logikbefunde. Test-, JSON- und
  Vertragsbytes stimmen mit den geprüften SHA256 überein.

Wesentliche geklärte Lücken: AP5 dedupliziert Browseraufträge nicht; Quoten und
Workerlocks sind queue-lokal; Parent muss in der Zielregistry liegen; Dezimal-
No-ops brauchen numerischen Browservergleich; HTTP darf `work_jobs` auch nicht
zur Recovery aufrufen. Diese Lücken sind **nicht bereits implementiert behoben**,
sondern konkrete Gates für AP9.2/9.3.

### Vor dem nächsten Phasenabschluss verpflichtend ergänzen

Das unabhängige Review hat folgende nichtblockierende Folgepunkte festgehalten:

1. **AP9.1:** richtiger Origin + echter gültiger Framework-CSRF-Token muss den
   ausgeschalteten Mutationspfad erreichen (`phase_disabled`). Origin-negative
   Tests ebenfalls mit gültigem Token isolieren, damit fehlender CSRF-Token
   nicht versehentlich einen defekten Origin-Guard verdeckt. Unbekannte Entwürfe,
   Fehler-Envelopes/Codes, Cookieflags und CSP explizit testen. Alle dafür
   erforderlichen HTTP-Skips müssen vor AP9.1-Abnahme aufgelöst sein.
2. **AP9.1:** konkrete Framework-/Python-Versionen isoliert installieren und
   pinnen; Socket-Accept-Guard vor Handlerallokation, gebundene Puffer/Timeouts
   und echte VPN-/LAN-Grenze testen. Suchauszüge sind keine Framework-Abnahme.
3. **Vor AP9.2/9.3:** exakte begrenzte Response-Feldschemas, Cursorpagination und
   öffentliche reserved-/unresolved-Einreichungsantworten konkretisieren;
   vorhandene API-/Fail-closed-Entscheidungen nicht umdeuten.
4. **AP9.2/9.3:** statische Vertragsassertionen für alle Parentpins, Parameter-,
   Transport- und Aggregatquoten erweitern; semantische HTTP-/Crash-/Prozessprüfungen
   ersetzen diese Strukturprüfungen nicht. Admissioncallback, atomare Quote,
   erlaubte Workerumgebung und globale verwaltete Trainingslease implementieren
   und synthetisch verifizieren, ehe irgendein echter Submit aktiviert wird.

### Unverändert / nicht freigegeben

- Kein neuer produktiver Zustand unter `control-v1`, kein neuer Listener8087,
  keine installierten Frameworkpakete und keine Dienst-/Router-/VPN-Änderung.
- Keine Trainings-/Evaluationsläufe oder GPU-Verbindung. Bestehende Anwendung,
  bisherige Tests und alte Berichte/Elternartefakte unverändert.
- Kein Staging, Commit, Push oder Deployment. Vorbestehende Änderungen an
  `REPORT_VIEWER.md` und `deploy/market-trader-reports.service` bleiben unberührt.

Private Evidenz: `acceptance/ap90-20261211T090919Z/`, insbesondere
`prerequisites.json`, `tests-final.json`, beide Testlogs, Vorher-/Nachherinventar
und Abschlussreceipt; unabhängige Audit-/Review-JSONs zusätzlich im acceptance-
Wurzelverzeichnis. Nachweise bleiben außerhalb Git und Website.

**Nächster freizugebender Schritt: AP9.1 — begrenzter VPN-geschützter lesender
Control-Bereich.** Noch keine Formular-/Submit-/Workeraktivierung daraus ableiten.
