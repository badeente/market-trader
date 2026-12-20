# AP9.0 — verbindlicher Browser-/Worker-Vertrag

Stand: 11. Dezember 2026. **Umfang: Vertrag, Quellenprüfung und ausführbare Testvorbereitung.**
Freigabe: Andreas, Discord `1580873825766215683`. Keine Freigabe für AP9.1,
Trainingsläufe, GPU-Zugriff, Paketinstallation, Dienständerung, Deployment oder Git-Abschluss.
Der AP9-Plan bleibt maßgeblich; dieses Dokument konkretisiert dessen erste Phase.

**Netzwerk-Nachtrag vom 19. Dezember 2026:** Andreas hat in Discord
`1583901908647809155` direkten Heim-LAN-Zugriff zusätzlich zum VPN bestätigt.
Für die getrennte AP9.1-/AP9.2-Control-Implementierung gilt deshalb ausschließlich
die geordnete Liste `["10.6.0.0/24", "10.10.1.0/24"]`; als sicherer Legacy-/Rollback-
Modus bleibt `["10.6.0.0/24"]` zulässig und Transport-Factory-Default.
LAN-only, umgekehrte Reihenfolge, öffentliche/Loopback- oder beliebige andere,
breitere oder engere Netze sind keine gültigen Konfigurationen. Der Produktions-CLI
übergibt die exakt validierte App-Policy ausdrücklich an den Socket-Transport.
Dies ist keine Dienst-/Deployment-/Trainingsfreigabe. Bind `10.10.1.136:8087`,
Host-/Origin-/CSRF-Prüfungen, Limits und beide ausgeschalteten Ausführungsschalter
bleiben unverändert. Historische AP9.0-/VPN-only-Nachweise behalten Datum und Label;
sie beweisen keinen realen LAN-/VPN-Zugriff für die neue Policy. Die Matrix erhält
die LAN-Ablehnungsfälle HTTP-04/07/08 explizit im Legacy-Modus und ergänzt neue Fälle.

## 1. Entscheidungen ohne Zusatzinfrastruktur

- **Ein Operator über seine freigegebenen VPN-/Heim-LAN-Geräte.** Gesamter neuer
  Bereich nur für tatsächliche Socket-Quellen der oben gewählten exakten Policy;
  keine implizite localhost-Ausnahme,
  kein zusätzliches Konto, Login, SSO oder neuer Proxy. Forwarded-Header verleihen
  keine Rechte. Ein kompromittierter erlaubter VPN-/LAN-Client ist innerhalb der
  bewusst gewählten Vertrauensgrenze.
- **Eigenständiger Control-Prozess:** vorgesehen `http://10.10.1.136:8087/control/`.
  Seite und API haben dieselbe Origin. Port 8087 war bei AP9.0 unbenutzt; er wird
  jetzt weder geöffnet noch reserviert. Viewer `:8086` bleibt unverändert lesend.
  Ein einfacher Link zwischen beiden Seiten erfordert keinen neuen Proxy.
- **Frameworkentscheidung: Flask + Flask-WTF + Waitress.** Flask für begrenzte
  Formulare/JSON und sichere Templates, Flask-WTF für bestehenden CSRF-Mechanismus,
  Waitress statt Entwicklungsserver. Keine Benutzerverwaltungs-Erweiterung, kein
  Redis/Celery, keine zweite Trainingspipeline. Exakte geprüfte Versionen und
  Wheel-Hashes gehören in die getrennte Control-Umgebung bei AP9.1, nicht heimlich
  in die derzeit dependencyfreie Serving-/Core-Umgebung.
- **Privater Zustand:** eine SQLite-Datei für Entwürfe und Einreichungszuordnung,
  vorhandene AP5-Dateiqueue und bestehende Experiment-Registry. SQLite ist nur
  Steuerungszustand, kein Ersatz für Modell-/Jobartefakte.
- **CPU bleibt Referenz:** float64, ein Thread, bestehender Trainer/Simulator.
  Die GPU-Recherche und der Nobara-Rechner bleiben ausdrücklich zurückgestellt.

## 2. Geprüfte Grundlage und bewusst nicht gelieferte Funktionen

Graphify wurde vor Quellenprüfung konsultiert. Maßgeblich sind anschließend
`experiment_variants.py`, `experiment_jobs.py`, `experiment_registry.py`,
`experiment_job_worker.py`, `experiment_control.py` und ihre Tests; Dokumente sind
nicht im Codegraph indexiert.

AP5 liefert valide Ableitung, private Queue, native Limits, Status, Abbruch und
beaufsichtigte Unterprozesse. **Es liefert keine Browser-Idempotenz.** Zweimal
`submit_job` mit gleicher Metadatenkennung erzeugt zwei Jobs. Drei wartende Jobs
sind lokal zulässig; die Browserobergrenze zwei braucht einen eigenen Guard.
Der bestehende Workerlock gilt pro Queue, nicht automatisch für den ganzen Host.
Diese Unterschiede sind mit synthetischen Testartefakten sichtbar gemacht, nicht
als bereits behobene Eigenschaften dargestellt.

Historischer Stand vom 11. Dezember 2026: Der Live-Viewer lief unter dem bestehenden User; das effektive
`ExecStart` erlaubt nur `10.6.0.0/24`. Serverlokale LAN-Proben einschließlich
gefälschtem VPN-Header erhielten für `/`, `/healthz`, `/api/experiments` kein
HTTP-Inhalt. Die frühere echte positive VPN-Abnahme liegt unter
`acceptance/vpn-only-20261209T085048Z/`. **Ein neuer Control-Dienst ist damit nicht
abgenommen:** dafür ist ein eigener echter VPN-Test in AP9.1/9.5 erforderlich.

## 3. MLP-Elternfreigabe und unveränderliche Daten

Für **Lesen, Anzeige und spätere Implementierungstests**, nicht für neue Fits:

- Öffentliche ID: `mlp-reference-20261208`.
- Gespeicherter Lauf: `run-b85c5d750afe4c6cae7c592b9a36825a`.
- Config: `sha256:2b68dbbf3b5279865ecd59f06f92a9bdb64e9150cf6e94899227198f2599aa76`.
- Manifest: `sha256:8975998d1579d4685cda1e1fa9a5f88e486765300c47952234389820fbdb13f7`.
- Integritätsgeprüfter abgeschlossener v3-MLP: `[4,16,8,1]`, Lernrate `0.001`,
  Weight Decay `0.0001`, Batch128, max20Epochen, Seed0, Patience10,
  min_delta `0.000001`, CPU/float64/1Thread.

Eine private serverseitige Tabelle löst die öffentliche ID auf Originalregistry,
Run-ID und gepinnte Config-/Manifestidentitäten auf. HTTP akzeptiert keine Pfade.
Andere MLPS, CNNs, AP8-Studien oder frisch entstandene Runs werden nicht durch
bloße Auffindbarkeit automatisch als Eltern freigegeben.

**Wichtige AP5-Schnittstelle:** `parent_id` muss in der *Zielregistry* existieren.
Vor erstem später freigegebenem Submit wird deshalb eine vollständige verifizierte
Kopie dieses Elternlaufs atomar in eine neue private Arbeitsregistry übernommen.
Original und Kopie erneut prüfen; keine Hardlinks, kein Überschreiben des
Originals, kein neuer Fit. Die spätere Ableitung erfolgt gegen diese freigegebene
Kopie. Pin und Preview binden Original- und Kopieidentität. Eine solche Kopie ist
historische Referenz, kein frischer Vergleichslauf und kein Ressourcenverbrauch
für Training. Der Import wird in AP9.3 umgesetzt; AP9.0 hat ihn nicht durchgeführt.

Daten/Features/Lookback/Horizont/Kosten bleiben fest. Training2021–2023 und
Entwicklung/Checkpoint2024; die bestehende CSV kann strukturell2025 enthalten,
aber2025 wird vor Features/Training/Scoring ausgeschlossen. Kein neues2025-Scoring;
2025 ist nach AP8C nicht mehr unberührt. AP9.0 öffnet keine Roh-CSV.

## 4. Browservertrag

Normative maschinenlesbare Ergänzung: `specs/ap9_control_acceptance.json`.
Alle folgenden Routen sind **spezifiziert, nicht vorhanden**. Prefix:
`/control/api/v1`. Die HTML-Seite liegt unter `/control/`, Health unter
`/control/healthz`. Auch Assets, Health und Fehler unterliegen Netzwerk-/Host-Grenze.

- `GET /parents`: begrenzte Liste freigegebener öffentlicher IDs mit Label,
  sichtbaren erlaubten/festen Einstellungen und Integritätsstatus; keine Pfade.
- `POST /drafts`: exakt `parent_id`, `name`, `hypothesis`, `changes`.
  Neue unveränderliche Entwurfsrevision; Erfolg201. Kein Job und kein Fit.
- `GET /drafts/{draft_id}`: sichtbare Vorschau mit Referenzwert, genau einem Diff,
  Budget, Kontext, Ablaufzeit und `review_sha256`. Kein stilles Aktualisieren.
- `POST /jobs`: exakt `draft_id`, `review_sha256`, `acknowledged` (nur echtes
  JSON-true), `idempotency_key` (kanonische UUID4). Erfolg202 erst mit dauerhaft
  verknüpftem Job. Wiederholung desselben bestätigten Inhalts200 mit derselben
  Job-/Einreichungszuordnung. Kein Workerstart im Request.
- `GET /jobs` / `GET /jobs/{job_id}`: paginierte erlaubte Projektion; Zustand,
  Zeitstempel, Budget, tatsächliche Laufzeit/CPU wenn vorhanden, Abbruchwunsch,
  öffentliche Ergebnisreferenz. Keine Rohlogs, Pfade oder Tracebacks.
- `POST /jobs/{job_id}/cancel`: leeres JSON-Objekt, identische Schutzprüfungen;
  queued wird cancelled, running bekommt cancel_requested. Terminaler Zustand
  bleibt erhalten. Kein behaupteter Sofortabbruch eines noch laufenden Prozesses.
- `GET /jobs/{job_id}/result`: nur gültiges abgeschlossenes Ergebnis in AP9.4;
  vorher409 `result_not_ready`. Fehler-/Abbruchläufe sind keine Vergleichskandidaten.

JSON-Antworten: `{"data": ...}` oder `{"error":{"code":"...","message":"..."}}`.
Fehler400 für Syntax/Typen/Host,403 für Quelle/Origin/CSRF,404 für unbekannte
öffentliche IDs/Routen,409 für veralteten Kontext, abgeschaltete Phase,
Idempotenzkonflikt oder noch nicht fertiges Ergebnis,413 für Größenlimits,415
für nicht unterstützten Inhaltstyp,422 für fachlich ungültige Werte,429 für
Quote. Fehlender/verlorener Schlüssel wird nicht durch einen neuen ersetzt.

AP9.1 liefert nur lesende Control-/Eltern-/Entwurfsanzeige. Mutationen bleiben
abgeschaltet; Sicherheitsprüfungen gehen dem Phasenfehler voraus. `GET /jobs`
antwortet in diesem Stadium409 `phase_disabled`. Nicht vorhandene Entwurfs-IDs
liefern404; es gibt noch keine automatisch erzeugten echten Entwürfe.

### Parameter und Entwurfsgrenzen

Genau ein wissenschaftliches Änderungsfeld, Metadaten zusätzlich:

- `model.learning_rate`: endlicher Dezimalstring, `0.00001` bis `0.01`.
- `model.weight_decay`: endlicher Dezimalstring, `0` bis `0.1`.
- `model.max_epochs`: echter Integer1–20.
- `model.batch_size`: echter Integer aus32/64/128/256.
- `model.layers`: exakt `[4,8,4,1]`, `[4,16,8,1]` oder `[4,32,16,1]`;
  jedes Element echter Integer, keine bool- oder float-Aliase.

Oberfläche darf Dezimalkommas normalisieren; das JSON enthält eindeutige
Dezimalstrings ohne Tausendertrennzeichen. Der Server validiert unabhängig davon
und vergleicht Dezimalwerte *numerisch*: `0.00010` ist keine Änderung zu `0.0001`.
Kein NaN/Inf, bool als Zahl, No-op, mehrdeutiges Komma, Zusatzfeld oder manipuliertes
festes Feld. Ein übernommener Wert außerhalb der Auswahl wird nicht ersetzt,
sondern macht den Entwurf mit verständlichem Grund unzulässig.

Name1–100 und Hypothese1–500 Unicode-Zeichen, nicht nur Leerzeichen, keine
Steuerzeichen. Texte escapen, nie als HTML/JS übernehmen. Entwürfe max15Minuten
und höchstens20 gleichzeitig. SQLite-Eingaben parameterisieren. Protokollierte
Kennungen und öffentliche Fehlercodes statt Requestbody/Tokens/Geheimnissen.

Vorschau bindet serverseitig: Parent-/Kopiehashes, kanonische Config und Diff,
Quellidentität aus vorhandener Deklaration, Code-/Dependency-/Runtimeidentität,
Vergleichssignatur, Budget und Vertragsversion. Vor Submit erneut prüfen.
Änderungen verlangen eine neue Vorschau und Bestätigung; kein stiller Rebase.
Der Digest ist eine Inhaltsbindung, kein Ersatz für CSRF oder Benutzerrechte.

## 5. Browser- und Transportgrenze

- Exakte zulässige Origin aus privater Konfiguration, einschließlich Schema/Port;
  exakter Host, keine Wildcards. POST erfordert diese Origin **und** gültigen
  Flask-WTF-Token im `X-CSRFToken`-Header. Fehlende/`null`/fremde Origin abweisen.
  Kein Referer-Fallback und kein permissives CORS in dieser engen Einzelbrowser-API.
- CSRFProtect global aktiv, keine Mutationsausnahme. Token max30Minuten. Schlüssel
  persistent in eigentümergeprüfter0600-Datei außerhalb Repo/Webroot, nicht in
  URL/Logs oder Gateway-Providerkonfiguration. Rotation invalidiert Browserzustand,
  nicht die dauerhaft gespeicherten Jobzuordnungen. Keine neue eigene Kryptografie.
- Cookie host-only, HttpOnly, SameSiteStrict, Path `/control/`, kein Domain-Attribut.
  **Secure=false wegen des bewusst verwendeten HTTP:** Secure-Cookies würden über
  diese Adresse nicht funktionieren. Das Cookie ist kein zusätzliches Login.
  Kein HSTS/HTTPS-Versprechen; VPN endet gegebenenfalls am Router. Keine Abhängigkeit
  von Fetch-Metadata-Headern, die über private HTTP-Adressen fehlen können.
- Cache-Control no-store; CSP self, keine fremden Skripte/CDNs, keine Inline-Skripte,
  frame-ancestors none, form-action self, base-uri none, nosniff. Produktionsdebug
  und Tracebackausgabe aus. Skripte lesen den Frameworktoken aus einer Meta-Angabe.
- Body und gesamte Header jeweils max8192Bytes, max16Verbindungen,2HTTP-Threads,
  begrenzte Puffer und Idle-Timeout. Nur begrenztes JSON UTF-8 für Mutationen;
  doppelte JSON-Schlüssel, nichtfinite Werte und ambivalentes HTTP-Framing ablehnen.
- Kein ProxyFix, kein vertrauter Proxy und keine Quelle aus HTTP-Headern.
  **Prüfung der exakten Netzwerk-Policy vor HTTP-Handler-/Workerallokation**, nicht erst nach unbegrenztem
  Buffering. AP9.1 muss dafür einen mit der konkret gepinnten Waitress-Version
  geprüften Socket-Accept-Guard nutzen und Ablehnung ohne Handler nachweisen.
  Ein Flask-before_request-Guard allein erfüllt diese Transportgrenze nicht.
  Kein Livebetrieb, wenn dieser Nachweis fehlt; ggf. Frameworkentscheidung neu
  prüfen, statt stillschweigend nur die spätere WSGI-Prüfung zu liefern.

## 6. Dateirechte und kontrollierte Workerübergabe

Vorgesehene neue private Wurzel `var/market-trader/control-v1/` mit `state.sqlite3`,
`queue/` und `runs/`;0700-Verzeichnisse,0600-Dateien, umask077, keine Symlinks,
Eigentümerprüfung. Nichts davon wird jetzt als produktiver Zustand angelegt.

Control und AP5-Controller laufen unter demselben bestehenden User (aktuell
UID1001). AP5 akzeptiert keine beliebigen anderen Eigentümer; kein root, keine
neuen Gruppenrechte und keine Aufweichung der Prüfungen. Prozesse/venvs trennen
Abhängigkeiten und Lebenszyklus, **nicht** bösartigen Code unter derselben UID.
Die bestehende Website wird nicht durch neue Schreibfunktionen erweitert.

Control hat kein Torch/NumPy und startet keinen Trainer. Eine getrennte, beaufsichtigte
Worker-Einheit verwendet den fest konfigurierten Trainingsinterpreter und die
vorhandene AP5-Funktion; weder Pfad noch Kommando kommt aus HTTP. Pro Drain genau
max_jobs1 und ein endliches Gesamtbudget. Kein unbegrenzter Daemon ohne eigene
Abnahme. Browser schließen/VPN verlieren beendet oder wiederholt einen Job nicht.

Browserbudget exakt Wall300s, CPU180s, Adressraum4096MiB und max20Epochen;
max2wartende einschließlich reservierter Einreichungen, max1aktiver Job.
CPU-Hardlimit darf zum Aufräumen181s sein, erfolgreicher Verbrauch muss unter
180s liegen. Kein physisch reservierter4GiB-RAM und keine prozentuale Fortschritts-
oder GPU-Auslastungsbehauptung. Jeder normale MLP-Job berechnet zusätzlich eine
Ridge-Kontrolle; beide sichtbar benennen.

Weitere feste V1-Quoten: höchstens20neue bestätigte Einreichungen pro UTC-Tag,
30Mutationsanfragen pro Minute insgesamt,1000dauerhafte Einreichungszuordnungen,
10GiB gesamte neue Control-Arbeitswurzel und mindestens2GiB freier Platz auf dem
Dateisystem vor neuer Aufnahme. Keine automatische Löschung von Idempotenzdaten;
bei voller Quote geschlossen bleiben und gezielte Archivierungsentscheidung
verlangen. Tages-/Speicherquoten sind keine Trainingsfreigabe: das spätere reale
AP9.5-Abnahmebudget bleibt separat auf höchstens2MLP-Fits begrenzt. Gleiche bereits
gespeicherte Einreichung zuerst auflösen; ihre Wiederabfrage verbraucht weder neuen
Jobslot noch Tagesbudget. Ein begrenzter Transport-/Request-Rate-Guard darf dennoch
429 liefern, darf aber nie einen zweiten Job anlegen. Nur neue Zuordnungen zählen
gegen die dauerhafte Kapazität. Statusseite paginiert höchstens100Einträge; keine
unbeschränkte Rohhistory-/Artefaktprüfung für jede HTTP-Anfrage.

**Globalität:** AP5 sperrt nur seine Queue. Der spätere AP9-Workeradapter benötigt
zusätzlich eine gemeinsame hostweite Trainingslease für alle verwalteten
Einstiegspunkte und unverwechselbare Queue-Zuordnung. Kein paralleler Legacy-
Worker oder manuelles Training während AP9-Jobs. Direkte Aktionen desselben Users
außerhalb dieses Betriebsvertrags sind nicht technisch weggesandboxed. Der neue
Worker startet erst nach Prüfung/Reconciliation dieser Voraussetzung.

## 7. Dauerhafte Idempotenz und Crashzustände

Das neue Ledger verwendet SQLite-Transaktionen, UNIQUE(idempotency_key), begrenzte
Lockwartezeit und synchronous=FULL. Inhalt und Freigabe werden vor jeder
Filesystem-Allokation dauerhaft als Intent gespeichert. Gleicher Schlüssel mit
anderem Inhalt409; mit gleichem Inhalt dieselbe Zuordnung. Kein automatisches
Löschen dieser Zuordnungen in V1, auch nicht nach Abbruch/Fehler.

**Benötigte AP9.3-Erweiterung:** AP5-submit braucht einen rückwärtskompatiblen
Allokationscallback, der die exklusiv beanspruchte job_id *vor* Veröffentlichung
von queued/config in das Ledger bindet, analog zum bestehenden run-Allokationshook.
Metadaten allein sind kein Callback und keine Exactly-once-Garantie. Der Callback
sowie Stopp/Reconciliation unvollständiger Allokationen werden zuerst synthetisch
getestet. Ohne diese Brücke bleiben Submit und Worker deaktiviert.

Die zweier Queuequote muss in derselben vorhandenen AP5-Queue-Kritischen-Sektion
wie die Allokation gelten (schmale rückwärtskompatible Admission-Erweiterung).
Nicht `list_jobs` prüfen und später ungeschützt submitten; die bestehende Queue-
Dateisperre auch nicht außen öffnen und dann rekursiv die öffentliche AP5-API
aufrufen: dies kann sich selbst blockieren. Alle unterstützten Schreiber auf die
kanonische AP9-Queue müssen denselben Guard verwenden; direkte Legacy-CLI-Aufnahme
dorthin ist sonst ausgeschlossen. Separate Admission-/SQLite-Wartezeiten begrenzen;
HTTP besitzt niemals den Workerlock. Lockreihenfolge und Callbacktransaktion in
AP9.3 mit konkurrierenden Schreibern und Crashpunkten konkret testen.

Status/HTTP dürfen auch zur Fehlerbehebung **nie `work_jobs`** aufrufen: dessen
Recovery kann anschließend Jobs abarbeiten. Recovery und Reconciliation mit
Ausführungsrechten bleiben beim getrennten begrenzten Controller. Dessen minimale
Environment-Allowlist wird beim Start aufgebaut, denn AP5 kopiert dessen Umgebung
in den Child. Keine Gateway-/Modellprovider-Schlüssel, Google-/Broker-Credentials,
CSRF-Geheimnisse oder frei übernommenes PYTHONPATH weiterreichen. Der festgelegte
Trainingsinterpreter muss daher der Interpreter des Controllers selbst sein.

Zustände: reserved → allocating → queued → laufender/terminaler AP5-Zustand.
Ein nicht eindeutig rekonstruierbarer allocating-Zustand wird öffentlich als
unterbrochen/unaufgelöst gezeigt, blockiert den Worker und wird **nicht erneut
alloziert**. Ein vollständig verifizierter bereits publizierter Job wird unter
seiner bestehenden ID übernommen. Teilverzeichnisse erhalten keine gültige
Jobanzeige und werden nicht als queued verarbeitet. Kein stilles Löschen.

Reconciliation vor erster Ausführung und nach jedem Neustart; jede ausführbare
Queue-ID muss genau einem dauerhaft bestätigten Intent zugeordnet sein. Absturz
zwischen Intent, Callback, Queuepublication, Antwort und Workerclaim wird getestet.
Doppelklick und Antwortverlust erzeugen in gesunden Pfaden genau einen Job; bei
unauflösbarem Speicher-/Stromausfall hat **kein Doppeltraining** Vorrang vor
Fortsetzung. Kein verteiltes atomisches Exactly-once-Versprechen für SQLite plus
Dateisystem. Bewusst neuer Versuch bedeutet neue ID und neue Budgetbestätigung.

Die Admission-Erweiterung muss auch die Queuewurzel nach neuer Jobverzeichnis-
Allokation synchronisieren und vollständige Recordpublication vor Bestätigung
prüfen. Ein kaputtes oder fehlendes job.json blockiert Reconciliation statt eine
erneute Allokation auszulösen. Eventzeilen sind Diagnose, nicht die alleinige
Wahrheit: Status kann schon dauerhaft geändert sein, obwohl ein späteres Event-
Append scheitert. Ein verifiziert fertig committeter Run gewinnt gegen einen spät
beobachteten Abbruchwunsch; cancel_requested bedeutet nicht zwingend cancelled.

## 8. Vergleiche, Phasen- und Abnahmegrenzen

Der historische Elternlauf ist kein frisch unter neuer Software gerechnetes A/B.
Git-/Code-/Dependency-/Runtimeabweichungen bleiben sichtbar und dürfen nicht aus
Signaturen entfernt werden. Bei inkompatiblen Bedingungen keine Gewinner-Rangfolge.
Eine frische Referenz plus Variante braucht eine ausdrücklich angezeigte und
separat freigegebene Zusatzrechnung, nie einen versteckten zweiten Fit.

Testaufruf jetzt (separate Review-Umgebung):

```sh
python -m pytest -q -rs tests/test_ap9_contract_plan.py \
  tests/test_experiment_variants.py tests/test_experiment_jobs.py
```

Das neue Testmodul prüft den maschinenlesbaren Vertrag, echte vorhandene
AP5-Ableitung/Queue auf **synthetischen** Eltern sowie demonstrierte fehlende
Web-Guards. Zusätzlich sind die AP9.1-HTTP-Szenarien gegen die künftige Factory
`market_trader.control_web.create_app(config)` ausführbar vorbereitet. Solange die
Factory fehlt, werden sie ausdrücklich **übersprungen**, nicht als bestanden
gezählt. Factorykonfiguration und Testfälle stehen in Testmodul/JSON; TESTING darf
leere synthetische Elternlisten zulassen, aber keine produktiven Guards abschalten.
Diese In-process-WSGI-Fälle ersetzen weder echte Socket-/VPN- noch Browserprüfung.

Die weiteren Szenarien BODY/SEC/DRAFT/SUBMIT/LIFE/RESULT/BROWSER/FIT/DEPLOY/USER
sind mit Phase, Testart und überprüfbarem Soll im JSON inventarisiert. Ihre späteren
Runner/Implementierungen sind **noch offen**, nicht durch Inventarvalidierung
abgenommen. Kein echtes Training, GPU-Test oder neues Finaltestresultat jetzt.

## 9. Rollbackziel und Freigabepunkte

- Ziel bleibt der unveränderte installierte Viewer samt bestehender Unit,
  `30-vpn-only.conf`, Releasepointer und allen bisherigen Reports/Registern.
  AP9.0 hält Vorher-Hashes, PID und effektive Unit privat fest.
- Vor späterem Rollout exakte Unit-/Wheel-/Pointer-Backups und Restore-Anweisung
  erzeugen. Control/Worker separat deaktivierbar; nie die VPN-Sperre entfernen.
- Bei Rücknahme zuerst neue Submits sperren, Workerclaim verhindern, aktiven Job
  über seinen Besitzer kontrolliert stoppen oder auslaufen lassen, Zustand sichern;
  Control/Worker stoppen. Keine Queue löschen, keine neue Referenzrechnung und kein
  automatisches Requeue nach Wiederanlauf. Viewer muss ohne Control weiterlaufen.
- Fehlgeschlagene Aufnahme/Datei-/Reconciliation-Prüfung bedeutet geschlossen
  bleiben. Deployment und Rollback werden synthetisch/auf temporären Diensten
  geprüft, ehe produktive Dienste geändert werden dürfen.

Nächste gesonderte Freigabe ist **AP9.1: begrenzter lesender Control-Bereich**.
AP9.2 Formular, AP9.3 Queueadapter/Worker, AP9.4 Vergleich und AP9.5 Rollout bleiben
getrennt. Für reale AP9.5-Abnahme vorgeschlagen max2neueMLP-Fits plus2Ridge-Kontrollen;
kein Versuch wird automatisch ersetzt. Commit/Push ist ebenfalls nicht erfolgt.

## 10. Evidenz und Quellenlage

AP9.0-Nachweise unter privater `acceptance/ap90-20261211T090919Z/`:
Baseline-/Unverändertheitsinventar, reale alte Viewerpolicy, Elternprüfung ohne
CSV-Zugriff, Testausgaben und unabhängige Quellen-/Vertragsprüfung. Diese Nachweise
sind weder öffentlich auszuliefern noch in Git zu übernehmen.

Offizielle Suchauszüge konsultiert: Flask Deployment/Waitress und Security,
Flask-WTF CSRFProtect, Waitress Argumente, OWASP CSRF Prevention. Direkter Abruf
wurde mit403 abgewiesen; der alternative Browser konnte wegen fehlender libatk
nicht starten. Deshalb keine Behauptung vollständiger Live-Dokumentenlektüre oder
bereits getesteter neuer Frameworkversion. Die gefundenen offiziellen Auszüge
sind privat gespeichert; genaue Versionen/Verhalten werden erst in AP9.1 praktisch
validiert. Keine Hermes-/Browserinstallation zur Umgehung dieses Nebenblockers.

```text
https://flask.palletsprojects.com/en/stable/deploying/waitress/
https://flask.palletsprojects.com/en/stable/web-security/
https://flask-wtf.readthedocs.io/en/latest/csrf.html
https://docs.pylonsproject.org/projects/waitress/en/latest/arguments.html
https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html
```
