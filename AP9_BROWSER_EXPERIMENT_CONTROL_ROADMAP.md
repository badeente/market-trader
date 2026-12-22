# AP9 – MLP-Experimente im Browser

## Vorrangige Fortschreibung — 22. Dezember 2026

Andreas hat die offenen lokalen AP9.4-Abnahmepunkte beauftragt
(`1584894596716961843`). Reparierter Ergebnis-/HTTP-Stand frisch seriell geprüft:
Core2679 bestanden/61 Skips, Control3205 bestanden/26 Skips, je148 bestandene
Subtests, Exit0; alle Pflichtmodule ungeskippt.299 Eingaben/14 Prüfhelfer identisch,
unabhängiges Quell-/Gatereview ohne offene Befunde. Frisches privates Offline-Wheel
mit77 bytegleichen Appdateien; tatsächlicher Browser1440/390/320 mit exakter
Owner-/Bridge-/Node-Bindung an Paket-, Installations- und Quellbytes.

Die lokale Abschlussbilanz ist erst mit positivem Dokumentationsreview und
finalem Integritätsreceipt wirksam: `closure-review.json`/`closure.json` unter
`acceptance/ap94-final-20261222T112727Z/`. Einzelheiten und Grenzen: `AP9_STATUS.md`.
Optionale Web-/Trainings-/NumPy-Skips sind keine Trainingsabnahme. Keine persönlichen
VPN-/Handytests, kein neuer Forschungsfit, Deploy, Commit/Push oder Dauerworker.
AP9.5/AP9.6 bleiben separate, nicht beauftragte Schritte.

**Aktuelle Netzfreigabe:** genehmigtes Heimnetz10.10.1.0/24 **plus** VPN10.6.0.0/24,
keine weiteren Netze und kein implizites localhost. Viewer bleibt read-only und
unverändert; Port8087 ist geschlossen. Die folgenden ursprünglichen VPN-only-
Planungsentscheidungen und älteren AP9.4-Sperr-/Grünnotizen sind historisch und
werden durch diese Fortschreibung nicht als aktuelle Deployfreigabe ausgelegt.

---

**Status:** Planungsentwurf, 8. Dezember 2026. Andreas hat die Erstellung dieses Plans in Discord `1579912987966312469` angefragt, nicht dessen Umsetzung freigegeben. Keine neue Trainings-, Infrastruktur-, Git- oder Deployment-Freigabe entsteht durch dieses Dokument.

**Fortschreibung — 11. Dezember 2026:** Andreas hat anschließend ausdrücklich AP9.0 beauftragt (`1580873825766215683`). Dieser Vertrags-/Testvorbereitungsschritt ist lokal abgeschlossen: [AP9_CONTROL_CONTRACT.md](AP9_CONTROL_CONTRACT.md), maschinenlesbare Matrix `specs/ap9_control_acceptance.json`, ausführbare Prerequisite-/HTTP-Vertragstests und [AP9_STATUS.md](AP9_STATUS.md). 92 fokussierte Tests bestanden, 16 zukünftige HTTP-Fälle ausdrücklich übersprungen; unabhängiges Vertragsreview ohne Blocker. Das ist keine Implementierung/Freigabe von AP9.1, kein neuer Dienst, kein Training oder Deployment und kein Git-Abschluss. Der obige Planungsstatus beschreibt den ursprünglichen Auftrag vom 8. Dezember.

## 1. Ziel und Abnahme aus Nutzersicht

### Verbindliche Vereinfachung — 9. Dezember 2026

Andreas hat in Discord `1580144187590836246` festgelegt: **Die gesamte Website ist nur über seine freigegebenen VPN-Zugänge erreichbar.** Die VPN-Schlüssel verwaltet er selbst. Version 1 braucht deshalb kein zusätzliches Web-Login, keine Benutzerverwaltung, kein SSO und keinen neu aufzubauenden HTTPS-/Login-Proxy. Schutz gegen fremdausgelöste Browseraktionen, erlaubte Parameter, Idempotenz und Ressourcenlimits bleiben erforderlich.

Die bestehende lesende Website wurde bereits auf ausschließlich `10.6.0.0/24` umgestellt. Zugriffe aus dem LAN wurden lokal und vom zweiten LAN-Host abgewiesen; nach der Umstellung wurden erfolgreiche echte VPN-Aufrufe mit `10.6.0.4` im Dienstlog beobachtet und von Andreas bestätigt. Beleg: private `acceptance/vpn-only-20261209T085048Z/`. Dies ist keine Freigabe zur Implementierung des Trainings-Control-Dienstes.

Die Zugangskontrolle verwendet die tatsächliche Socket-Quelladresse, keine vom Client behaupteten Forwarded-Header. Der private Listener bleibt auf `10.10.1.136:8086`; geändert ist die HTTP-Zulassung, nicht die Router-/Port-Firewall. VPN-Zulassung wird als Gerätezugang vertraut, nicht als zusätzliche benannte Web-Benutzeridentität. Ein kompromittierter erlaubter VPN-Zugang liegt innerhalb dieser bewusst gewählten Vertrauensgrenze.

Andreas kann vom Handy oder Desktop aus eine bestehende MLP-Referenz auswählen, erlaubte Parameter als neue Variante ändern, einen begrenzten Lauf starten, den Status verfolgen oder abbrechen und anschließend den Unterschied verstehen – ohne Terminal und ohne den Agenten als notwendigen Zwischenschritt.

Zielablauf:

**Referenz wählen → „Als Variante verwenden“ → Parameter ändern → Änderungen/Budget bestätigen → starten → Status verfolgen → direkt vergleichen.**

Ein erfolgreicher Meilenstein ist dieser eigenständig nutzbare Ablauf, nicht ein profitables Modell. Abgeschlossene Referenzen und Studien bleiben unverändert.

## 2. Vorhandene Grundlage und echte Lücken

- AP5 bietet bereits validierte MLP-Varianten, unveränderliche Pläne, eine begrenzte lokale Job-Queue, Status/Abbruch und Vergleichsergebnisse. Siehe `AP5_EXPERIMENT_CONTROL.md`.
- Relevante bestehende Module: `experiment_config.py`, `experiment_variants.py`, `experiment_control.py`, `experiment_jobs.py`, `experiment_job_worker.py`, `experiment_registry.py`, `workbench_data.py`.
- Der aktuelle Viewer ist absichtlich lesend: keine Anmeldung, HTTP statt HTTPS, keine Trainings-/Mutationsendpunkte. Seine bisherige Netz-/Datei-Zugriffsgrenze darf nicht beiläufig aufgeweicht werden. Siehe `REPORT_VIEWER.md`.
- Die vorhandene Variantenfunktion weist CNN-Eltern ausdrücklich ab; die AP7-CNN-Policy ist festgelegt. Eine allgemeine CNN-Parameteroberfläche existiert noch nicht.
- Der praktische MLP-Weight-Decay-Vergleich vom 8. Dezember zeigt die gewünschte Darstellung: lesbare Referenz-/Variantenkarten, gemeinsame Kurven, Monatsvergleich und konkrete Signalunterschiede. Andreas hat diese Darstellung positiv bestätigt. Der Vergleich wurde aber über den Agenten/CLI gestartet, nicht selbstständig im Browser.
- AP8A/B/C sind Forschungsstudien. Ihre sichtbaren Berichte bedeuten nicht, dass alle Studien als beliebig bearbeitbare Eltern oder im vorhandenen AP2–AP7-Auswahl-API integriert sind.

Graphify wurde für die verwandten Konfigurations-/Varianten-/Queue-/Viewer-Module konsultiert. Der Codegraph dient der Navigation, deckt Dokumente nicht ab und beweist keine Laufzeitsicherheit. Vor Implementierung sind aktuelle Quellen, Tests und Dienstkonfiguration erneut zu prüfen.

## 3. Umfang der ersten Version

### Enthalten

- Ein Operator: Andreas über seine zugelassenen VPN-Geräte. Kein zusätzliches Website-Konto, keine Registrierung oder Mehrbenutzerverwaltung.
- Auswahl ausdrücklich freigegebener, integritätsgeprüfter MLP-Eltern über öffentliche IDs, nicht Dateipfade.
- Neue Entwürfe mit Name, kurzer Hypothese und sichtbarem Parameter-Diff.
- Servervalidierte Parametereingabe mit verständlichen deutschen Feldnamen und kurzen Erklärungen.
- Ressourcenbestätigung, begrenzte Einreichung, Jobstatus, Abbruch, lesbare Fehler und Ergebnisvergleich.
- Vorhandene Queue, Modellpipeline und Buchhaltung weiterverwenden; kein zweiter Trainer oder Simulator.
- Eine neue private Arbeits-Registry statt Schreibzugriff auf abgenommene Studiensammlungen.
- Mobilbedienung bei 390 und 320 Pixel sowie Desktop; keine Pflicht zu horizontalem Scrollen für die wichtigsten Ergebniswerte.

### Nicht enthalten

- CNN-Varianten, automatische Parametersuchen, GPU-/Cloud-Jobs, Broker oder Live-Trading.
- Beliebige Datenuploads, Quellpfade, Python-/Shell-Befehle, frei eingetragene Modellklassen oder Architektur-JSON.
- Freie Wahl von Trainings-/Finaltest-Zeiträumen oder Ausführung auf 2025.
- Überschreiben/Löschen abgeschlossener Runs und Modellartefakte.
- Automatische Veröffentlichung aller privaten Artefakte oder Rohlogs.
- Vollständige Migration historischer AP8-Studien in eine neue Registry-/API-Version.

## 4. Parameterkonzept

Die folgenden Bereiche stammen aus dem vorhandenen MLP-Konfigurationsvertrag; die erste Browserfreigabe soll enger sein als der maximal mögliche CLI-Umfang.

### Standardformular

- **Lernrate (`model.learning_rate`):** vorhandener Bereich 0,00001–0,01; Referenzwert übernehmen, Eingabe zusätzlich serverseitig prüfen.
- **Regularisierung (`model.weight_decay`):** vorhandener Bereich 0–0,1; Referenzwert übernehmen. Der erprobte Vergleich 0,0001 → 0,001 ist eine Bedienungsdemo, kein empfohlener Optimalwert.
- **Maximale Epochen (`model.max_epochs`):** für die erste Browserversion vorgeschlagen 1–20, obwohl das vorhandene Schema mehr zulässt.
- **Batchgröße (`model.batch_size`):** zunächst Auswahl 32, 64, 128 oder 256 statt beliebiger Zahlen; alle liegen im vorhandenen zulässigen Bereich.
- **Netzgröße (`model.layers`):** zunächst feste Vorschläge `[4,8,4,1]`, `[4,16,8,1]`, `[4,32,16,1]`. Die Eingabe-/Ausgabeform bleibt gleich; kein frei konfigurierbarer Netzwerkbaukasten.

Ein übernommener Elternwert außerhalb der Browserauswahl wird nicht stillschweigend ersetzt: verständlich anzeigen und entweder eine explizite freigegebene Änderung verlangen oder den Elternlauf für diesen Umfang ablehnen.

### Zunächst fest bzw. später erweitert

- Seed, Patience und `min_delta` zunächst vom Elternlauf übernehmen und sichtbar anzeigen. Erweiterte Bearbeitung erst als ausdrücklich abgenommenes Folgeinkrement.
- Daten, Features, Lookback, Horizont, SMA-Kontrolle und Kosten zunächst fest.
- Eine spätere Einstiegsschwelle gehört in „Handelsregel“, nicht „Modelltraining“; keine Behauptung, sie könne im heutigen allgemeinen Jobweg automatisch ohne neues Fitten geändert werden.
- Spätere Änderungen von Daten/Zielen/Bedingungen müssen als solche markiert werden und dürfen keine scheinbar faire Rangliste erzeugen.

Standardmäßig eine wissenschaftliche Einstellung pro Variante ändern. Mehrfachänderungen nicht heimlich verhindern oder erlauben: für Version 1 explizit nur ein Änderungsfeld; eine Netzgrößenvoreinstellung zählt als das eine Feld `model.layers`. Namen/Hypothese sind Metadaten, keine wissenschaftlichen Parameter.

Deutsche Dezimalkommas dürfen in der Oberfläche akzeptiert werden; der Server erhält einen eindeutig normalisierten Dezimalwert. NaN, Unendlich, boolesche Zahlenersatzwerte, zusätzliche Felder und manipulierte feste Einstellungen werden abgewiesen. Ein neuer Name allein ist kein Variantenexperiment.

## 5. Architektur und Sicherheitsgrenze

Vorgeschlagene Struktur, vor Implementierung in AP9.0 festzulegen:

```text
Browser
  → vorhandenes VPN + explizite Quellnetz-Zulassung für die ganze Website
  → schmaler Control-Webdienst ohne Trainingsframework
  → validierte Entwürfe / feste Submit-, Status- und Abbruchoperationen
  → vorhandene private Queue
  → separat laufender, begrenzter Trainingsworker im Trainingsenvironment
  → geprüfte Artefakte / lesbare Ergebnisprojektion
```

- Den bisherigen Python-HTTP-Reportviewer nicht zu einem allgemeinen Schreibserver umfunktionieren. Der neue steuernde Bereich ist ein separater Dienst/Prozess; alte lesende Routen und Berichte bleiben erhalten.
- Kein neuer Login-/SSO-/Proxy-Stack als Voraussetzung. Bereits vorhandenes HTTPS kann genutzt werden. Endet das VPN am Router, ist die letzte LAN-Strecke zum Dienst nicht automatisch verschlüsselt; diese Grenze ist transparent zu dokumentieren, nicht als Ende-zu-Ende-TLS darzustellen.
- Browsersteuerung und API unter einer expliziten gemeinsamen Origin. Alle Zugangswege zum Control-Dienst müssen dieselbe VPN-only-Regel durchsetzen; kein direkter LAN- oder Proxy-Bypass. Unverifizierte Weiterleitungsheader verleihen keine Rechte.
- Standardmäßig verweigern und die tatsächliche Quelladresse vor jeder Route prüfen, einschließlich Status, Reports und Healthchecks. Vertrauen gilt den zugelassenen VPN-Geräten; kein separates Web-Login in Version 1. Bei später geteilten VPN-Zugängen oder größerem Nutzerkreis die Entscheidung erneut prüfen.
- Keine selbst erfundene Authentifizierung oder Kryptografie. Falls für Formularschutz kurzlebiger Zustand nötig ist, ist das keine Benutzerverwaltung; bewährte Schutzmechanismen verwenden und Tokens weder in URLs noch Logs offenlegen.
- Zustandsänderungen nur über dafür vorgesehene Methoden mit passendem CSRF-/Formularschutz und expliziter Origin-/Host-Prüfung. VPN allein schützt nicht vor unerwünschten Anfragen aus einem fremden Browserkontext. Kein permissives CORS.
- Der Client liefert nur freigegebene IDs und begrenzte Werte. Quelle, Registry, Queue, Interpreter und Workerkommando werden serverseitig bestimmt. Keine vom Browser akzeptierten Quellpfade, Rohkonfigurationen oder Budgeterhöhungen.
- Neue Namen/Hypothesen in Textausgaben escapen. Nur begrenzte Status-/Fehlerprojektionen ausliefern, keine Tracebacks, Quellpfade, Modellgewichte, CSVs oder Geheimnisse.
- HTTP-Anfragen trainieren nie selbst. Ein eigener beaufsichtigter Worker verarbeitet die vorhandene Queue mit höchstens einem aktiven Trainingsprozess.
- Prozessaufteilung ist nicht automatisch eine OS-Sandbox. Die AP5-Dateiverträge prüfen Eigentümer/private Verzeichnisse; unterschiedliche Dienstbenutzer sind deshalb keine unveränderte Drop-in-Konfiguration. UID-/Dateirechte und Workerübergabe in AP9.0 explizit prüfen, nicht stillschweigend lockern. Keine zusätzlichen Root-/Homelabrechte voraussetzen.

### Entwurf, Vorschau und genau eine Einreichung

- Ein Entwurf erhält ID, Parent-ID/Hashes, kanonische erlaubte Änderungen und explizite Budgets.
- Die Vorschau bindet außerdem tatsächlichen Code-/Dependency- und Daten-/Vergleichskontext. Bei Änderungen bis zum Start: erneute Prüfung/Bestätigung, kein heimlicher Elternwechsel.
- Submit braucht einen dauerhaft gespeicherten Idempotenzschlüssel: Doppeltippen, verlorene HTTP-Antwort und erneutes Senden ergeben denselben Auftrag, keine doppelten Trainings.
- Browser kann geschlossen werden; nach Neuladen oder erneutem VPN-Verbindungsaufbau bleibt der Auftrag auffindbar. Ein Verbindungsabbruch startet keinen Lauf erneut und beendet einen aktiven Lauf nicht heimlich.
- Kein automatischer Retry eines fehlgeschlagenen/abgebrochenen Auftrags. Bewusster neuer Versuch mit neuer ID und erneuter Budgetbestätigung, alte Evidenz erhalten.

## 6. Ressourcen, Vergleich und Forschungsgrenzen

Vorschlag für die erste Abnahme, noch keine Ausführungsfreigabe:

- Pro Job höchstens 300 Sekunden Wall-Time, 180 Sekunden CPU, 4096 MiB Adressraum und 20 Epochen. Adressraumgrenze ist keine Reservierung physischen RAMs. Tatsächliche Laufzeit/CPU/Ressourcenverbrauch anzeigen; keine erfundene Prozentfortschrittsanzeige.
- Ein aktiver Trainingsjob insgesamt. Für Version 1 höchstens zwei wartende Jobs; die bestehende CLI-Obergrenze wird nicht automatisch zur Browsergrenze.
- Ein Start erzeugt standardmäßig eine neue Variante. Eine zusätzliche frische Referenz ist eine explizite Auswahl mit zusätzlichem angezeigtem Budget, keine versteckte zweite Rechnung.
- Vor Vergleich die tatsächlichen gespeicherten Bedingungen prüfen. Bestehende Signaturen nicht umdeuten oder Code-/Dependency-Unterschiede ignorieren. Bei Inkompatibilität warnen und keine faire Gewinner-Rangfolge anzeigen; optional einen frischen Referenz-plus-Variante-Auftrag anbieten.
- MLP-Fits und die derzeit pro Job zusätzlich berechnete Ridge-Kontrolle gesondert benennen. Kopierte historische Eltern zählen nicht als neue Fits.
- Training 2021–2023 und Entwicklung/Checkpoint-Auswahl 2024 bleiben zunächst fest. Die vorhandene Pipeline liest die gemeinsame CSV strukturell, entfernt 2025 aber vor Features/Training/Scoring; nicht fälschlich behaupten, keine 2025-Quellbytes würden gelesen.
- 2025 ist nach AP8C beobachtet, kein erneut unberührter Finaltest. Keine neuen 2025-Metriken, Suche oder nachträgliche Auswahl aufgrund finaler Resultate.
- Prognosegüte, Handelsergebnis, Kosten und Drawdown bleiben getrennt. RMSE als deklarierte Prognosekennzahl verwenden; eine kleine Fehleränderung bedeutet weder Profitabilität noch statistische Signifikanz.

## 7. Arbeitspakete und Abnahmekriterien

### AP9.0 – Vertrag, Zugang und Testfälle festlegen

**Lokal abgeschlossen am 11. Dezember 2026.** Vertrag, geprüfte Eltern-/VPN-/UID-Grenzen, Queueadapter-Gates und Rollbackziel sind festgelegt; vorhandene Queue-/Variantentests und neue synthetische Prerequisite-Tests bestanden. Vorbereitete HTTP-Fälle bleiben bis AP9.1 sichtbar übersprungen, reale Socket-/VPN-/Browserabnahme folgt erst am neuen Dienst. Details und verpflichtende Review-Folgepunkte: [AP9_STATUS.md](AP9_STATUS.md).

Lieferung: den bestehenden VPN-only-Zugangsweg als schmalen Vertrag für alle neuen Dienste festlegen; API-/Entwurfs-/Idempotenzvertrag, Dateirechte-/Dienstgrenzen, Parameterliste, Quoten und explizite MLP-Elternfreigabe definieren. Keine Pflicht zu zusätzlichem Login/SSO/TLS-Infrastrukturaufbau. Framework erst anhand dieses Vertrags auswählen. Geprüfte frühere Runs dürfen als Test-/Lesedaten dienen; keine neuen Fits.

**Abnahme:** VPN-/Browser-/Workergrenzen sind nachvollziehbar festgehalten; ausführbare Testfälle und Rollbackziel sind festgelegt. Ohne verifizierten VPN-only-Zugang und sichere Übergabe an den begrenzten Worker kein echter Submit-Endpunkt.

### AP9.1 – Geschützter Control-Bereich, noch ohne Training

**Abgenommen am 13. Dezember 2026.** Lokale Vollsuiten, unabhängige Reviews,
isolierte Paket-/Browserprüfung und tatsächliche LAN-Ablehnung bestanden.
Echter VPN-Client erhielt die neue Seite und CSS vollständig mit HTTP 200;
Andreas bestätigt den Aufruf (`1581650359925997660`). Temporärer QA-Zugang danach
sauber beendet, bisheriger Viewer unverändert. Kein permanenter Rollout,
kein Git-Abschluss und keine Freigabe für AP9.2 oder Training.
Gebundene Nachweise und Grenzen: [AP9_STATUS.md](AP9_STATUS.md).

Lieferung: VPN-only-Zugang auch für den künftigen Control-Bereich, begrenzte MLP-Referenzauswahl und Entwurfsanzeige. Kein Web-Login/Logout oder Benutzerverwaltungsprojekt. Bestehender Viewer bleibt lesend. Synthetische/Read-only-Flows, keine echten Aufträge.

**Abnahme:** Ein echter VPN-Client kann lesen; LAN- und andere nicht freigegebene Clients können weder lesen noch schreiben. Gefälschte Forwarded-Header umgehen die Sperre nicht. Direkter Backendzugriff, falsche Hosts/Origins, CSRF-/Formular-Manipulationen und übergroße Requests werden geprüft. Keine Veröffentlichung privater Artefakte.

### AP9.2 – Variantenformular und verbindliche Vorschau

**Abgenommen am 20. Dezember 2026.** Formular und unveränderliche Vorschau
implementiert, technische Gates einschließlich LAN+VPN-Fortschreibung bestanden.
Echte Entwurfserstellung über VPN und erneutes Lesen der gespeicherten Vorschau
beobachtet; Andreas bestätigt Anzeige und die angefragte Neuladeprüfung
(`1584218448244908186`). Genau eine Änderung `weight_decay 0.0001 → 0.001`,
Budget unverändert; kein Training. Temporärer Zugang sauber beendet,
kein dauerhafter Rollout/Git-Abschluss und keine Freigabe für AP9.3.
Details und genaue Beobachtungsgrenzen: [AP9_STATUS.md](AP9_STATUS.md).

Lieferung: Werte übernehmen, erklärtes Einzelparameterformular, Name/Hypothese, Referenzwert, kategorisierter Diff und Budgetübersicht. Kein Mutieren von Eltern; Vorschau erzeugt keinen Trainingsjob.

**Abnahme:** Weight-Decay-Beispiel zeigt exakt die eine Änderung. Falsche Werte, No-op, zusätzliche Felder, fremde Run-IDs, beschädigte Eltern und veraltete Vorschau werden serverseitig abgelehnt. Deutsche Dezimaleingaben und Escaping werden geprüft.

### AP9.3 – Begrenzter Start, Status und Abbruch

**Umgesetzt und abgenommen am 20. Dezember 2026 (queue-only).** Idempotente Übergabe,
Status und Abbruch, getrenntes Worker-Einstiegsskript (nicht installiert), Host-Lease;
unabhängige Reviews, Vollsuiten, Paket/Browser und echter Heimnetztest ohne Training bestanden.
Offene Grenzen (Gerätebeobachtung `csrf_failed`, kein VPN-/Zweittab-Realtest, kein echter Fit) in
[AP9_STATUS.md](AP9_STATUS.md) und [AP9_JOB_CONTROL.md](AP9_JOB_CONTROL.md). Reale Fits bleiben AP9.5.

Lieferung: idempotente Übergabe an vorhandene Queue, separater beaufsichtigter Worker, laufende Statusanzeige, verständlicher Abbruch und Wiederauffinden nach Browserneustart. Nicht einfach einen unbeschränkten Queue-Daemon installieren.

**Abnahme:** Doppelklick/Netzwiederholung erzeugt genau einen Job; maximal ein aktiver Worker; Quoten und harte Grenzen greifen. Queued/Running-Abbruch, Timeout, Worker-/Control-Neustart und verloren gegangene Antworten sind synthetisch geprüft. Keine falschen Erfolgsmeldungen oder stillen Wiederholungen; ein Job besitzt seine richtige Run-Zuordnung dauerhaft vor sichtbarer Ausführung.

### AP9.4 – Ergebnis direkt im Workflow vergleichen

**Aktuell gesperrt (22. Dezember,07:08 UTC):** Zusätzliche Produktbefunde und
Pfadrandfall korrigiert, aber Nachweisbindung Browser→exaktes Wheel/Anwendungsinventar
im Abschlussgate unzureichend (`AP94-C2-E1`). Nach zwei Korrektur-/Reviewrunden
keine automatische weitere Reparatur. Breiter Fokus217 bestanden/2 HTTP409-Fehler
bleibt FAIL; neue Vollsuiten/Paket/Browser fehlen. Nachfolgende Gatebilanz ist
historisch für Vor-Reviewbytes, keine aktuelle Gesamtabnahme.

**Lokal technisch geprüft, Abschlussstand 22. Dezember 2026.** Direkter Ergebnislink,
begrenzte verifizierte Referenz-/Variantenprojektion, vollständige Kennzahlen,
Monatswerte, gemeinsame Kurvenachsen und chronologische Beispiele implementiert.
Unabhängige Reviews, finale serielle Suiten (Core2647/60 Skips; Control3162/26 Skips;
je148 Subtests) und installiertes Paket mit77 bytegleichen Appdateien geprüft.
Browser1440/390/320 mit tatsächlichem HTTP→DOM/SVG-Abgleich; ausschließlich
synthetische, beendete Loopbackfixture, kein echter VPN-/Gerätenachweis.
Code/Testbytes am 22. Dezember unverändert gegenüber den erfolgreichen Läufen vom
21. Dezember; Abschlussdokumente separat geprüft. Details: [AP9_STATUS.md](AP9_STATUS.md)
und [AP9_RESULT_COMPARISON.md](AP9_RESULT_COMPARISON.md). Noch kein Commit/Push,
kein dauerhafter Control-/Worker-Dienst, Deploy oder echter Fit. AP9.5/AP9.6 bleiben
separate Freigabe- und Abnahmeschritte.

Lieferung: abgeschlossener Job führt ohne manuelle Reportkopie zur Referenz-/Variantenansicht. Neue freigegebene Arbeits-Runs über geprüfte Projektionen zugänglich machen; kein beliebiger Registrypfad aus HTTP. Ergebnis-Karten, Verlustkurven beider Modelle, gemeinsame Equity/Drawdown, monatliche Werte und konkrete chronologische Beispiele nach dem akzeptierten Vergleichsmuster.

**Abnahme:** Parameter-Diff und Vergleichsbasis sind immer sichtbar. Alle dargestellten Zahlen stimmen mit geprüften gespeicherten Artefakten überein. Fehler-/Abbruchläufe sind sichtbar, aber keine gültigen Vergleichskandidaten. Inkompatible Signaturen werden nicht als fairer Modellvergleich dargestellt.

### AP9.5 – Technische Abnahme und kontrollierter interner Rollout

Lieferung: unabhängige Sicherheits-/Logikprüfung, passende Vollsuiten mit/ohne Trainingsframework, separat installiertes Paket, vollständiger Browserablauf mit synthetischen Jobs und freigegebenen gespeicherten Artefakten. Bei gesonderter Ressourcenfreigabe ein realer begrenzter Referenz-/Variantenvergleich. Anschließend erst separat autorisiertes internes Deployment mit Backup/Rollback.

**Abnahme:** Auf dem tatsächlich bereitgestellten System funktionieren VPN verbinden → Variante → Bestätigung → Job → Ergebnis sowie Abbruch, Neuladen und Fehlerszenarien bei Desktop/390/320 Pixel. Tabellen, Kurven und Status sind daten-/DOM-abgeglichen und visuell geprüft. Alte Berichte/Studien und Serving-Umgebung bleiben erhalten; die zuletzt ausdrücklich genehmigte Regel **Heimnetz `10.10.1.0/24` plus VPN `10.6.0.0/24`** gilt auch für neue Dienste. Der genehmigte zweite Heimnetzhost ist positiv zu prüfen, andere Netze bleiben abgewiesen. Positiven Zugriff und Bedienbarkeit über einen tatsächlichen VPN-/Handyweg gesondert bestätigen; kein bloßer Policy-Mock als Ersatz.

Vorgeschlagenes reales Abnahmebudget: höchstens zwei neue MLP-Fits mit den oben genannten Grenzen, zuzüglich der zwei üblichen Ridge-Kontrollen. Alle übrigen Lebenszyklus-/Sicherheitsprüfungen synthetisch oder auf vorhandenen Artefakten; kein zusätzlicher Trainings-Replay ohne neue Freigabe. Fehlgeschlagene Versuche verbrauchen ihren Slot und werden nicht automatisch ersetzt.

### AP9.6 – Persönliche Workflow-Abnahme und Abschluss

Lieferung: kurze Bedienhilfe auf der Website und dokumentierter Abschluss mit Version, Evidenz, Grenzen und offenem Backlog.

**Abnahme:** Andreas erstellt, startet und vergleicht eine erlaubte MLP-Variante selbstständig vom Handy – ohne Terminal/Agenten. Seine persönliche Abnahme, technische Abnahme, Veröffentlichung und Git-Abschluss werden getrennt dokumentiert. Keine Fertigmeldung nur aufgrund bestandener Tests.

**Reihenfolge:** AP9.0 → AP9.1 → AP9.2 → AP9.3 → AP9.4 → AP9.5 → AP9.6. Jede Phase endet mit überprüfbarem Ergebnis; kein vorschnelles globales „fertig“.

## 8. Spätere Erweiterungen – nicht Teil dieser Freigabe

- Erweiterte Seed-/Early-Stopping-Steuerung und ausdrücklich deklarierte Mehrparametervergleiche.
- Handelsregel-Experimente einschließlich Einstiegsschwellen; getrennt von Modellhyperparametern.
- Gesondert versionierte CNN-Varianten mit vollständiger Config-/Loader-/Training-/Strategie-/Report-Integration und neuen Tests. AP7-Referenz/Snapshots unverändert erhalten.
- Begrenzte Grids erst nach bewährter Einzelvariantenbedienung und eigener Budgetentscheidung.
- Weitere Daten/Instrumente, Features, Ziele oder Hardware erst nach eigener Forschungsfrage, Daten-/Leckageprüfung und nachgewiesenem Bedarf.

## 9. Freigabepunkte und offene Entscheidungen

Vor Umsetzung zu bestätigen: erster Phasenumfang, Übernahme der bereits festgelegten VPN-only-Regel für den neuen Control-Dienst, erlaubte Referenzen, Dateirechte, akzeptierte Parametervorgaben und Queuequoten. Die Entscheidung gegen zusätzlichen Login-/SSO-Overhead ist getroffen; neue Nutzerrollen oder Infrastruktur nicht stillschweigend hinzufügen. Andere Defaults dieses Plans bleiben Vorschläge.

Vor echtem Training: genaues Fit-/Kontroll-/Verifikationsbudget und Runtime. Vor Livebetrieb: Sicherheitsreview, Betriebs-/Rollbackplan und eigene Deploymentfreigabe. Commit/Push und weitere Forschung ebenfalls separat. Keine Änderung der Router-/VPN-/Homelabkonfiguration ohne passenden Auftrag und Zugriff.

Keine feste Stunden-/Kalenderschätzung vor AP9.0; insbesondere die schmale API-/Workerübergabe und vorhandene Benutzer-/Dateigrenzen sind noch zu prüfen. Lieber ein vollständiger kleiner vertikaler Durchstich als ein großes Formular ohne sicheren, funktionierenden Jobweg.

## 10. Prüfgrundlagen

Projektquellen: `EXPERIMENT_WORKBENCH_ROADMAP.md`, `REPORT_VIEWER.md`, `AP5_EXPERIMENT_CONTROL.md`, `AP7_VISUAL_REFERENCE.md` und die oben genannten bestehenden Module. Der Plan ergänzt diese Verträge, er erklärt historische Funktionen nicht nachträglich als geliefert.

Für die Sicherheitsplanung am 8. Dezember 2026 konsultiert: OWASP Authorization Cheat Sheet (standardmäßig verweigern, jede Anfrage autorisieren), Cross-Site Request Forgery Prevention Cheat Sheet (Token-/Origin-Schutz; SameSite nicht allein) und Session Management Cheat Sheet (HTTPS und sichere Sitzungscookies). Das ist eine Prüfgrundlage, keine bereits erfolgte Sicherheitszertifizierung.

```text
https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html
https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html
https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html
```
