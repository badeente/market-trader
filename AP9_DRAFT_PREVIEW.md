# AP9.2 — Variantenformular und verbindliche Vorschau

**Abgeschlossen am 20. Dezember 2026:** Technische Gates bestanden; Andreas hat
die Vorschau-/Darstellungs-/Neuladeprüfung bestätigt (`1584218448244908186`).
Echter VPN-Client hat den Entwurf erstellt (HTTP 201) und die gespeicherte
Vorschau gelesen (HTTP 200). Der verifizierte Unterschied ist ausschließlich
`model.weight_decay: 0.0001 → 0.001`, mit unverändertem Ressourcenbudget.
Reloadbestätigung beruht auf dem ausdrücklichen Nutzerfeedback; im Netzwerklog
ist ein Vorschau-GET sichtbar, nicht zwei behauptete Navigationsaufrufe.
Nach Bestätigung QA sauber beendet: 8087 geschlossen, Ressourcen vollständig
bereinigt, Viewer/Referenzen/akzeptierte Inputs unverändert. Kein Training,
permanenter Control-Rollout, Git-Abschluss oder Freigabe für AP9.3.
Abschluss: `acceptance/lan-vpn-20261219/final-20261219T175553Z/ap92-final-acceptance.json`;
Details im gebundenen `network-qa-20261220T141021Z/network-window-result.json`.
Die folgenden datierten Zwischenstände und Fehlversuche bleiben historisch erhalten.

**Zugangsfortschreibung — 19. Dezember 2026:** Direkter Heimnetzzugriff
zusätzlich zu VPN ist freigegeben (`1583901908647809155`). Viewer 8086 bereits
umgestellt und tatsächlich aus dem LAN gelesen; Control-Policy mit TDD
angepasst, 457 fokussierte Tests ohne Skips bestanden. Neues Offlinepaket und
Chromium-Prüfung bestanden. Review v1 bleibt wegen eines fehlenden Altvertrags-
Nachweises auf FAIL; exakte Altfassung inzwischen mit bekanntem Hash wiederhergestellt,
unabhängige Nachprüfung v2 bestanden. V1 bleibt erhalten, V2 readback-/hashverifiziert.
Beide frischen Vollsuiten seriell als `proc_bdf28d471c50` mit Exit 0 abgeschlossen:
Core 2583 bestanden / 51 Skips, Control 3025 bestanden / 26 Skips, keine Fehler,
alle sieben erforderlichen Control-Module ohne Skips. Vollständige Bindungen an
157 unveränderte Eingaben sowie aktuelle Review-/Runner-/Paket-/Browserbelege
nachgeprüft. Neue Policy lokal technisch abgenommen; tatsächlicher neuer LAN-
Formulardurchlauf bleibt offen. 8087 ist bis zum abgestimmten Testfenster geschlossen.
Nachweis: `acceptance/lan-vpn-20261219/final-20261219T175553Z/local-acceptance.json`.
**LAN+VPN-Testfenster am 19. Dezember, 20:12–20:42 UTC:** Aktueller installierter
Stand mit expliziter gepaarter Socket-/App-Policy aktiv; echte lokale und zweite
LAN-Quelle erhielten Formular/Health/Eltern/JS vollständig mit HTTP 200.
Fremder Host blieb HTTP 400. Alle beobachteten HTTP-Aufrufe waren ausgewiesene
Agentenproben; kein persönlicher Formularaufruf oder Entwurfs-POST beobachtet.
Persönlicher Ablauf bleibt daher offen, kein Benutzerfehler daraus abgeleitet.
Fenster nach 30 Minuten automatisch fehlerfrei geschlossen, keine Ressourcenreste,
Viewer/Referenzen/Inputs unverändert. Kein automatisches Wiederöffnen.
Nachweis: `acceptance/lan-vpn-20261219/final-20261219T175553Z/network-qa-20261219T201227Z/network-window-result.json`.

Die folgenden
Abnahmebelege beschreiben den vorherigen Code mit VPN-only-Policy und werden
nicht auf ungeprüfte neue Bytes übertragen. Kein Training oder permanenter Rollout.

**Status am 15. Dezember 2026: implementiert und codegeprüft; eng begrenzte
Prüfrunner-PATH-Korrektur unabhängig bestanden, beide Vollsuiten bestanden.
Lokale technische Abnahme abgeschlossen; persönlicher VPN-Formulartest offen.**
Freigabe: Andreas, Discord `1581694199793975327`.

**Letztes Fenster am 19. Dezember, 17:05–17:35 UTC:** Erneut ausdrücklich
beauftragt (`1583892762716143790`), ohne Produkt- oder Policyänderung geöffnet.
Die Screenshots zeigen eine unerwartet geschlossene Verbindung. Eine begrenzte,
rein lesende Socket-Destroy-Beobachtung identifizierte LAN-Quellen `10.10.1.126`
und `10.10.1.128`; diese liegen außerhalb der erlaubten VPN-Quelle `10.6.0.0/24`.
Andreas bestätigt WLAN-Nutzung. Die beobachtete LAN-Abweisung ist daher erwartet;
über den VPN-Schalter oder die konkrete Clientroute ist damit nichts bewiesen.
VPN-only beibehalten oder LAN+VPN erlauben ist zur Entscheidung angefragt,
noch keine Änderung freigegeben oder vorgenommen. Fenster automatisch sauber
beendet, Port 8087 geschlossen, alle Ressourcen bereinigt und Viewer/Referenzen/
Inputs unverändert. Persönlicher Formulartest bleibt offen.
Nachweis: `vpn-qa-20261219T170452Z/vpn-window-result.json` und dortige Socketbelege.

**Früheres Wiederholungsfenster am 19. Dezember 2026:** Erneut ausdrücklich beauftragt
(`1583834852807934064`). Beide Dienste auf 8086 und 8087 liefen während der
gemeldeten Nichterreichbarkeit und waren vom zweiten LAN-Host per TCP erreichbar;
LAN-HTTP wurde korrekt abgewiesen. Keine zugelassenen Control-HTTP-Aufrufe.
Nach 30 Minuten automatisch fehlerfrei geschlossen, Ressourcen vollständig
bereinigt; Viewer/Referenzen/Inputs unverändert. Persönlicher Formulartest bleibt
offen. Ursache nicht bewiesen; konkrete Browserfehlermeldung samt Adresszeile,
Gerät/Browser und VPN-/Handshake-Status wurden angefragt. Keine Neustarts,
ACL-/Routeränderungen oder automatische weitere Öffnung.
Nachweis: `vpn-qa-20261219T131502Z/vpn-window-result.json`.

**VPN-Fenster am 16. Dezember 2026:** Andreas war bereit und genehmigte den
temporären Formular-/Vorschautest (`1582675218525192235`). Tatsächliche lokale
und zweite LAN-Abweisung einschließlich gefälschtem VPN-Header geprüft.
Andreas meldete Nichterreichbarkeit (`1582676259773620349`); der Listener war
zu diesem Zeitpunkt noch aktiv, aber ohne zugelassenen HTTP-Aufruf.
Nach 30 Minuten automatisch fehlerfrei geschlossen; keine Channels, Socket-Map-
Einträge, Dispatcher-Worker oder wartenden Requests verbleiben. Alte Referenzen,
Viewer und akzeptiertes Quell-/Testinventar unverändert. Ursache noch unbestimmt;
konkrete Browserfehlermeldung und Vergleich zu 8086 stehen aus. Keine erfolgreiche
persönliche Formularabnahme und kein automatisches Wiederöffnen.
Nachweis: `vpn-qa-20261216T082725Z/vpn-window-result.json`.

Der aktuelle Auftrag zur Durchführung von AP9.2 nimmt den vorhandenen Stand auf.
Der dritte Prüflauf ist unter `ap92-full-attempt3-20261215T165154Z/`
als `proc_5e72198ea962` mit Exit 0 abgeschlossen. Ausschließlich der private
Test-Runner erhält das vorhandene, per SHA256 gepinnte Node-Verzeichnis im
minimalen PATH und eine vorgeschaltete echte JavaScript-Diagnose. Produktcode,
Worker-Umgebung, Limits und Assertions bleiben unverändert. RED: alter PATH wird
vor Suitebeginn abgewiesen; GREEN: Node-Diagnose und alle 14 unveränderten
Workbench-Template-Tests bestanden. Sammlung in beiden exakten Umgebungen
erfolgreich (Core 2624, Control 2931). Alle 156 eingefrorenen Eingaben unverändert.
Unabhängige Runner-Deltaprüfung bestanden, Bericht readback-/hashverifiziert;
alle 22 Reviewbindungen und 156 Eingaben nochmals unverändert geprüft.
Frische vollständige Core-Suite: **2582 bestanden, 47 übersprungen**, keine Fehler;
Control-Suite: **2905 bestanden, 26 übersprungen**, keine Fehler. Beide mit
Warnungen als Fehlern und unveränderten Eingaben. Alle sechs erforderlichen
Control-Testmodule waren tatsächlich vorhanden und ohne Skips ausgeführt.
Vollständige Logs/XML, Runner-/Reviewhashes und Quellinventar separat nachgeprüft.
Alle 70 Paketdateien sind weiterhin bytegleich in Source/Wheel/Installation;
sämtliche aufbewahrten Browserbelege und 18 Screenshots unverändert gebunden.
Kein neuer Browserlauf oder echter VPN-Formulartest daraus abgeleitet.
Viewer unverändert, Port 8087 geschlossen. Lokaler Abschlussnachweis:
`ap92-full-attempt3-20261215T165154Z/local-acceptance.json`.
Persönlicher VPN-Formulartest braucht ein abgestimmtes kurzes Testfenster;
noch kein permanentes Deployment, keine Jobs oder Fits und kein Git-Abschluss.
Der folgende
Verlauf dokumentiert die bisherigen Versuche und deren damalige Grenzen.

Die erste kombinierte Prüfung bestand mit **356 Tests ohne Skips**. Das unabhängige
Review blieb dennoch korrekt auf FAIL: zwei Eingaben wurden beim Übergang in die
bestehende kanonische AP5-Konfiguration fälschlich als Referenzfehler behandelt
(`AP92-R1`: sehr kleine Weight-Decay-Werte; `AP92-R2`: Metadaten mit Rand-Leerzeichen).
Beide wurden in einer getrennten, gezielten TDD-Korrekturrunde RED→GREEN behoben;
61 ausgewählte Tests bestanden danach ohne Skips (46 ausdrücklich nicht ausgeführt).
Rand-Leerzeichen werden erst nach Prüfung der ursprünglichen Längen und Unicode-
Grenzen konsistent entfernt. Kleine Dezimalwerte behalten ihren exakten öffentlichen
Diff und erhalten intern die vorhandene kanonische AP5-Darstellung.
Der ursprüngliche Vorversionslauf ersetzt keine Abnahme des korrigierten Standes.

Ein frisches offline gebautes und separat installiertes Paket enthält alle
**70 Anwendungsdateien bytegleich** zum Checkout. Ein wirklicher Chromium-Browser
hat den Formular-/Vorschau-/Neuladen-Ablauf bei **1440/390/320 Pixeln** ausgeführt:
Dezimalkomma normalisiert, exakt ein Diff, jeweils 29 Referenz-/Festwerte mit dem
Original abgeglichen, Metadaten getrimmt/escaped und Training gesperrt.
18 Screenshots inklusive tatsächlichem Seitenende wurden visuell geprüft.
Dies war eine ausdrücklich markierte private Loopback-Identitätssimulation,
**kein echter VPN- oder persönlicher Gerätetest**. Die Testbrücke ist beendet,
Port 8087 geschlossen, alte Referenz und bisheriger Viewer unverändert.
Das erneute unabhängige Exact-Byte-Review `independent-review-v2.json` ist grün,
beide Befunde geschlossen, keine offenen Sicherheits-/Logikblocker. 22 geprüfte
Pfade und 156 vollständige Eingabeidentitäten wurden vor Start neu abgeglichen.
Der erste Core-Vollsuitenversuch wurde nach 1,12 Sekunden bereits bei der
Testsammlung abgebrochen (Exit 2, ein Importfehler, keine ausgeführten Tests);
die Control-Suite wurde nicht gestartet. Ursache war ein neuer Testhelferimport
vor der Prüfung optionaler Web-Abhängigkeiten. Drei neue Testmodule prüfen nun
Flask/Flask-WTF vor gegenseitigen Imports. Alle Testfunktions-/Klassen-ASTs und
sämtliche Anwendungsdateien blieben unverändert; dies ist keine Ausnahmeliste
für fehlgeschlagene Tests. Core-Sammlung: 2624 Fälle und fünf korrekt fehlende
Web-Modulgruppen; Control-Sammlung: 2931 Fälle ohne Sammlungsskip. Drei betroffene
Control-Funktionstests bestanden danach. Das unabhängige Deltareview v3 ist grün;
alle 22 Reviewbindungen und 156 Eingabeidentitäten sind erneut geprüft.

Beide fehlgeschlagenen Versuche bleiben erhalten. Der zweite serielle Versuch
`ap92-full-attempt2/` endete nach 1055,53 Sekunden: Core 2569 bestanden,
13 fehlgeschlagen, 47 übersprungen, keine Errors; Eingaben unverändert.
Control wurde wegen Core-Fehlschlag nicht gestartet. Alle 13 Fehler stammen aus
unveränderten Workbench-JavaScript-Tests: Der neue Prüfrunner setzte den Kind-PATH
auf `/usr/bin:/bin` und machte dadurch das bereits vorhandene Node unsichtbar.
Das ist ein nachgewiesener Orchestrierungsfehler, kein identifizierter Produktfehler.
Der gezielte diagnostische Lauf des unveränderten Moduls mit dem tatsächlichen
Node-Verzeichnis im ansonsten identischen Minimalenvironment bestand: 14 Tests.
Dieser isolierte Erfolg ersetzt ausdrücklich keinen vollständigen Suitenabschluss.
Nach den bisherigen Korrekturrunden wird eine weitere eng begrenzte
Prüfrunner-/Environmentkorrektur samt erneuten Vollgates mit Andreas abgestimmt.
Noch keine Vollsuiten- oder AP9.2-Fertigmeldung; private Testlistener bleiben geschlossen.

Die CLI-Vorprüfung meldet den eingestellten AP9.1-/AP9.2-Modus inzwischen korrekt
(RED→GREEN, zwei Tests). Neue Templates sind über enge `.gitignore`-Ausnahmen
paketierbar. Der Formularhilfe wurden geprüfte Erklärungen aller fünf Parameter
hinzugefügt (separates RED→GREEN). Die Vorprüfung darf in AP9.2 private
SQLite-Schemata initialisieren, öffnet aber keinen Listener; sie ist ausdrücklich
kein Nachweis völliger Schreibfreiheit.

## Lieferumfang

- Bestehenden geschützten Control-Bereich um einen ausdrücklich aktivierten
  AP9.2-Modus erweitern; AP9.1 bleibt als rein lesender Modus erhalten.
- Freigegebene MLP-Referenz wählen, ihren Wert übernehmen und genau einen der
  vertraglich erlaubten wissenschaftlichen Parameter ändern.
- Name und Hypothese erfassen, deutsche Dezimaleingaben eindeutig normalisieren,
  ungültige Werte, numerische No-ops und zusätzliche Felder serverseitig ablehnen.
- Unveränderliche, zeitlich begrenzte Entwurfsrevisionen in einem privaten
  SQLite-Steuerungszustand ablegen. Vorschau mit Referenzwert, kategorisiertem
  Unterschied, festen Bedingungen, Budget und Inhaltsbindung anzeigen.
- Erneutes Lesen darf veränderte Eltern oder veralteten Kontext nicht still
  übernehmen; stattdessen eine neue Vorschau verlangen.

Maßgeblich bleiben [AP9_CONTROL_CONTRACT.md](AP9_CONTROL_CONTRACT.md),
`specs/ap9_control_acceptance.json` und die
[AP9-Roadmap](AP9_BROWSER_EXPERIMENT_CONTROL_ROADMAP.md).

## Unveränderte Grenzen

Keine Jobs, Worker, Trainingsläufe, Elternkopie oder Änderungen an der ursprünglichen
Referenz. Keine Roh-CSV-Lektüre für die Vorschau. Keine AP9.3-Implementierung,
GPU-Anbindung, Änderung des vorhandenen Viewers, dauerhafte Dienstöffnung,
Paketdownloads oder Commit/Push durch diese Freigabe. Die Vorschau ist keine
Trainingsfreigabe und verspricht keinen profitablen oder bereits kompatiblen
Modellvergleich.

Der Transport bleibt VPN-only mit tatsächlicher Socketquelle; Host-/Origin-/CSRF-
Schutz, Größen- und Verbindungsgrenzen bleiben erhalten. Privater Zustand und
Abnahmenachweise gehören nicht in Git oder einen öffentlich ausgelieferten Pfad.
Same-UID-Trennung ist weiterhin keine Sandbox.

## Abnahmeübersicht

1. Erledigt: echte RED→GREEN-Nachweise und positive Erstellung/erneutes Lesen nach
   App-Neustart, einschließlich der beiden Reviewregressionen.
2. Erledigt auf synthetischen Testartefakten: strikte Eingaben, Escaping, TTL/Quoten,
   beschädigte Eltern, geänderter Kontext, sichere SQLite-Dateien/Transaktionen,
   keine Queue-/Referenzschreibvorgänge.
3. Erledigt: unabhängige Sicherheits-/Logikprüfung des vollständigen Änderungsumfangs,
   finales Review v2 ohne Blocker; fehlgeschlagenes v1 bleibt erhalten.
4. Erledigt: dritte Runner-Version mit gepinntem Node-Pfad unabhängig geprüft;
   beide vollständigen Suiten bestanden und an unveränderte Eingaben gebunden.
   Die ersten beiden fehlgeschlagenen Versuche bleiben erhalten.
5. Erledigt: offline gebautes/isoliert installiertes Paket und Chromium-Workflow bei
   Desktop/390/320 Pixeln. Keine Netz-/Paketdownloads für diese Installation.
6. Eine gegebenenfalls gewünschte echte VPN-Formularprüfung erst nach grünen lokalen
   Gates und abgestimmtem kurzen Testfenster; bisher kein neuer Netzwerklistener.

AP9.1 ist bereits abgenommen. Dessen Suiten-/Browser-/VPN-Belege ersetzen keine
Prüfung des neuen AP9.2-Verhaltens. Aktuelle AP9.2-Nachweise werden separat unter
privater `acceptance/ap92-20261213T152853Z/` gesammelt.
