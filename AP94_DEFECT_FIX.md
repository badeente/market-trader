# AP9.4 – früherer Shape-Defekt und korrigierte Beweislage

## Vorrangige neue Beweislage — 22. Dezember 2026

Die spätere ausdrücklich beauftragte lokale Gesamtabnahme ist frisch ausgeführt:
Core2679 bestanden/61 Skips, Control3205 bestanden/26 Skips, je148 bestandene
Subtests, echte Exitcodes0 und keine Fehler. Alle Pflichtmodule ungeskippt;
optionale Web-/Trainings-/NumPy-Skips sind keine Trainingsabnahme.299 Eingaben
und14 private/externe Prüfhelfer unverändert während der seriellen Gesamtgates.
Unabhängiges Quell-/Gatereview `review-v3.json` ohne offene Befunde; frisches
privates Offline-Wheel mit77 bytegleichen Anwendungsdateien und tatsächlicher
installierter Browserprüfung1440/390/320 inklusive fehlend/null.

`AP94-C2-E1` ist jetzt durch reale Owner-/Bridge-Vorher-/Nachheridentitäten,
Wheel-/Installations-/Quellinventare, echten Modulursprung, frische Ausführungs-ID
und Node-Hash der tatsächlich gelesenen Ready-Dateibytes gebunden. Der Finalizer
verifiziert diese Verknüpfungen unabhängig erneut; negative Identitätstests bestehen.
Das Zwischenreview fand außerdem `AP94-FINAL-L1` im privaten Runner: fehlende
Checkoutweitergabe an sanitiserte Kinder. Echter Kindprozess-RED/GREEN und enges
ENV-Allowlistdelta beheben dies vor den Vollsuiten. Ein zusätzlicher AST-Test
bindet den dokumentierten Reviewdigest an genau das tatsächlich zugelassene Review.
Die alten FAIL-Receipts bleiben unverändert; keine Umdeutung isolierter PASSs.

Nachweise: `acceptance/ap94-final-20261222T112727Z/`; die Abschlussbilanz gilt erst
zusammen mit positivem `closure-review.json` und nachfolgendem `closure.json`.
Nur die fünf separat geprüften Abschlussdokumente ändern sich nach den Gesamtgates.
Der HTTP409-Vorfahrenmechanismus ist repariert und mit strengen Gegenkontrollen
geprüft, die konkreten historischen Verursacher bleiben unbekannt. Kein Deploy,
Commit/Push, Forschungsfit oder echte Geräte-/VPN-Abnahme. Viewer/17 Berichte
unverändert, Fixture beendet, Port8087 geschlossen.

**Die folgenden früheren Sperr-/Grünstände sind historische Verlaufsnachweise,
nicht die aktuelle Gesamtabnahme.**

---

**Vorrangiger Stand22. Dezember,07:08 UTC: Abschluss gesperrt.** Die vier weiteren
Produktbefunde und der `//`-Randfall sind korrigiert. Das jüngste unabhängige Review
meldet keine offenen Produkt-/Sicherheitsbefunde, aber den Abschlussgate-Blocker
`AP94-C2-E1`: Browserausführung nicht exakt an Wheel-/Anwendungsbytes gebunden.
Nach zwei Korrektur-/Reviewrunden keine automatische weitere Reparatur. Breiter Fokus
217 bestanden/2 HTTP409-Einreichungsfehler bleibt FAIL, historische Ursache offen.
Kontrollierte Geschwisterverzeichnisänderung reproduziert einen Ablehnungsmechanismus,
nicht die Verursacher dieser beiden Fehler. Letzte Pfadkontrollen8 bestanden.
Neue Vollsuiten/Paket/Browser auf aktuellen Produktbytes stehen aus. Die folgenden
grünen Belege gelten ausschließlich für den Vor-Reviewstand.

## Aktueller Stand: Reparatur lokal technisch geprüft, Abschluss 22. Dezember 2026

Die bisherige Fassung dieses Dokuments enthielt zu starke Aussagen. Ihre exakten
Vorher-Bytes sind unter `acceptance/ap94-resume-20261221T130453Z/before/` erhalten.

**Nicht als bestanden zu werten:**
- Die frühere Control-Vollsuite hatte fünf Fehler. Dass einzelne Fälle später
  isoliert bestanden, beweist weder „vorbestehend/flaky“ noch „keine Regression“.
- Die frühere Paketprüfung ersetzt keine Browserabnahme. Die damalige
  Browserprüfung stoppte am Producer-/Consumer-Shape-Defekt; eine anschließende
  gültige vollständige Browserprüfung war hier nicht gebunden.
- Das Entfernen der Handelszusammenfassung war keine vollständige Reparatur:
  Netto, Kosten, Drawdown und Trades sind bereits im geprüften `metrics`-Objekt
  vorhanden und gehören wieder in die Anzeige.

## Tatsächlich festgestellter ursprünglicher Fehler

`results.js.side()` erwartete verschachtelte `data.run`-/`trading_by_model`-Felder,
während die echte Projektion flache Identitätsfelder und `monthly` liefert.
Ein handgeschriebenes JS-Fixture hatte genau die falsche Consumer-Annahme
nachgebildet. Der erste Fix korrigierte die flachen Identitäten, entfernte aber
eine aussagekräftige numerische Prüfung und die Handelszusammenfassung.

## Frische Beobachtungen bei der Wiederaufnahme

- Die vorhandenen 22 Projektions-/HTTP-Fälle bestehen frisch. Das ist eine
  Fokussuite, keine vollständige Phasenabnahme.
- Neue Sicherheitsregressionen reproduzieren 11 erwartete Fehler bei 2 grünen
  Symlink-/FIFO-Kontrollen: unbeschränkte Legacy-Leser, fehlende Hardlinkabwehr,
  nicht erneut an den genehmigten Pin gebundene Elternkopie, gemischte Generationen
  und falsche zeitliche Sortierung bei verschiedenen Zeitzonenoffsets.
- Die ursprüngliche UI entfernt ihren eigenen Reload-Button, zeigt nur die ersten
  fünf Ergebnisse der ersten Seite und skaliert Kurven unabhängig statt gemeinsam.
- Sechs Consumer-Regressionsfälle wurden gegen die echte ursprüngliche
  HTTP-Projektion aus einem eingefrorenen Baseline-Checkout rot nachgewiesen.
  Nach der UI-Korrektur bestehen sie gegen genau diese erhaltenen Producerdaten.
  Die spätere frische Backendintegration ist separat mit52 bestandenen Fällen gebunden.
- Der Ergebnislink aus abgeschlossenen Jobzeilen wurde separat RED/GREEN geprüft;
  AP9.3-/queued-/fremde-URL-Kontrollen erhalten keinen solchen Link.

## Laufende Reparatur und offene Gates

Begrenzte descriptor-relative Artefaktaufnahmen ersetzen unbeschränkte
Dateiverifikation im Ergebnis-HTTP-Pfad. Reine Vergleichs-/Projektionsregeln
werden weiterverwendet; kein Zugriff auf Quell-CSV oder echte Trainingsdaten.
Beide aufgenommenen Ergebnisgenerationen werden vor Ausgabe erneut geprüft.

Die UI erhält eine dauerhafte Toolbar, Auswahl/Paginierung und direkte
Joblinks, vollständige Kennzahlen, gemeinsame Achsen mit Einheiten und Legenden
sowie lesbare lokal scrollende Tabellen/Kurven. Tests verwenden echte
HTTP-Producerdaten statt nachgebauter Karten.

Frisch bestanden: Backend-/Consumerintegration52; Core-Fokus216; unabhängiges
Codex-Quell-/Gate-Review ohne Blocker; offline installiertes Wheel mit77
bytegleichen Appdateien; Desktop-/390-/320-Browser mit Zahlen-/SVG-Abgleich.
Diese überlappenden Zählungen werden nicht addiert. Das Loopbackfixture war rein
synthetisch und ist beendet; kein echter VPN-/Gerätenachweis.

**Erster neuer Vollversuch bleibt FAIL:** Core2645 bestanden/60 Skips;
Control3159 bestanden/26 Skips/1 Fehler im neu hinzugefügten FD-Test. Dieser
verglich die Gesamtzahl aller Prozess-FDs (22 vor,19 nach der Projektion).
Ein kontrollierter Gegenversuch schließt drei fremde FDs während einer gültigen
Projektion und reproduziert denselben Fehlertyp (1 erwarteter Fehler/1 Kontrolle).
Das beweist den ungeeigneten globalen Testmaßstab, nicht die konkrete Herkunft
der im Volllauf geschlossenen FDs. Der Test beobachtet jetzt die tatsächlichen
Eigentümerlisten beider Reader und verlangt EBADF für jeden ihrer geöffneten FDs;
eine absichtlich offene reale Handle-Kontrolle muss abgewiesen werden.20
Sicherheits-/FD-Fälle bestehen frisch. Keine Produktänderung oder Skip dafür.

**Danach vollständig neu ausgeführt:** unabhängiges Delta-Review ohne Blocker;
finale Core-Suite2647 bestanden/60 Skips und Control3162 bestanden/26 Skips,
je148 bestandene Subtests, echte Exitcodes0. Logs/JUnit und alle296 vollständigen
Eingaben sind unter `final2-20261221T150657Z/` gebunden. Keine Produktänderung
zwischen den beiden neuen Vollsuiten, keine Pflichtmodulskips. Die erfolgreichen
Läufe vom21. Dezember ersetzen den fehlgeschlagenen Versuch nicht rückwirkend.
Am22. Dezember wurden ihre Originalbelege und identischen Anwendungs-/Testbytes
verifiziert; AP9.4-Fokus erneut52 bestanden. Abschlussdokumente separat geprüft.

Abschlussbelege: `acceptance/ap94-close-20261222/`. Die rohe systemd-Gleichheit
des alten Abschlussrunners scheiterte am zurückgesetzten ExecStart-Buchführungsblock.
Eine ergänzende Prüfung akzeptiert nur diesen konkreten Darstellungsunterschied
und verlangt separat unveränderten MainPID, Start, tatsächliche Prozessargumente,
Konfiguration, gesunden Viewer und17 identische Berichte. Kein Dienstneustart
oder Ursache des Buchführungsresets daraus abgeleitet.

Keine echten Fits, Dienständerungen, Veröffentlichung, Commit oder Push sind
aus dieser Wiederaufnahme abgeleitet. Technische lokale Ergebnisabnahme ist
nicht gleich tatsächlicher VPN-/Geräteworkflow oder persönlicher Nutzerabnahme.
Maßgeblich sind gebundene Receipts, nicht frühere Passed-Flags dieses Dokuments.
