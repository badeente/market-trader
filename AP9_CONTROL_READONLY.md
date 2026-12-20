# AP9.1 — lesender Control-Bereich: Aufbau und Prüfumfang

**Abnahme 13. Dezember 2026: AP9.1 technisch und über echten VPN-Zugang bestanden.
Kein permanenter Rollout und kein Abschluss des gesamten AP9-Workflows.**

Beide frischen vollständigen Suiten sind grün: Core2582/44Skips,
Control2795/26Skips, keine Fehler und unveränderte Eingaben. Der freigegebene
lesende QA-Listener wurde nach einem ersten Fenster ohne Clientteilnahme erneut
mit Andreas abgestimmt. Das zweite Fenster lieferte Seite und Stylesheet vollständig
mit HTTP 200 an den echten VPN-Peer `10.6.0.2`; Andreas bestätigt das Laden der
neuen Control-Seite (`1581650359925997660`). Tatsächliche zweite-LAN-Ablehnung
ist ebenfalls bestätigt. Anschließend den QA-Listener sauber beendet: Port `8087`
ist geschlossen, keine Channels, Dispatcher-Worker oder wartenden Requests verbleiben.
Keine Trainings-/Queue-Aktivierung oder AP9.2-Umsetzung. Nachweise unter
`acceptance/ap91-20261211T124623Z/vpn-window2-20261213T122207Z/`.
Maßgeblicher Stand: [AP9_STATUS.md](AP9_STATUS.md).
Die nachfolgenden datierten Zwischenstände und Fehlversuche sind historisch.

**Prüfstand 12. Dezember 2026:** LOGIC-03 ist nach der ausdrücklich bestätigten
Zusatzrunde (`1581403531406090301`) per RED→GREEN behoben. Das erneute unabhängige
Exact-Byte-Review ist ohne offene Blocker bestanden. Aktuelle254fokussierte Tests,
frisches isoliertes R4-Wheel und Browser-QA bei1440/390/320Pixeln sind grün.
Die vollständige Core-Suite ist mit2573bestandenen,44übersprungenen Fällen und
1Fehler im unveränderten AP5-Abbruchtest beendet; die Control-Suite wurde noch nicht
begonnen. Das lokale Control-Code-Review bleibt grün, die vollständige Phase aber
nicht abgenommen. Der erlaubte höchstens30minütige VPN-QA-Test bleibt bis zur
geklärten Regression und erfolgreichem Suitenabschluss ungestartet.
Details: [AP9_STATUS.md](AP9_STATUS.md).
Freigabe: Andreas, Discord `1580928491665367222`. AP9.2/9.3, echte Fits, GPU,
Commit/Push und dauerhafter Livebetrieb sind davon nicht umfasst.

## Gelieferter enger Funktionsumfang

- Eigenständige Flask-App `market_trader.control_web.create_app(config)` mit
  deutscher Referenz-/Einstellungsanzeige und lesender Elternprojektion.
- Eigenständiger, auf Waitress3.0.2 geprüfter Transport/CLI
  `market-trader-control` in `control_server.py`. Keine Änderungen am alten Viewer.
- Ganze App einschließlich Assets, Fehler und Health nur für echte VPN-Socketquellen
  `10.6.0.0/24`; Host und Origin exakt. Forwarded-Header verleihen keine Identität.
- Framework-CSRF, host-only/HttpOnly/SameSiteStrict-Cookie unter `/control/`,
  no-store/CSP/nosniff/frameDENY und escaped Templates.
- Entwurfsanlage/Submit/Abbruch/Jobverarbeitung bleiben abgeschaltet. Gültiges
  JSON mit richtiger Origin und gültigem CSRF bekommt409 `phase_disabled`.
  Es gibt keine Queue-/DB-Erzeugung und keinen Trainer-/Worker-/Numerikimport.
- Unbekannte Entwürfe404. Referenzen stammen nur aus der privaten gepinnten
  Katalogkonfiguration; keine vom Browser gelieferten Dateipfade.

## Abhängigkeiten und Paket

Core bleibt dependencyfrei. Das optionale Extra `control` ergänzt Flask3.1.3,
Flask-WTF1.3.0 und Waitress3.0.2. Die vollständigen tatsächlich getesteten
CPython3.14/Linux-x86_64-Wheels sind getrennt gehasht:

- `requirements/ap9-control-lock.txt` — Runtime, ohne Torch/NumPy und ohne pytest.
- `requirements/ap9-control-test-lock.txt` — Runtime plus Testwerkzeuge.

Installation nur in einer eigenen Umgebung, nicht im laufenden Reportviewer:

```sh
python -m pip install --require-hashes -r requirements/ap9-control-lock.txt
python -m pip install --no-deps /private/accepted/market_trader-0.0.0-py3-none-any.whl
python -m pip check
market-trader-control --config /private/control.json --check
```

`--check` prüft die private Konfiguration und Eltern ohne Listener. Der Aufruf
**ohne** `--check` würde den neuen Listener öffnen und ist ein eigener, bewusst
zu autorisierender Betriebs-/QA-Schritt; dieses Dokument startet nichts.
Es gibt keinen CLI-Schalter für TESTING, einen anderen Quellkreis oder Proxytrust.

## Private Konfiguration

JSON-Datei: aktueller Eigentümer, exakt0600, regulär, ein Hardlink, keine Symlinks,
höchstens16KiB und keine doppelten Schlüssel/Nichtfinite-Werte. Browser-Requests
können diese Konfiguration nicht verändern.

Pflichtfelder:

```json
{
  "SECRET_KEY_FILE": "/private/control-secrets/session.key",
  "CONTROL_STAGE": "AP9.1",
  "CONTROL_ORIGIN": "http://10.10.1.136:8087",
  "CONTROL_ALLOWED_NETWORKS": ["10.6.0.0/24"],
  "CONTROL_TRAINING_ENABLED": false,
  "CONTROL_WORKER_ENABLED": false,
  "CONTROL_PARENT_CATALOG": [
    {
      "public_id": "mlp-reference-20261208",
      "registry": "/private/approved-mlp-registry",
      "run_id": "run-b85c5d750afe4c6cae7c592b9a36825a",
      "config_sha256": "sha256:2b68dbbf3b5279865ecd59f06f92a9bdb64e9150cf6e94899227198f2599aa76",
      "manifest_sha256": "sha256:8975998d1579d4685cda1e1fa9a5f88e486765300c47952234389820fbdb13f7"
    }
  ]
}
```

Platzhalterpfade sind durch vorher überprüfte private Pfade zu ersetzen; keine
Registry kopieren oder Schlüssel erzeugen, bloß weil dieses Beispiel existiert.
Schlüssel nie in Git, URL, Logs oder Providerkonfiguration. HTTP über routerseitig
terminiertes VPN ist weiterhin kein Ende-zu-Ende-TLS. Secure-Cookie bleibt wegen
HTTP bewusst aus; es wird kein zusätzliches Login behauptet.

## Transportgrenzen

Der Socket-Accept-Guard verwirft nicht zugelassene Peers **vor** HTTPChannel und
WSGI-Handler. Flask prüft REMOTE_ADDR zusätzlich, ersetzt diese frühe Grenze aber
nicht. Testmodi dürfen nur Loopback binden und sind keine echte VPN-Abnahme.

- Öffentliche inklusive Grenzen:8192Bytes für Body und Requestline/Headerblock.
  Waitress3.0.2 vergleicht exklusiv (`>=`); seine internen Werte müssen deshalb8193
  sein. Exakte8192- und überschreitende8193-Byte-Socketfälle sind getrennt getestet.
- Max16aktive HTTP-Kanäle,2Threads,16TCP-Backlog; interne Waitress-map hat zusätzlich
  Listener/Trigger. In-/Out-Puffer begrenzt, kein Request-Lookahead.
- Idle10s, absolute Verbindungslaufzeit30s. Der Socketabbruch beendet keine
  beliebige synchrone Dateiprüfung; diese braucht eigene Bytes-/Inventargrenzen.
- Transfer-Encoding, doppelte Host-/Content-Length, obsolete Faltung,
  Unterstrich-Headeraliase und ungültige Content-Length werden vor WSGI verworfen.
- Shutdown schließt auch Kanalpuffer, weckt blockierte Ausgabeschreiber und wartet
  auf Dispatcherthreads. Bindfehler dürfen keine Threads hinterlassen.

## Nachweise richtig einordnen

Vor dem ersten Sicherheitsreview bestanden177fokussierte Tests. Das Review fand
anschließend drei echte Lücken: unbeschränkte Eltern-/Artefaktprüfung, einen
installationsabhängigen Secret-Ablagecheck und den exakten Bodygrenzfall. Frühere
Wheel-/Browsernachweise gehören zu dieser Vorversion und sind **keine finale
Sicherheitsabnahme**. Fehlgeschlagene Versuche bleiben als Evidenz erhalten.

Ein erster echter Browserlauf prüfte das separat installierte Wheel bei
1440/390/320Pixeln,29gespeicherte Referenzwerte pro Ansicht, abgesperrte Buttons,
CSS, CSP-konformen Betrieb ohne Seitenskripte und gültigen Browser-CSRF bis zum
abgeschalteten Pfad. Dafür wurde eine **private Loopback-Testbrücke mit explizit
simulierter WSGI-Peeradresse** benutzt. Sie wurde anschließend beendet. Das ist
weder ein echter VPN-Positivtest noch ein Deployment. Ein Treiberfehler im ersten
Versuch (Desktopscrollbar als Layoutüberlauf interpretiert) wurde getrennt erhalten.

Vor vollständiger AP9.1-Abnahme nötig: Korrekturen und erneutes unabhängiges Review,
frische Suiten/Paket-/Browserprüfung der akzeptierten Bytes und **eigener echter
VPN-Client-Positivtest plus Ablehnung vom zweiten LAN-Host** am neuen Control-Dienst.
Ohne Freigabe für einen kurzlebigen QA-Listener und Mitwirkung eines VPN-Clients
bleibt dieser letzte Teil offen. Keine LAN-Ausnahme oder fingierte Peeradresse
als Ersatz in den Produktionscode übernehmen.

Private Evidenz unter `acceptance/ap91-20261211T124623Z/`; nicht Git/Webroot.
Maßgeblicher aktueller Abschlussstand: [AP9_STATUS.md](AP9_STATUS.md).
