# Grafiken – Standardfall

Alle Diagramme wurden direkt aus dem numerischen Modell mit `python plot_standard.py` generiert.

| Parameter | Wert |
|---|---:|
| Kanallänge | 200 mm |
| Kanalhöhe | 15 mm |
| Mittlere Geschwindigkeit | 0,1 m/s |
| Wandgeschwindigkeiten | 0 m/s |
| Eintrittstemperatur | 20 °C |
| Untere Wand | 10 °C |
| Obere Wand | 0 °C |
| Dichte | 1,1644 kg/m³ |
| Wärmekapazität | 1010 J/(kg K) |
| Wärmeleitfähigkeit | 0,026 W/(m K) |

Die Wärmestromdichte direkt am Eintrittspunkt ist im idealisierten Modell nicht endlich definiert und wird daher nicht dargestellt. Die Konvergenzgrafik stellt den Unterschied zwischen 96/192 Galerkin-Moden, dem unabhängigen Finite-Differenzen-Verfahren (500 Intervalle) sowie den Energiebilanzrest dar.

## 1. Geschwindigkeitsprofil

![Geschwindigkeitsprofil](01-geschwindigkeitsprofil.svg)

[SVG öffnen](01-geschwindigkeitsprofil.svg)

## 2. Temperaturfeld

![Temperaturfeld](02-temperaturfeld.svg)

[SVG öffnen](02-temperaturfeld.svg)

## 3. Temperaturprofile im Querschnitt

![Temperaturprofile im Querschnitt](03-temperaturprofile.svg)

[SVG öffnen](03-temperaturprofile.svg)

## 4. Temperaturentwicklung längs des Kanals

![Temperaturentwicklung längs des Kanals](04-laengstemperaturen.svg)

[SVG öffnen](04-laengstemperaturen.svg)

## 5. Lokale Wandwärmestromdichten

![Lokale Wandwärmestromdichten](05-wandwaermestroeme.svg)

[SVG öffnen](05-wandwaermestroeme.svg)

## 6. Numerische Konvergenz und Energiebilanz

![Numerische Konvergenz und Energiebilanz](06-numerische-konvergenz.svg)

[SVG öffnen](06-numerische-konvergenz.svg)
