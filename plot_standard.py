"""Reproduce the SVG figures for the project's default geometry and fluid."""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from heattransfer import Channel, GraetzSolution, FiniteDifferenceSolution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/standard"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    c = Channel()
    s = GraetzSolution(c, modes=96)
    refined = GraetzSolution(c, modes=192)
    fd = FiniteDifferenceSolution(c, intervals=500)

    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.labelcolor": "#243247",
        "xtick.color": "#243247", "ytick.color": "#243247",
        "grid.color": "#d9e1eb", "grid.alpha": .8,
        "svg.fonttype": "none", "svg.hashsalt": "graetz-standard",
        "figure.facecolor": "white",
    })
    blue, red, teal, purple = "#1363a4", "#bc442a", "#008578", "#7551b4"
    subtitle = (f"L = {c.length*1000:g} mm · h = {c.height*1000:g} mm · "
                f"ū = {c.mean_speed:g} m/s · Tₑ = {c.temperature_inlet-273.15:g} °C")
    def figure(title, note=subtitle):
        fig, ax = plt.subplots(figsize=(8, 4.7))
        fig.text(.11, .96, title, fontsize=18, fontweight="bold", color="#17263b", va="top")
        fig.text(.11, .89, note, fontsize=10, color="#52647b", va="top")
        fig.subplots_adjust(left=.12, right=.95, bottom=.15, top=.8)
        ax.set_axisbelow(True)
        ax.grid(True, linewidth=.7)
        return fig, ax

    def save(fig, name):
        fig.savefig(args.output / (name + ".svg"), dpi=160, metadata={"Date": None})
        plt.close(fig)

    eta = np.linspace(-1, 1, 241)
    y = eta * c.radius * 1000

    fig, ax = figure("Geschwindigkeitsprofil")
    ax.plot(c.velocity(eta), y, lw=2.7, color=blue)
    ax.axvline(c.mean_speed, color=teal, ls="--", label="Mittlere Geschwindigkeit")
    ax.axhline(0, color="#9aabba", lw=.9)
    ax.set(xlabel="Axiale Geschwindigkeit u [m/s]", ylabel="Querkoordinate y [mm]",
           ylim=(-c.radius*1000, c.radius*1000), xlim=(0, max(c.velocity(eta))*1.13))
    ax.legend(loc="upper right", frameon=False)
    save(fig, "01-geschwindigkeitsprofil")

    fig, ax = figure("Temperaturfeld im Kanal")
    x = np.linspace(0, c.length, 501)
    t = s.temperature(x, eta)-273.15
    m = ax.pcolormesh(x*1000, y, t.T, shading="auto", cmap="inferno",
                      vmin=c.temperature_upper-273.15, vmax=c.temperature_inlet-273.15,
                      rasterized=True)
    ax.grid(False)
    ax.set(xlabel="Abstand vom Eintritt x [mm]", ylabel="Querkoordinate y [mm]",
           xlim=(0, c.length*1000), ylim=(y.min(), y.max()))
    fig.colorbar(m, ax=ax, label="Temperatur [°C]", pad=.025)
    ax.text(.99, .03, "Untere Wand: 10 °C", transform=ax.transAxes,
            va="bottom", ha="right", color="white", fontsize=9)
    ax.text(.99, .98, "Obere Wand: 0 °C", transform=ax.transAxes,
            va="top", ha="right", color="white", fontsize=9)
    save(fig, "02-temperaturfeld")

    fig, ax = figure("Temperaturprofile im Querschnitt")
    positions = np.array([.005, .05, .25, .5, 1])*c.length
    colors = ["#9f3d54", "#d37922", teal, blue, purple]
    for pos, color in zip(positions, colors):
        ax.plot(s.temperature([pos], eta)[0]-273.15, y, lw=2.2, color=color,
                label=f"x = {pos*1000:g} mm")
    ax.set(xlabel="Temperatur [°C]", ylabel="Querkoordinate y [mm]",
           ylim=(y.min(), y.max()), xlim=(-.5, 21))
    ax.legend(loc="center left", frameon=True, facecolor="white", framealpha=.95)
    save(fig, "03-temperaturprofile")

    fig, ax = figure("Temperaturentwicklung längs des Kanals")
    ax.plot(x*1000, s.temperature(x, [0]).ravel()-273.15, color=blue, lw=2.5,
            label="Kanalmitte")
    ax.plot(x*1000, s.bulk_temperature(x)-273.15, color=teal, lw=2.5,
            label="Massenstromgewichtete Mischtemperatur")
    ax.axhline(c.temperature_lower-273.15, color=red, ls="--", label="Untere Wand")
    ax.axhline(c.temperature_upper-273.15, color=purple, ls="--", label="Obere Wand")
    ax.set(xlabel="Abstand vom Eintritt x [mm]", ylabel="Temperatur [°C]",
           xlim=(0, c.length*1000), ylim=(-.5, 21))
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=.95)
    save(fig, "04-laengstemperaturen")

    fig, ax = figure("Lokale Wandwärmestromdichten",
                     "Positiv: Wärme verlässt das Fluid · x = 0 mathematisch singulär")
    xp = np.geomspace(c.length/2000, c.length, 400)
    q = s.wall_flux(xp)
    qfd = fd.wall_flux(xp)
    for i, label, color in [(0, "Untere Wand (10 °C)", red), (1, "Obere Wand (0 °C)", blue)]:
        ax.plot(xp*1000, q[:, i], color=color, lw=2.4, label=label)
        ax.plot(xp[::20]*1000, qfd[::20, i], color=color, marker="o", markersize=3,
                markerfacecolor="white", ls="none")
    ax.plot([], [], "o", markersize=4, color="#4d6076", markerfacecolor="white",
            label="Finite Differenzen")
    ax.set(xscale="log", xlabel="Abstand vom Eintritt x [mm] (logarithmisch)",
           ylabel="Wärmestromdichte q″ [W/m²]", xlim=(xp[0]*1000, c.length*1000))
    ax.legend(loc="upper right", frameon=False)
    save(fig, "05-wandwaermestroeme")

    fig, ax = figure("Numerische Konvergenz und Energiebilanz",
                     "Galerkin: 96 bzw. 192 Moden · Finite Differenzen: 500 Intervalle")
    eps = 1e-12
    ax.plot(xp*1000, np.maximum(np.max(abs(q-refined.wall_flux(xp)), axis=1), eps),
            lw=2, color=blue, label="Max. |q₉₆ − q₁₉₂|")
    ax.plot(xp*1000, np.maximum(np.max(abs(q-qfd), axis=1), eps),
            lw=2, color=teal, label="Max. |q₉₆ − qFD|")
    ax.plot(xp*1000, np.maximum(abs(s.energy_residual(xp)), eps),
            lw=2, color=purple, label="|Energiebilanzrest|")
    ax.set(xscale="log", yscale="log", xlabel="Abstand vom Eintritt x [mm]",
           ylabel="Absolute Abweichung [W/m²]", xlim=(xp[0]*1000, c.length*1000))
    ax.legend(loc="upper right", frameon=False)
    save(fig, "06-numerische-konvergenz")

    print(f"Generated six standard figures in {args.output}")


if __name__ == "__main__":
    main()
