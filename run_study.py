"""Generate reproducible temperature and wall heat transfer results."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from heattransfer import Channel, GraetzSolution, FiniteDifferenceSolution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length-mm", type=float, default=200)
    parser.add_argument("--height-mm", type=float, default=15)
    parser.add_argument("--mean-speed", type=float, default=.1)
    parser.add_argument("--lower-speed", type=float, default=0)
    parser.add_argument("--upper-speed", type=float, default=0)
    parser.add_argument("--lower-c", type=float, default=10)
    parser.add_argument("--upper-c", type=float, default=0)
    parser.add_argument("--inlet-c", type=float, default=20)
    parser.add_argument("--modes", type=int, default=96)
    parser.add_argument("--intervals", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    c = Channel(height=args.height_mm/1000, length=args.length_mm/1000,
                mean_speed=args.mean_speed, wall_speed_lower=args.lower_speed,
                wall_speed_upper=args.upper_speed, temperature_lower=args.lower_c+273.15,
                temperature_upper=args.upper_c+273.15, temperature_inlet=args.inlet_c+273.15)
    s = GraetzSolution(c, modes=args.modes)
    refined = GraetzSolution(c, modes=2*args.modes)
    fd = FiniteDifferenceSolution(c, intervals=args.intervals)
    args.output.mkdir(parents=True, exist_ok=True)

    # Exclude inlet corners from flux computation; use log spacing there.
    x = np.unique(np.r_[0, np.geomspace(c.length/10000, c.length, 100),
                        np.linspace(c.length/100, c.length, 150)])
    eta = np.linspace(-1, 1, 201)
    t = s.temperature(x, eta)-273.15
    q = s.wall_flux(x)
    q_ref = refined.wall_flux(x)
    q_fd = fd.wall_flux(x)
    residual = s.energy_residual(x)
    np.savetxt(args.output/"axial.csv", np.column_stack((
        x*1000, s.temperature(x, [0]).ravel()-273.15, s.bulk_temperature(x)-273.15,
        q, q_ref, q_fd, residual)), delimiter=",", comments="",
        header="x_mm,T_center_C,T_bulk_C,q_lower_W_m2,q_upper_W_m2,"
               "q_lower_refined_W_m2,q_upper_refined_W_m2,q_lower_fd_W_m2,q_upper_fd_W_m2,"
               "energy_residual_W_m2")
    np.savetxt(args.output/"eigenvalues.csv", np.column_stack((np.arange(1, len(s.beta)+1), s.beta)),
               delimiter=",", comments="", header="mode,beta")
    np.savez_compressed(args.output/"temperature_field.npz", x_m=x, y_m=eta*c.radius,
                        temperature_C=t)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    ax = axes[0, 0]
    ax.plot(c.velocity(eta), eta*c.radius*1000)
    ax.set(xlabel="Velocity [m/s]", ylabel="y [mm]", title="Velocity profile")
    ax = axes[0, 1]
    field = ax.pcolormesh(x*1000, eta*c.radius*1000, t.T, shading="auto", cmap="inferno")
    fig.colorbar(field, ax=ax, label="Temperature [°C]")
    ax.set(xlabel="x [mm]", ylabel="y [mm]", title="Temperature field")
    ax = axes[1, 0]
    for pos in c.length*np.array([.01, .05, .25, .5, 1]):
        ax.plot(s.temperature([pos], eta)[0]-273.15, eta*c.radius*1000,
                label=f"{pos*1000:.1f} mm")
    ax.set(xlabel="Temperature [°C]", ylabel="y [mm]", title="Cross sections")
    ax.legend()
    ax = axes[1, 1]
    for i, label in enumerate(["Lower wall", "Upper wall"]):
        line, = ax.plot(x[1:]*1000, q[1:, i], label=label)
        ax.plot(x[1:]*1000, q_fd[1:, i], "--", color=line.get_color(), alpha=.7,
                label=f"{label} (FD)")
    ax.set(xscale="log", xlabel="x [mm]", ylabel="Heat flux out [W/m²]",
           title="Wall heat flux (inlet singularity excluded)")
    ax.legend()
    fig.savefig(args.output/"profiles.png", dpi=180)

    # Quantify convergence at physical stations, never at the singular inlet.
    print(f"Length = {c.length*1000:g} mm; Pe_R = {c.peclet:.5f}")
    print("First eigenvalues:", s.beta[:8])
    print("Station [mm] | T_center [C] | q_lower | q_upper | max q refinement | max q FD diff | energy residual")
    for pos in c.length*np.array([.005, .05, .25, .5, 1]):
        a, b = s.wall_flux([pos])[0]
        print(f"{pos*1000:10.3f} {s.temperature([pos], [0])[0,0]-273.15:13.6f} "
              f"{a:10.4f} {b:10.4f} {np.max(abs([a,b]-refined.wall_flux([pos])[0])):13.5g} "
              f"{np.max(abs([a,b]-fd.wall_flux([pos])[0])):13.5g} {s.energy_residual([pos])[0]:13.5g}")
    print(f"Results: {args.output.resolve()}; flux at x=0 is undefined (NaN).")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
