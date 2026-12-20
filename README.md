# Heat transfer in laminar flow between parallel plates with moving walls

This is a numerical continuation of Felix Biallas' 2021 study project. The historical script
`Heatransfer_between_parallel_plates.py` is unchanged. The new implementation uses SI units,
**200 mm channel length**, a stable weighted eigenvalue solver, and an independent
finite-difference reference. No TensorFlow is needed.

## Run

Python 3.11 or newer:

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python run_study.py --show
```

All defaults match the original settings except the corrected length and the assignment
of wall temperatures according to the original comments (lower 10 °C, upper 0 °C).

Example with moving walls (m/s):

```powershell
python run_study.py --lower-speed 0.03 --upper-speed 0.08 --output results_moving
```

Run `python run_study.py --help` for additional parameters. The output directory contains
a PNG with the thermal field and profiles, a CSV with axial values, wall fluxes from
both methods and energy residual, an eigenvalue CSV and a NumPy field dataset.
The console compares mode refinement and finite differences at selected stations.
NaN denotes the undefined wall flux exactly at the discontinuous inlet. It is not zero.

## Model and derivation

Let R = h/2, eta = y/R, x be the physical axial coordinate, C the mean velocity,
w = (U_lower + U_upper)/2 and dw = U_upper - U_lower.
The fully developed Couette–Poiseuille velocity is

    u = 1.5(C-w)(1-eta²) + w + dw eta/2

The profile satisfies both wall velocities and its cross-sectional mean is C.
The thermal model assumes constant fluid properties, fully developed laminar flow,
prescribed wall temperatures, no axial conduction, and no viscous dissipation:

    u dT/dx = alpha/R² d²T/deta²
    alpha = conductivity/(rho cp)
    Pe_R = C R/alpha

Subtract the linear wall-temperature profile Tw(eta) = (Tl+Tu)/2 + (Tu-Tl)eta/2.
With theta = T - Tw (in K) and f = u/(1.5 C), separation of variables gives

    -B_n'' = beta_n² f B_n,  B_n(-1)=B_n(1)=0
    T = Tw + sum A_n B_n exp[-2 beta_n² x/(3 Pe_R R)]
    A_n = integral(f (Tin-Tw) B_n) / integral(f B_n²)

The original power-series recurrence is analytically consistent with this equation,
but the direct Taylor sums lose precision at large beta near the walls. The old
eigenvalue search also inverts a matrix that should become singular at the root,
uses global state to select eigenfunctions and does not project the actual inlet profile.

### Stable eigenfunction computation

We expand B in the orthonormal sine basis s_j = sin(j pi (eta+1)/2).
The boundary conditions are satisfied automatically; symmetric generalized
eigenproblem K v = beta² M v has K_jj = (j pi/2)² and
M_ij = integral f s_i s_j (Gaussian quadrature).
The modes are normalized using M, then projected against the inlet temperature.

The second method uses centered finite differences on the interior of a uniform
grid. A diagonal similarity transform gives a symmetric tridiagonal eigenproblem.
This solves the same PDE with independent spatial discretization.

### Heat-transfer quantities

    q_lower = +lambda/R dT/deta at eta=-1
    q_upper = -lambda/R dT/deta at eta=+1
    T_bulk = integral u T / integral u

Positive heat flux leaves the fluid; the signs are outward-normal signs.
Per unit plate width, rho C h cp dT_bulk/dx + q_lower + q_upper = 0.
The energy residual in axial.csv is this equation's numerical residual.
Increasing modes and intervals should reduce errors away from the inlet.

## Validation targets

Default: h=15 mm, L=200 mm, C=0.1 m/s, rho=1.1644 kg/m³,
cp=1010 J/(kg K), lambda=0.026 W/(m K), Tin=20 °C, walls 10 and 0 °C.
Pe_R = 33.92435. Independent direct ODE shooting gives:

| x mm | Center °C | Lower wall W/m² | Upper wall W/m² |
|---:|---:|---:|---:|
| 10 | 19.98994 | 75.329 | 150.658 |
| 50 | 17.36952 | 41.245 | 83.738 |
| 100 | 13.58499 | 24.551 | 60.552 |
| 200 | 9.09267 | 2.924 | 37.630 |

Other checks: velocity endpoints and mean, plug-flow analytical eigenvalues,
stationary-wall first eigenvalues (1.681595, 3.672290, 5.669857, 7.668809),
equal wall-temperature fully-developed Nusselt number based on hydraulic diameter
4R: 8 beta_1²/3 = 7.541, and the long-channel conductive limit of ±17.333 W/m²
for these unequal walls. Tests include asymmetric moving walls and energy balance.

Reference: [Heat transfer lecture notes, Chapter 6, Table 6.2](https://opencourses.emu.edu.tr/pluginfile.php/1146/mod_resource/content/0/Lecture_Notes/Chapter_6.pdf);
[Caltech fluid dynamics, Couette flow](https://brennen.caltech.edu/fluidbook/basicfluiddynamics/Navierstokesexactsolutions/couetteflow.pdf).

## Validity and future work

- The inlet and fixed wall temperatures conflict at the two inlet corners. The
  idealized Graetz model has an unbounded local heat flux there. The code displays
  wall values at the corners, inlet values in the interior, and NaN for flux at x=0.
  High modes are required near x=0: compare refinements, do not trust a fixed
  truncation in the first few grid cells.
- Nonpositive interior velocity or reversed wall velocity is rejected: recirculation
  needs axial boundary conditions, not the current forward-marching formulation.
- Axial conduction, viscous heating, hydrodynamic entry effects and experimental
  validation are not included. Material viscosity was not supplied; laminarity
  and neglect of dissipation must be checked for new physical conditions.
- Next: extended Graetz equation including axial conduction and defined upstream/
  downstream boundary conditions; compare the near-inlet solution with this model.

## Standard-case figures

[Open the gallery of six scientific plots](docs/standard/README.md).
The SVGs are tracked in Git and can be regenerated with `python plot_standard.py`.

![Temperature field](docs/standard/02-temperaturfeld.svg)
