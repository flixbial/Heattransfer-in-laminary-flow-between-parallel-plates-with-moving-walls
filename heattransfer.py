"""Thermally developing, fully developed laminar Couette–Poiseuille flow.

All inputs use SI units; temperatures in K, x in m, eta = y / R.
The returned wall heat flux is positive OUT of the fluid at both walls.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.special import roots_legendre


@dataclass(frozen=True)
class Channel:
    height: float = .015
    length: float = .200
    mean_speed: float = .1
    wall_speed_lower: float = 0.
    wall_speed_upper: float = 0.
    temperature_lower: float = 283.15  # TW2 in original comments
    temperature_upper: float = 273.15  # TW1 in original comments
    temperature_inlet: float = 293.15
    density: float = 1.1644
    cp: float = 1010.
    conductivity: float = .026

    @property
    def radius(self):
        return self.height / 2

    @property
    def alpha(self):
        return self.conductivity / (self.density * self.cp)

    @property
    def peclet(self):
        return self.mean_speed * self.radius / self.alpha

    @property
    def wall_gradient(self):
        return (self.temperature_upper - self.temperature_lower) / 2

    def wall_profile(self, eta):
        return (self.temperature_upper + self.temperature_lower) / 2 + self.wall_gradient * np.asarray(eta)

    def velocity(self, eta):
        eta = np.asarray(eta)
        w = (self.wall_speed_lower + self.wall_speed_upper) / 2
        dw = self.wall_speed_upper - self.wall_speed_lower
        return 1.5 * (self.mean_speed - w) * (1 - eta**2) + w + dw * eta / 2

    def weight(self, eta):
        return self.velocity(eta) / (1.5 * self.mean_speed)

    def validate(self):
        if not np.all(np.isfinite(list(vars(self).values()))):
            raise ValueError("All inputs must be finite.")
        if min(self.height, self.length, self.mean_speed, self.density, self.cp,
               self.conductivity) <= 0:
            raise ValueError("Geometry, mean velocity and material properties must be positive.")
        if min(self.temperature_lower, self.temperature_upper, self.temperature_inlet) <= 0:
            raise ValueError("Absolute temperatures must be positive.")
        if min(self.wall_speed_lower, self.wall_speed_upper) < 0:
            raise ValueError("Reverse flow requires a different thermal boundary-value model.")
        w = (self.wall_speed_lower + self.wall_speed_upper) / 2
        a = 1.5 * (w - self.mean_speed)
        if a > 0:
            vertex = -(self.wall_speed_upper - self.wall_speed_lower) / (4 * a)
            if -1 < vertex < 1 and self.velocity(vertex) <= 0:
                raise ValueError("Nonpositive internal velocity invalidates axial marching.")


def _coordinates(x, eta):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    if (x.ndim != 1 or eta.ndim != 1 or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(eta)) or np.any(x < 0) or np.any(abs(eta) > 1)):
        raise ValueError("Use finite 1-D coordinates: x >= 0 and -1 <= eta <= 1.")
    return x, eta


def _apply_inlet_and_walls(t, x, eta, c):
    # The inlet and fixed wall values are incompatible at their two corners.
    # Return the wall value at those points and the inlet value in the interior.
    t[x == 0, :] = c.temperature_inlet
    t[:, eta == -1] = c.temperature_lower
    t[:, eta == 1] = c.temperature_upper
    return t


class GraetzSolution:
    """Rayleigh–Ritz (sine Galerkin) solution of -B'' = beta² f B.

    Sines satisfy both homogeneous Dirichlet conditions exactly. The weighted
    mass matrix is symmetric positive definite for strictly forward flow.
    Unlike the monomial expansion, it avoids subtracting huge Taylor terms.
    """
    def __init__(self, channel=Channel(), modes=96):
        channel.validate()
        if not isinstance(modes, int) or modes < 2:
            raise ValueError("modes must be an integer >= 2.")
        self.channel = channel
        self.k = np.arange(1, modes + 1) * np.pi / 2
        eta, q = roots_legendre(4 * modes)
        s = self._sines(eta)
        weighted = q * channel.weight(eta)
        m = s.T @ (weighted[:, None] * s)
        eigenvalues, self.vectors = eigh(np.diag(self.k**2), m)
        self.beta = np.sqrt(eigenvalues)
        # scipy.linalg.eigh normalizes V.T @ M @ V to the identity.
        self.coefficients = self.vectors.T @ (s.T @ (
            weighted * (channel.temperature_inlet - channel.wall_profile(eta))))
        self.decay = 2 * eigenvalues / (3 * channel.peclet * channel.radius)
        self.bulk_modes = (weighted @ s @ self.vectors) / np.sum(weighted)
        self.bulk_wall = weighted @ channel.wall_profile(eta) / np.sum(weighted)

    def _sines(self, eta):
        return np.sin((np.asarray(eta)[:, None] + 1) * self.k)

    def _amplitudes(self, x):
        x, _ = _coordinates(x, [0])
        return np.exp(-x[:, None] * self.decay) * self.coefficients

    def temperature(self, x, eta):
        x, eta = _coordinates(x, eta)
        t = self._amplitudes(x) @ (self._sines(eta) @ self.vectors).T + self.channel.wall_profile(eta)
        return _apply_inlet_and_walls(t, x, eta, self.channel)

    def wall_flux(self, x):
        x, _ = _coordinates(x, [0])
        derivatives = np.cos(np.array([[0.], [2.]]) * self.k) * self.k
        gradient = self._amplitudes(x) @ (derivatives @ self.vectors).T + self.channel.wall_gradient
        flux = gradient * self.channel.conductivity / self.channel.radius * np.array([1., -1.])
        # Do not present a finite, truncation-dependent flux at the singular inlet.
        flux[x == 0, :] = np.nan
        return flux

    def bulk_temperature(self, x):
        x, _ = _coordinates(x, [0])
        t = self.bulk_wall + self._amplitudes(x) @ self.bulk_modes
        t[x == 0] = self.channel.temperature_inlet
        return t

    def energy_residual(self, x):
        """q_lower + q_upper + m_dot' cp dT_bulk/dx, in W/m²."""
        c = self.channel
        derivative = -(self._amplitudes(x) * self.decay) @ self.bulk_modes
        return self.wall_flux(x).sum(axis=1) + c.density * c.mean_speed * c.height * c.cp * derivative


class FiniteDifferenceSolution:
    """Independent centered finite-difference discretization across the gap.

    Diagonal similarity transform gives a symmetric tridiagonal matrix.
    Axial evolution is solved exactly for the semi-discrete system, without
    time-marching step-size error.
    """
    def __init__(self, channel=Channel(), intervals=500):
        channel.validate()
        if not isinstance(intervals, int) or intervals < 4:
            raise ValueError("intervals must be an integer >= 4.")
        self.channel = channel
        self.eta = np.linspace(-1, 1, intervals + 1)
        self.step = 2 / intervals
        inner = self.eta[1:-1]
        f = channel.weight(inner)
        self.sqrt_f = np.sqrt(f)
        d = 2 / (self.step**2 * f)
        e = -1 / (self.step**2 * self.sqrt_f[:-1] * self.sqrt_f[1:])
        values, self.vectors = eigh_tridiagonal(d, e)
        self.decay = 2 * values / (3 * channel.peclet * channel.radius)
        self.coefficients = self.vectors.T @ (
            self.sqrt_f * (channel.temperature_inlet - channel.wall_profile(inner)))

    def grid_temperature(self, x):
        x, _ = _coordinates(x, [0])
        amplitudes = np.exp(-x[:, None] * self.decay) * self.coefficients
        t = np.zeros((len(x), len(self.eta)))
        t[:, 1:-1] = (amplitudes @ self.vectors.T) / self.sqrt_f
        t += self.channel.wall_profile(self.eta)
        return _apply_inlet_and_walls(t, x, self.eta, self.channel)

    def temperature(self, x, eta):
        x, eta = _coordinates(x, eta)
        t = np.array([np.interp(eta, self.eta, row) for row in self.grid_temperature(x)])
        return _apply_inlet_and_walls(t, x, eta, self.channel)

    def wall_flux(self, x):
        x, _ = _coordinates(x, [0])
        t = self.grid_temperature(x)
        lower = (-3*t[:, 0] + 4*t[:, 1] - t[:, 2]) / (2*self.step)
        upper = (3*t[:, -1] - 4*t[:, -2] + t[:, -3]) / (2*self.step)
        flux = np.column_stack((lower, -upper)) * self.channel.conductivity / self.channel.radius
        flux[x == 0, :] = np.nan
        return flux
