import unittest

import numpy as np

from heattransfer import Channel, GraetzSolution, FiniteDifferenceSolution


class Validation(unittest.TestCase):
    def setUp(self):
        self.channel = Channel()
        self.solution = GraetzSolution(self.channel, modes=96)

    def test_geometry_and_velocity(self):
        c = self.channel
        self.assertEqual(c.length, 0.2)
        np.testing.assert_allclose(c.velocity([-1, 0, 1]), [0, .15, 0])
        moving = Channel(wall_speed_lower=.03, wall_speed_upper=.08)
        np.testing.assert_allclose(moving.velocity([-1, 1]), [.03, .08])
        eta = np.linspace(-1, 1, 10001)
        self.assertAlmostEqual(np.trapezoid(moving.velocity(eta), eta)/2, .1, places=7)

    def test_stationary_wall_eigenvalues_and_nusselt(self):
        np.testing.assert_allclose(self.solution.beta[:4],
                                   [1.68159532, 3.67229038, 5.66985735, 7.66880876],
                                   rtol=2e-6)
        self.assertAlmostEqual(8*self.solution.beta[0]**2/3, 7.541, places=3)

    def test_plug_flow_eigenvalues(self):
        c = Channel(wall_speed_lower=.1, wall_speed_upper=.1)
        s = GraetzSolution(c, modes=24)
        np.testing.assert_allclose(s.beta[:8], np.arange(1, 9)*np.pi/2*np.sqrt(1.5),
                                   rtol=1e-10)

    def test_wall_temperature_and_inlet(self):
        s = self.solution
        np.testing.assert_allclose(s.temperature([0, .01, .2], [-1, 1]),
                                   [[283.15, 273.15]]*3, atol=1e-10)
        np.testing.assert_allclose(s.temperature([0], [-.8, 0, .8]), 293.15)
        self.assertTrue(np.all(np.isnan(s.wall_flux([0]))))

    def test_reference_case(self):
        s = self.solution
        x = [.01, .05, .1, .2]
        np.testing.assert_allclose(s.temperature(x, [0]).ravel()-273.15,
                                   [19.98994, 17.36952, 13.58499, 9.09267], atol=.015)
        np.testing.assert_allclose(s.wall_flux(x),
                                   [[75.329, 150.658], [41.245, 83.738],
                                    [24.551, 60.552], [2.924, 37.630]], atol=.6)

    def test_independent_fd_and_energy_balance(self):
        for c in [self.channel, Channel(wall_speed_lower=.03, wall_speed_upper=.08)]:
            s = GraetzSolution(c, modes=96)
            fd = FiniteDifferenceSolution(c, intervals=500)
            x = [.01, .05, .2]
            eta = np.linspace(-1, 1, 51)
            np.testing.assert_allclose(s.temperature(x, eta), fd.temperature(x, eta), atol=.035)
            np.testing.assert_allclose(s.wall_flux(x), fd.wall_flux(x), atol=.8)
            self.assertLess(np.max(np.abs(s.energy_residual(x))), .8)

    def test_fully_developed_conduction(self):
        q = self.solution.wall_flux([5])[0]
        np.testing.assert_allclose(q, [-.026*10/.015, .026*10/.015], atol=1e-6)

    def test_reverse_flow_is_rejected(self):
        for c in [Channel(wall_speed_lower=-.01), Channel(wall_speed_lower=1, wall_speed_upper=1)]:
            with self.assertRaises(ValueError):
                GraetzSolution(c)


if __name__ == "__main__":
    unittest.main()
