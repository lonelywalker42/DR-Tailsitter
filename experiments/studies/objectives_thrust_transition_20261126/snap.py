"""Physical fourth position derivative from a speed/flight-path-angle spline."""
from __future__ import annotations

import math
import numpy as np
from scipy.integrate import quad


def tangent_normal(v, g):
    """Third derivative of velocity expressed in its local flight-path basis."""
    V, dV, ddV, dddV = v
    _, dg, ddg, dddg = g
    tangent = dddV-3*dV*dg**2-3*V*dg*ddg
    normal = 3*ddV*dg+3*dV*ddg+V*dddg-V*dg**3
    return tangent, normal


def gauss_layout(edges, order):
    abscissa, weights = np.polynomial.legendre.leggauss(order)
    size = .5*np.diff(edges)
    ctr = .5*(edges[:-1]+edges[1:])
    return (ctr[:, None]+size[:, None]*abscissa).ravel(), (size[:, None]*weights).ravel()


def physical_snap(spline, phase, duration):
    y = [spline(phase, nu=k)/duration**k for k in range(4)]
    v, g = zip(*(np.moveaxis(x, -1, 0) for x in y))
    along, across = tangent_normal(v, g)
    cos, sin = np.cos(g[0]), np.sin(g[0])
    return np.stack((along*cos-across*sin, along*sin+across*cos), axis=-1)


def integral(spline, duration, order=26):
    pt, w = gauss_layout(np.unique(spline.t), order)
    value = physical_snap(spline, pt, duration)
    return float(duration*np.dot(w, np.sum(value**2, axis=-1)))


def independent_integral(spline, duration):
    """Differentiate the Cartesian complex velocity by the product rule and integrate adaptively."""
    def square(s):
        (V, g), (v1, g1), (v2, g2), (v3, g3) = [spline(s, nu=k)/duration**k for k in range(4)]
        ez = np.exp(1j*g)
        z = np.array([ez, 1j*g1*ez, (1j*g2-g1*g1)*ez,
                      (1j*g3-3*g1*g2-1j*g1**3)*ez])
        value = np.dot([V, 3*v1, 3*v2, v3], z[::-1])
        return float(abs(value)**2*duration)

    knots = np.unique(spline.t)
    return sum(quad(square, lo, hi, epsabs=1.e-9, epsrel=1.e-10)[0]
               for lo, hi in zip(knots[:-1], knots[1:]))


def analytic_checks():
    # r=(t**5, 0), so snap=120*t. With fixed angular velocity and V,
    # snap norm for the circular path is V*omega**3.
    t, w = gauss_layout(np.array([0., 1., 2.]), 8)
    z = 0*t
    along, across = tangent_normal((5*t**4, 20*t**3, 60*t**2, 120*t), (z, z, z, z))
    poly = np.dot(w, along**2+across**2)
    omega, V, duration = -.9, 3.2, 2.
    along, across = tangent_normal((V+z, z, z, z), (omega*t, omega+z, z, z))
    circular = np.dot(w, along**2+across**2)
    exact = [4800*duration**3, V**2*omega**6*duration]
    values = [poly, circular]
    assert all(math.isclose(f, r, rel_tol=1.e-13) for f, r in zip(values, exact))
    return dict(computed=values, analytic=exact)


def objective_expression(lifted, order=26):
    import casadi as ca
    from dr_tailsitter.reference.flat_spline import (GAMMA_FREE_SCALE, TIME_DECISION_SCALE, VELOCITY_FREE_SCALE,
                                       basis_matrix, endpoint_elimination)
    from dr_tailsitter.ocp.lifted import height_integral_expression
    config = lifted.cfg
    intervals, nf = config.spline_intervals, lifted.nf
    decision = lifted._nlp["x"]
    duration = TIME_DECISION_SCALE*decision[2*nf]
    vp, gp, N = endpoint_elimination(config.direction, interval_count=intervals)
    Vc = ca.DM(vp)+VELOCITY_FREE_SCALE*ca.mtimes(ca.DM(N), decision[:nf])
    gc = ca.DM(gp)+GAMMA_FREE_SCALE*ca.mtimes(ca.DM(N), decision[nf:2*nf])
    points, weights = gauss_layout(np.linspace(0., 1., intervals+1), order)
    mat = [ca.DM(basis_matrix(points, k, interval_count=intervals))/duration**k for k in range(4)]
    v = [ca.mtimes(x, Vc) for x in mat]
    g = [ca.mtimes(x, gc) for x in mat]
    a, b = tangent_normal(v, g)
    js = duration*ca.dot(ca.DM(weights), a**2+b**2)
    jh = height_integral_expression(Vc, gc, duration, intervals, 8, 10)
    return js, jh
