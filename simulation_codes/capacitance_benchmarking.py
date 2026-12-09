# This code simulates a dielectric sphere hovering over a metal plane.

import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange

from sphereCluster import SphereCluster
import Sphere_solver as ss

def main():
    # sim parameters
    phi = lambda x: 10.0 # Boundary potemtial on the sphere

    # geometry Parameters
    d = np.array([.00001, .0001, .001, .01, .1, 1, 10, 100]) # Distance from wall to sphere
    r = 1

    #Build Geometry
    #sim, alpha, u = getNumericalPhi(d,r,phi)

    # Calculate the exact solution
    C = getAnalyticC(r,d,100)
    phi_exact = phi(0)
    Q_exact = C*phi_exact
    print(C)
    
    #Calculate the error
    # print(phi_exact)
    # phi_error = np.abs(u - phi_exact)/np.abs(phi_exact) # Of Q[1]=Q[2], phi[1]=phi[2]
    # ss.pv_visualize_boundary(sim, phi_error, title=f"Gap = {d}")

    rel_err = np.zeros_like(d)
    for k in d:
        sim, alpha, u = getNumericalPhi(r,k,phi)
        rel_err[np.where(d==k)] = np.abs(np.sum(alpha) - Q_exact[np.where(d==k)])/np.abs(Q_exact[np.where(d==k)])

    plt.rcParams['lines.linewidth'] = 3
    plt.figure()
    plt.loglog(d, rel_err, '-*')
    plt.xlabel("Distance from wall to sphere")
    plt.ylabel("Relative Error")
    plt.title("Numerical Total Charge Error")
    plt.show()

################################
# Code to build exact solution #
################################
def getNumericalPhi(r,d,phi):
    offset = 0.85
    eps = 1e-10 # Desired level of accuracy
    rtol = 1e-12
    x_div_freq = 12
    t_div_freq = 22
    
    sim = SphereCluster()
    sim.set_sphere_over_wall(r,d)
    sim.build_spheres(x_div_freq, t_freq = t_div_freq, delta = offset)

    # Define Linear System
    sys = ss.buildCapSystem(phi, sim, eps = eps, G=ss.G_plate)

    # Solve system
    gamma = ss.solveForWeights(sys, rtol=rtol, verbose=True)
    alpha = ss.backoutWeights(gamma, sys)
    u = ss.evalUCap(sim, alpha, G=ss.G_plate)
    return sim, alpha, u

def getAnalyticC(r,d,n):
    '''
    r - radius of sphere
    d - distance between spheres (edge to edge)
    n - number of terms to include from expansion
    '''
    a = np.arccosh(1 + d/r)
    C = 0
    for i in range(n):
        C += 1/np.sinh((i+1)*a)
    C = C*4*np.pi*r*np.sinh(a)
    return C

if __name__ == '__main__':
    main()