# This code simulates the elastance of two dielectric spheres hovering next to each other.
import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange

from sphereCluster import SphereCluster
import Sphere_solver as ss

def main():
    # sim parameters
    offset = 0.85
    eps = 1e-3 # Desired level of accuracy
    rtol = 1e-9
    x_div_freq = 8
    t_div_freq = 50
    Q = np.array((1.0,1.0)) # Total charge on the sphere(s)

    # geometry Parameters
    d = 1
    r = 1

    #Build Geometry
    sim = SphereCluster()
    sim.set_pair(r,d)
    sim.build_spheres(x_div_freq, t_freq = t_div_freq, delta = offset)

    # Define Linear System
    sys = ss.buildElastSystem(Q, sim, eps = eps, G=ss.G_free_space)

    # Solve system
    gamma = ss.solveForWeights(sys, rtol=rtol, verbose=True)
    alpha = ss.backoutWeights(gamma, sys)
    sol = ss.evalUElast(sim, alpha, Q, G=ss.G_free_space)

    # # Calculate the exact solution
    C = getAnalyticC(r,d,300)
    phi_exact = getAnalyticPhi(C[0], C[1], Q)
    
    #Calculate the error
    print(phi_exact)
    phi_error = np.abs(sol["u"] - phi_exact[0])/np.abs(phi_exact[0]) # Of Q[1]=Q[2], phi[1]=phi[2]
    ss.pv_visualize_boundary(sim, phi_error, title=f"Gap = {d}")


################################
# Code to build exact solution #
################################
def getAnalyticC(r,d,n):
    '''
    r - radius of sphere
    d - distance between spheres (edge to edge)
    n - number of terms to include from expansion
    '''
    a = np.sqrt(d*(r+d/4.0))
    T = np.arcsinh(a/r)
    C_1 = 0
    C_2 = 0
    for i in range(n):
        # C_1 += (np.exp((2*i+1)*T))/(np.exp((2*(2*i+1))*T)-1)
        # C_2 += 1/(np.exp((2*(2*i+1))*T)-1)
        x = (2*i+1)*T
        C_1 += np.exp(-x) / (1 - np.exp(-2*x))
        C_2 += np.exp(-2*x) / (1 - np.exp(-2*x))
    C_1 = C_1*8.0*np.pi*a
    C_2 = C_2*-8.0*np.pi*a
    C = [C_1, C_2]
    return C

def getAnalyticPhi(C_1,C_2,Q):
    phi_1 = (C_1*Q[0]-C_2*Q[1])/(C_1**2-C_2**2)
    phi_2 = (C_1*Q[1]-C_2*Q[0])/(C_1**2-C_2**2)
    Phi = [phi_1, phi_2]
    return Phi

if __name__ == '__main__':
    main()