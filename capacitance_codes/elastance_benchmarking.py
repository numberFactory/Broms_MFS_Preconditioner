import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange

from sphereCluster import SphereCluster
import Sphere_solver as ss

def main():
    # Build out default parameters
    geo_file = "Geometry\\1sphere.csv"
    offset = 0.85
    eps = 1e-5 # Desired level of accuracy
    x_div_freq = 10
    t_div_freq = 22
    Q = np.array((1.0,1.0)) # Total charge on the sphere(s)

    # Run the numerical solver
    results = ss.mfsElastSolver(geo_file, offset, eps, Q, True, "GMRES", x_div_freq, t_div=t_div_freq, G=ss.G_free_space, verbose=True)
    sim = results["cluster"]
    alpha_pc = results["weights"]

    phi_sim = ss.eval_u_elast(sim, alpha_pc, Q, G=ss.G_free_space)

    # Calculate the exact solution
    C = getAnalyticC(1,1,300)
    phi_exact = getAnalyticPhi(C[0], C[1], Q)

    #Calculate the error
    print(phi_exact)
    phi_error = np.abs(phi_sim[0] - phi_exact[0])/np.abs(phi_exact[0]) # Of Q[1]=Q[2], phi[1]=phi[2]

    ss.pv_visualize_boundary(sim, phi_error, title="Test")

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
        C_1 += (np.exp((2*i+1)*T))/(np.exp((2*(2*i+1))*T)-1)
        C_2 += 1/(np.exp((2*(2*i+1))*T)-1)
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