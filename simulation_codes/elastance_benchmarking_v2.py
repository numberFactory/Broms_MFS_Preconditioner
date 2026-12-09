# This code simulates the elastance of two dielectric spheres hovering next to each other.
import numpy as np
import matplotlib.pyplot as plt

from numba import njit, prange
from scipy.spatial.distance import pdist
from matplotlib.lines import Line2D

from sphereCluster import SphereCluster
import Sphere_solver as ss

def main():
    # sim parameters
    offset = 0.85
    eps = 1e-16 # Desired level of accuracy
    rtol = 1e-14
    x_div_freq = [4,8,12,24]
    t_div_freq = 50
    Q = np.array((1.0,1.0)) # Total charge on the sphere(s)

    # geometry Parameters
    d = [1, .1, .01, .001, .0005, .0001, .00005, .00001]
    r = 1

    # Plotting values
    err = np.zeros((len(x_div_freq),len(d)))
    cond = np.zeros((len(x_div_freq),len(d)))
    grid_size = np.zeros((len(x_div_freq),))

    for i in range(len(x_div_freq)): 
        for j in range(len(d)):
            #Build Geometry
            sim = SphereCluster()
            sim.set_pair(r,d[j])
            sim.build_spheres(x_div_freq[i], t_freq = t_div_freq, delta = offset)

            # Define Linear System
            sys = ss.buildElastSystem(Q, sim, eps = eps, G=ss.G_free_space)

            # Solve system
            print(f"d: {d[j]}, x_div: {x_div_freq[i]}")
            gamma = ss.solveForWeights(sys, rtol=rtol, verbose=True)
            alpha = ss.backoutWeights(gamma, sys)
            sol = ss.evalUElast(sim, alpha, Q, G=ss.G_free_space)

            # # Calculate the exact solution
            C = getAnalyticC(r,d[j],300)
            phi_exact = getAnalyticPhi(C[0], C[1], Q)
            
            #Calculate the error
            phi_error = np.linalg.norm(np.abs(sol["u"] - phi_exact[0])/np.abs(phi_exact[0])) # Of Q[1]=Q[2], phi[1]=phi[2]
            err[i,j] = phi_error
            cond[i,j] = np.linalg.cond(sys["A"])
        grid_size[i] = min(pdist(sim.get_collocations(0)))

    # Convegence plotting
    plt.rcParams['lines.linewidth'] = 3
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(x_div_freq)))

    fig, ax_err = plt.subplots(figsize=(9, 6))
    ax_cond = ax_err.twinx()

    for i in range(len(x_div_freq)):
        ax_err.loglog(d, err[i, :], linestyle='-', marker='x', color=colors[i])
        ax_cond.loglog(d, cond[i, :], linestyle='--', marker='x', color=colors[i])

    ax_err.set_xlabel("Dimensionless d", fontsize=16)
    ax_err.set_ylabel("Relative Error in Numerical Solution", fontsize=16)
    ax_cond.set_ylabel("Cond(A)", fontsize=16)
    ax_err.tick_params(labelsize=14)
    ax_cond.tick_params(labelsize=14)
    ax_err.grid(True, which="both", linestyle="--", alpha=0.4)

    # Legend: line style -> quantity, color -> grid size
    handles = [
        Line2D([], [], color='k', linestyle='-', marker='x', label='Error (LHS axis)'),
        Line2D([], [], color='k', linestyle='--', marker='x', label='Condition number (RHS axis)'),
    ]
    handles += [
        Line2D([], [], color=colors[i], linestyle='-', label=f"Grid size {grid_size[i]:.2g}")
        for i in range(len(x_div_freq))
    ]
    ax_cond.legend(handles=handles, fontsize=12, loc='best')

    fig.tight_layout()
    plt.show()
    plt.savefig("results\\convergence_plots.png")
        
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