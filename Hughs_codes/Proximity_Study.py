import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from numba import njit, prange
import cProfile
import sys
from pathlib import Path

sys.path.append(".")
sys.path.append("..")
from sphereCluster import SphereCluster
import Sphere_solver as ss

def main():
    dir_path = Path("Geometry\\proximity_tests")
    x_div_freq = 8
    t_div_freq = 11
    geo_file = "Geometry\\1sphere.csv"
    eps = 1e-5 #1e-5 # Desired level of accuracy
    offset = 0.85
    U0 = lambda x: 1 - x[:,2]
    precon = lambda file : ss.mfsSolver(file, offset, eps, U0, True, "GMRES", x_div_freq, t_div=t_div_freq, verbose=False)
    #direct = lambda file : ss.mfsSolver(file, offset, eps, U0, False, "SVD", x_div_freq, t_div=t_div_freq, verbose=False)
    #LSQR = lambda file : ss.mfsSolver(file, offset, eps, U0, False, "LSQR", x_div_freq, t_div=t_div_freq, verbose=False)
    #LSMR = lambda file : ss.mfsSolver(file, offset, eps, U0, False, "LSMR", x_div_freq, t_div=t_div_freq, verbose=False)

    # Loop through all items and read only files
    for file_path in dir_path.iterdir():
        if file_path.is_file():
            print(f"--- Running test for: {file_path.name} ---")
            # Run the Solver
            results = precon(file_path)
            sim = results["cluster"]
            alpha = results["weights"]

            # Evaluate solution at desired nodes
            u_approx = ss.eval_u(sim, alpha)
            #u_exact = U0(sim.get_test_coord_array()) # Can run this if we need it
            #u_err = np.abs(u_approx-u_exact)/np.abs(u_exact)

            # Plot results
            ss.pv_visualize_boundary(sim, u_approx)

if __name__ == '__main__':
    main()