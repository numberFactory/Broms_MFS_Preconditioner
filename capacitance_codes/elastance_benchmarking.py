import numpy as np
import matplotlib.pyplot as plt

from sphereCluster import sphereCluster
import Sphere_solver as ss

def main():
    geo_file = "Geometry\\1sphere.csv"
    offset = 0.85
    eps = 1e-5 # Desired level of accuracy
    x_div_freq = 5
    t_div_freq = 6
    Q = np.array([1.0]) # Total charge on the sphere(s)
    U0 = lambda x: 1 - x[:,2] # Boundary condition for capacitance problem

    # Run the Solver
    results = ss.mfsElastSolver(geo_file, offset, eps, Q, True, "GMRES", x_div_freq, t_div=t_div_freq, verbose=True)
    sim = results["cluster"]
    alpha_pc = results["weights"]

################################
# Code to build exact solution #
################################

if __name__ == '__main__':
    main()