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
    dir_path = Path("Geometry\\Profiling_tests")
    x_div_freq = 8
    t_div_freq = 11
    geo_file = "Geometry\\1sphere.csv"
    save_sys = False
    eps = 1e-5 #1e-5 # Desired level of accuracy
    offset = 0.85
    U0 = lambda x: 1 - x[:,2]
    
    # Loop through all items and read only files
    for file_path in dir_path.iterdir():
        if file_path.is_file():
            # Warm up run
            sim = SphereCluster(file_path)
            sim.build_spheres(x_div_freq, t_freq = t_div_freq, delta = offset)
            alpha_pc, A_pc, eta_pc = ss.preconSolver(U0, sim, eps = eps, verbose = True)
            alpha_ls, A_ls, eta_ls = ss.directSolver(U0, sim, method = "OLS", eps = eps, verbose = True)            
            print(f"--- Running test for: {file_path.name} ---")
            for i in range(5):
                with cProfile.Profile() as pr:
                    sim = SphereCluster(file_path)
                    sim.build_spheres(x_div_freq, t_freq = t_div_freq, delta = offset)
                    alpha_pc, A_pc, eta_pc = ss.preconSolver(U0, sim, eps = eps, verbose = True)
                    alpha_ls, A_ls, eta_ls = ss.directSolver(U0, sim, method = "OLS", eps = eps, verbose = True)
                pr.dump_stats(f"results\\profile_testing\\{sim.get_num_spheres()}_sphere_{i}.prof")


   
if __name__ == '__main__':
    main()