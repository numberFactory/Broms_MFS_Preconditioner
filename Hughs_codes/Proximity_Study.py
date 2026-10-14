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

def profiledRun(solver, input_file, output_file, num_trials):
    for i in range(1,num_trials+1):
        with cProfile.Profile() as pr:
            results = solver(input_file)
            sim = results["cluster"]
        pr.dump_stats(f"results\\profile_testing\\{sim.get_num_spheres()}_sphere_{output_file}_trial_no_{i}.prof")  

def warmUp():
    U0 = lambda x: 1 - x[:,2]
    ss.mfsSolver("Geometry\\warm_up.csv", 0.85, 1e-3, U0, True, "GMRES", 1, 2, verbose=False)
    ss.mfsSolver("Geometry\\warm_up.csv", 0.85, 1e-3, U0, False, "SVD", 1, 2, verbose=False)
    ss.mfsSolver("Geometry\\warm_up.csv", 0.85, 1e-3, U0, False, "LSQR", 1, 2, verbose=False)
    ss.mfsSolver("Geometry\\warm_up.csv", 0.85, 1e-3, U0, False, "LSMR", 1, 2, verbose=False)
    return 0

def main():
    dir_path = Path("Geometry\\Profiling_tests")
    x_div_freq = 5
    t_div_freq = 6
    num_trials = 10
    geo_file = "Geometry\\1sphere.csv"
    eps = 1e-5 #1e-5 # Desired level of accuracy
    offset = 0.85
    U0 = lambda x: 1 - x[:,2]
    precon = lambda file : ss.mfsSolver(file, offset, eps, U0, True, "GMRES", x_div_freq, t_div=t_div_freq, verbose=False)
    direct = lambda file : ss.mfsSolver(file, offset, eps, U0, False, "SVD", x_div_freq, t_div=t_div_freq, verbose=False)
    LSQR = lambda file : ss.mfsSolver(file, offset, eps, U0, False, "LSQR", x_div_freq, t_div=t_div_freq, verbose=False)
    LSMR = lambda file : ss.mfsSolver(file, offset, eps, U0, False, "LSMR", x_div_freq, t_div=t_div_freq, verbose=False)

    warmUp() # get njit compile time out of the way.
    
    # Loop through all items and read only files
    for file_path in dir_path.iterdir():
        if file_path.is_file():
            print(f"--- Running test for: {file_path.name} ---")
            profiledRun(direct, file_path, "direct", num_trials)
            profiledRun(precon, file_path, "precon", num_trials)
            profiledRun(LSQR, file_path, "LSQR", num_trials)
            profiledRun(LSMR, file_path, "LSMR", num_trials)
   
if __name__ == '__main__':
    main()