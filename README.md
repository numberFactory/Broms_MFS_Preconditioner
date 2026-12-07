# MFS_Project
Investigating findings in https://doi.org/10.1007/s10444-025-10258-4. 

## Set up environment
Use `conda env create` to make the environment. Then use `conda activate FastMFS` to activate.


Approach to solving the problem:
1. For each particle define m collocation nodes and n sources (m > n). For starters let's assume each particle is identical
2. Determine the pseudo inverse of the self interaction matrix
    a. Decide how much error you want to accept, solve for sig_j > sig_i*ep_trunc
3. Solve using GMRES on preconditioned system with FMM for determining contributions of source functions on collocation nodes
4. Profit

A sample workflow using this library is the following:
1. Create a sphereCluster geometry object.
    sim = sphereCluster()
2. Call setter method to define geometry on cluster. Variety of predetermined geometries and geometry defining methods available.
    sim.set_pairs(r,d)
3. Once geometry is build call build_spheres
    sim.build_spheres()
4. Call builder function - buildElastSystem/buildCapSystem - to build the matrix system for Solver. A variety of parameters are available.
    sys = buildElastSystem(Q, sim)
5. Call solver function on sys. If preconditioned solveForWeights will return gamma (weights still need to be backed out)
    gamma = solveForWeights(sys)
6. If preconditioner is used, call backoutWeights on gamma
    alpha = backoutWeights(alpha, sys)
7. Call appropriate eval function - evalUElast/evalUCap - on cluster and alpha to evaluate u along boundaries of particles
    u = evalUElast(cluster, alpha, Q)
8. Plot solution by passing cluster and u to visualizer function
    pv_visualize_boundary(cluster, u)
