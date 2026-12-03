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
