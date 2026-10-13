from sphereCluster import SphereCluster
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from numba import njit, prange
from scipy.sparse.linalg import gmres, lsqr, lsmr
import pyvista as pv
import sys

class gmres_counter(object):
    # https://stackoverflow.com/questions/33512081/getting-the-number-of-iterations-of-scipys-gmres-iterative-method
    def __init__(self, disp=True):
        self._disp = disp
        self.niter = 0
    def __call__(self, rk=None):
        self.niter += 1
        if self._disp:
            print('iter %3i\trk = %s' % (self.niter, str(rk)))

@njit(fastmath=True)
def G(x,y):
    """
    Fundamental solution to a sphere over a dielectric plane in 3D.
    
    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.

    Returns
    -------
    Green : float
        Evaluation of green's function at x due to y
    """
    return (1/(4*np.pi))*(1/np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + 2*(x[2]-y[2])**2) - 1/np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + 2*(x[2]+y[2])**2))

@njit(fastmath=True)
def gradG(x,y):
    """
    Gradient of Fundamental solution to a sphere over a dielectric plane in 3D.
    
    Currently unused in the code, but written since I was here anyway.

    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.

    Returns
    -------
    Green : ndarray of shape (3, )
        Evaluation of green's function at x due to y
    """
    grad_G = np.zeros(3)
    denom_1 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + 2*(x[2]-y[2])**2)**3
    denom_2 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + 2*(x[2]+y[2])**2)**3
    grad_G[0] = (1/(4*np.pi))*((-x[0])/denom_1 + x[0]/denom_2)
    grad_G[1] = (1/(4*np.pi))*((-x[1])/denom_1 + x[1]/denom_2)
    grad_G[2] = (1/(4*np.pi))*((-2*x[2]+y[2])/denom_1 + (2*x[2]+y[2])/denom_2)
    return grad_G

@njit(parallel=True)
def interactionMatrixBuilder(xi,yj):
    '''
    Builds the interaction matrix between the collocation nodes (x) in particle i and source nodes (y) in particle j

    Parameters
    ----------
    xi : ndarray of shape (m,3)
        Coords of evaluation point in particle i
    yj : ndarray of shape (n,3)
        Coords of source points in particle j

    Returns
    -------
    S : ndarray of shape (m,n)
        Sij - matrix with the contributions of the sources y in particle j to evaluation nodes x in particle i
    '''
    n, m = xi.shape[0], yj.shape[0]
    S = np.zeros((n,m))
    for i in prange(n):
        for j in range(m):
            S[i,j] = G(xi[i,:],yj[j,:])
    return S

def buildLinearSystem(U0, cluster, precon = True, eps = 1e-3, verbose = False):
    P = cluster.get_num_spheres()
    m, n = cluster.get_collocations(0).shape[0], cluster.get_sources(0).shape[0]
    if precon:
        A = np.eye(P*m)
        eta = np.zeros((P*m,))
        if verbose:
            print("Building Linear System...", end='\r')
        S_daggers = []  
        for j in range(P):
            S = interactionMatrixBuilder(cluster.get_collocations(j), cluster.get_sources(j))
            [U,D,V] = np.linalg.svd(S, full_matrices=False)
            keep = D > eps * D[0] # check to make sure this is what they actually did in the paper
            S_dagger = ((V[keep, :]).T * 1/D[keep]) @ U[:, keep].T
            S_daggers.append(S_dagger)
            for i in range(P):
                if i == j:
                    eta[i*m:(i+1)*m] = U0(cluster.get_collocations(i))
                    continue
                A[i*m:(i+1)*m,j*m:(j+1)*m] =  interactionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j)) @ S_dagger
        if verbose:
            print("Linear System Built.           ", end='\n')
        return A, eta, S_daggers
    else:
        P = cluster.get_num_spheres()
        m, n = cluster.get_collocations(0).shape[0], cluster.get_sources(0).shape[0]
        A = np.zeros((P*m,P*n))
        eta = np.zeros((P*m,))
        if verbose:
            print("Building Linear System...", end='\r')
        for i in range(P):
            for j in range(P):
                A[i*m:(i+1)*m,j*n:(j+1)*n] =  interactionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j))
                if i == j:
                    eta[i*m:(i+1)*m] = U0(cluster.get_collocations(i)) # check this
        if verbose:
            print("Linear System Built.           ", end='\n')
    return A, eta 

def solveForWeights(A, eta, method = "MGLS", eps =1e-3, verbose=False):
    if verbose:
            print("Solving for source weights...", end='\r')
    match method:
        case "SVD":
            [U,D,V] = np.linalg.svd(A, full_matrices=False)
            keep = D > eps # check to make sure this is what they actually did in the paper
            A_dagger = ((V[keep, :]).T * 1/D[keep]) @ U[:, keep].T
            alpha = A_dagger @ eta
        case "GMRES_MAT":
            if A.shape[0] == A.shape[1]:
                counter = gmres_counter(verbose)
                alpha, exit_code = gmres(A.T @ A, A.T @ eta, callback=counter)
            else:
                counter = gmres_counter(verbose)
                alpha, exit_code = gmres(A, eta, callback=counter)
        case "LSQR":
            #https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html
            sol = lsqr(A, eta, show = verbose)
            alpha = sol.x
        case "LSMR":
            #https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsmr.html
            sol = lsmr(A, eta, show = verbose)
            alpha = sol.x
        case _:
            if A.shape[0] == A.shape[1]:
                alpha = np.linalg.inv(A) @ eta
            else:
                alpha = np.linalg(A.T @ A) @ A.T @ eta
    if verbose:
        print("Weights solved.              ", end='\n')
    return alpha

#Flatten the solver codes together into one "solver" that can apply different methods. Include methods for solving LSQR and LSMR problems (scipy should have this)
def directSolver(U0, cluster, method="gmres", eps=1e-3, verbose=False):
    '''
    Builds the linear system S(alpha) = eta that represents the MFS approximation to the multi-sphere problem and solves for x.
    Parameters
    ----------
    U0 = float
        function that defines boundary condition on the surface of each sphere
    x_ico_coords : ndarray of shape(n,3)
        Coordinates of all evaluation nodes on a given sphere stencil
    y_ico_coords : ndarray of shape (m,3)
        Coordinates for all sources withing a given sphere stencil
    centers : ndarray of shape (3,n)
        Coordinates of the center of each particle being simulated
    radii : ndarray of shape (,n)
        Radius of each sphere being simulated
    delta : float
        How far to offset source nodes into spheres, default value is 0.85, must be leq to 1
    eps : float
        Desired tolerance for solution, default setting is 1e-3
    verbose : bool
        Set True if you want verbose mode


    Returns
    -------
    alpha : ndarray of shape(P*m)
        Weights for fundamental solutions to solve PDE.
    A : ndarray of shape (P*m,P*m)
        Preconditioned coefficient matrix for corresponding linear system
    alpha : ndarray of shape (p*n,)
        Weights for MFS solution
    eta : ndarray of shape (P*M,)
        Right hand side for Linear system
    
    '''
    P = cluster.get_num_spheres()
    m, n = cluster.get_collocations(0).shape[0], cluster.get_sources(0).shape[0]
    A, eta = buildLinearSystem(U0, cluster, precon = False, eps = 1e-3, verbose = False)
    if verbose:
        print("Solving for source weights...", end='\r')
    if method == "gmres":
        counter = gmres_counter(verbose)
        alpha, exit_code = gmres(A.T @ A, A.T @ eta, callback=counter) #placeholder for now.``
        if verbose and exit_code == 0:
            print("Weights solved.              ", end='\n')
            print(f"Converged in {counter.niter} steps.")
        if exit_code != 0:
                print(f"GMRES failed to converge with exit code {exit_code}")
    if method == "OLS":
        [U,D,V] = np.linalg.svd(A, full_matrices=False)
        keep = D > eps # check to make sure this is what they actually did in the paper
        A_dagger = ((V[keep, :]).T * 1/D[keep]) @ U[:, keep].T
        alpha = A_dagger @ eta
        if verbose:
            print("Weights solved.              ", end='\n')
    return alpha, A, eta

def preconSolver(U0, cluster, eps = 1e-3, verbose = False):
    '''
    Builds the linear system S(alpha) = eta that represents the MFS approximation to the multi-sphere problem and solves for x.
    Parameters
    ----------
    U0 = float
        function that defines boundary condition on the surface of each sphere
    x_ico_coords : ndarray of shape(n,3)
        Coordinates of all evaluation nodes on a given sphere stencil
    y_ico_coords : ndarray of shape (m,3)
        Coordinates for all sources withing a given sphere stencil
    centers : ndarray of shape (3,n)
        Coordinates of the center of each particle being simulated
    radii : ndarray of shape (,n)
        Radius of each sphere being simulated
    delta : float
        How far to offset source nodes into spheres, default value is 0.85, must be leq to 1
    eps : float
        Desired tolerance for solution, default setting is 1e-3
    verbose : bool
        Set True if you want verbose mode


    Returns
    -------
    alpha : ndarray of shape(P*m)
        Weights for fundamental solutions to solve PDE.
    A : ndarray of shape (P*m,P*m)
        Preconditioned coefficient matrix for corresponding linear system
    alpha : ndarray of shape (p*n,)
        Weights for MFS solution
    eta : ndarray of shape (P*M,)
        Right hand side for Linear system
    
    '''
    P = cluster.get_num_spheres()
    m, n = cluster.get_collocations(0).shape[0], cluster.get_sources(0).shape[0]
    A, eta, S_daggers = buildLinearSystem(U0, cluster, precon = True, eps = 1e-3, verbose = False)
    if verbose:
        print("Solving for source weights...", end='\r')
    counter = gmres_counter(verbose)
    gamma, exit_code = gmres(A, eta, callback=counter) #placeholder for now.``
    alpha = np.concatenate([S_daggers[j] @ gamma[j*m:(j+1)*m] for j in range(P)])
    if verbose and exit_code == 0 :
        print("Weights solved.              ", end='\n')
        print(f"Converged in {counter.niter} steps.")
    if exit_code != 0:
        print(f"GMRES failed to converge with exit code {exit_code}")
    return alpha, A, eta

def eval_u(cluster, alpha):
    x = cluster.get_test_coord_array()
    y = np.concatenate([cluster.get_sources(i) for i in range(cluster.get_num_spheres())])
    return interactionMatrixBuilder(x, y) @ alpha

def pv_visualize_boundary(cluster, u, colormap="inferno"):
    faces = cluster.get_face_array().astype(np.int64)
    pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    mesh = pv.PolyData(cluster.get_test_coord_array(), pv_faces)
    mesh.point_data['u'] = u
    mesh.plot(scalars='u', cmap=colormap, smooth_shading=True)
    return mesh

def main():
    # Parameters for simulation
    x_div_freq = 8
    t_div_freq = 11
    geo_file = "Geometry\\1sphere.csv"
    save_sys = False
    eps = 1e-5 #1e-5 # Desired level of accuracy
    offset = 0.85
    U0 = lambda x: -1.0 * x[:,2]

    # Define Geometry
    sim = SphereCluster(geo_file)
    sim.build_spheres(x_div_freq, t_freq = t_div_freq, delta = offset)

    # Run the Sim to find weights
    alpha_pc, A_pc, eta_pc = preconSolver(U0, sim, eps = eps, verbose = True)
    alpha_ls, A_ls, eta_ls = directSolver(U0, sim, method = "OLS", eps = eps, verbose = True)

    u_approx = eval_u(sim, alpha_pc)
    u_exact = U0(sim.get_test_coord_array())
    u_err = np.abs(u_approx-u_exact)/np.abs(u_exact)

    pv_visualize_boundary(sim, u_err)

    if save_sys:
        np.savetxt("results\\Alpha.csv", alpha_pc, delimiter = ',')
        np.savetxt("results\\Precond_A.csv", A_pc, delimiter = ',')
        np.savetxt("results\\eta.csv", eta_pc, delimiter = ',')

    return 0

if __name__ == '__main__':
    main()