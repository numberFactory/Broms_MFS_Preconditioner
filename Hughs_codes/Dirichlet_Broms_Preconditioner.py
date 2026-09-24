# Uses the methods outlined in https://doi.org/10.1007/s10444-025-10258-4 to efficiently solve the MFS sphere problem
# pyamg is another library that has gmres, if you want to get more information out of the gmres call
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from numba import njit, prange
from scipy.sparse.linalg import gmres
from icosphere import icosphere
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
    return (1/4*np.pi)*(1/np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]-y[2])**2 + (x[2]-y[2])**2) - 1/np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]+y[2])**2 + (x[2]+y[2])**2))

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
    denom_1 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]-y[2])**2 + (x[2]-y[2])**2)**3
    denom_2 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]+y[2])**2 + (x[2]+y[2])**2)**3
    grad_G[0] = (1/4*np.pi)*((-x[0])/denom_1 + x[0]/denom_2)
    grad_G[1] = (1/4*np.pi)*((-x[1])/denom_1 + x[1]/denom_2)
    grad_G[2] = (1/4*np.pi)*((-2*x[2]+y[2])/denom_1 + (2*x[2]+y[2])/denom_2)
    return grad_G

def geometryReader(filename, verbose = False):
    '''
    Reads a geometry file that defines locations and radii of each sphere being simulated. Data should be 
    listed as a tuple x_0,y_0,z_0,r. 

    Parameters
    ----------
    x_0,y_0,z_0 : float
        Cartesian coordinates of center of sphere
    r : float
        Radius of sphere
    filename : String
        path to geometry file
    verbose : bool
        Set True if you want verbose mode

    returns
    -------
    centers : ndarray of shape ()

    radii : ndarray of shape ()

    '''
    if verbose:
        print(f"Reading {filename}")
    spheres = np.loadtxt(filename, delimiter=',')
    centers = spheres[:,:3]
    radii = spheres[:,3]
    return centers, radii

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
    for i in range(n):
        for j in range(m):
            S[i,j] = G(xi[i,:],yj[j,:])
    return S

def scaleShiftSphere(coords, center, r):
    '''
    Takes coordinates of icosphere and scales them

    Parameters
    ----------
    coords : ndarry of shape (3,n)
        points on an icosphere centered at the origin
    r : float
        value to scale sphere by
    center: ndarray of shape (3,)
        Point to shift center to

    Returns
    -------
    output is defined implicitly, but it's the points of the sphere centered at center and scaled by r

    '''
    return coords*r+center

def directSolver(U0, x_ico_coords, y_ico_coords, centers, radii, method="gmres", delta=0.85, eps=1e-3, verbose=False):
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
    P = radii.size
    m, n = x_ico_coords.shape[0], y_ico_coords.shape[0]
    A = np.zeros((P*m,P*n))
    eta = np.zeros((P*m,))
    # Work out the preconditioner
    if verbose:
        print("Building Linear System...", end='\r')
    for i in range(P):
        for j in range(P):
            x_coords = scaleShiftSphere(x_ico_coords, centers[i,:], radii[i])
            y_coords = scaleShiftSphere(y_ico_coords, centers[j,:], delta*radii[j])
            A[i*m:(i+1)*m,j*n:(j+1)*n] =  interactionMatrixBuilder(x_coords, y_coords)
            if i == j:
                eta[i*m:(i+1)*m] = U0(x_coords) # check this
    if verbose:
        print("Linear System Built.           ", end='\n')
        print("Solving for source weights...", end='\r')
    if method == "gmres":
        counter = gmres_counter()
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

def preconSolver(U0, x_ico_coords, y_ico_coords, centers, radii, delta=0.85, eps = 1e-3, verbose = False):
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
    P = radii.size
    m, n = x_ico_coords.shape[0], y_ico_coords.shape[0]
    A = np.eye(P*m)
    eta = np.zeros((P*m,))

    # Work out the preconditioner
    if verbose:
        print("Building Preconditioner...", end='\r')
    x_coords = scaleShiftSphere(x_ico_coords, centers[0,:], radii[0])
    y_coords = scaleShiftSphere(y_ico_coords, centers[0,:], delta*radii[0])
    S = interactionMatrixBuilder(x_coords, y_coords)
    [U,D,V] = np.linalg.svd(S, full_matrices=False)
    keep = D > eps # check to make sure this is what they actually did in the paper
    S_dagger = ((V[keep, :]).T * 1/D[keep]) @ U[:, keep].T
    if verbose:
        print("Preconditioner built.                ", end='\n')
        print("Building Linear System...", end='\r')
    for i in range(P):
        for j in range(P):
            if i == j:
                x_coords = scaleShiftSphere(x_ico_coords, centers[i,:], radii[i])
                eta[i*m:(i+1)*m] = U0(x_coords) # check this
                continue
            x_coords = scaleShiftSphere(x_ico_coords, centers[i,:], radii[i])
            y_coords = scaleShiftSphere(y_ico_coords, centers[j,:], delta*radii[j])
            A[i*m:(i+1)*m,j*m:(j+1)*m] =  interactionMatrixBuilder(x_coords, y_coords) @ S_dagger
            # Missing code to build RHS, see line 231 in MFS_Laplace_E_field for how brennan implemented it.
    # Still need to apply the preconditioner to the Rhs (and GMRES this thang)
    if verbose:
        print("Linear System Built.           ", end='\n')
        print("Solving for source weights...", end='\r')
    counter = gmres_counter()
    gamma, exit_code = gmres(A, eta, callback=counter) #placeholder for now.``
    alpha = np.kron(np.eye(P), S_dagger) @ gamma
    if verbose and exit_code == 0 :
        print("Weights solved.              ", end='\n')
        print(f"Converged in {counter.niter} steps.")
    if exit_code != 0:
        print(f"GMRES failed to converge with exit code {exit_code}")
    return alpha, A, eta

def eval_u(x, y_ico_coords, alpha, centers, radii, delta=0.85):
    u = np.zeros((len(x),))
    for i in range(len(centers)):
        y_coords = scaleShiftSphere(y_ico_coords, centers[i,:], delta*radii[i])
        for j in range(len(x)):
            for k in range(len(y_coords)):
                u[j] += G(x[j,:], y_coords[k,:])
    return u

def pv_visualize_boundary(x,u,faces, colormap = "inferno"):
    # Doesn't work
    pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
    mesh = pv.PolyData(x, pv_faces)
    print(len(u))
    mesh['u'] = u
    mesh.plot(scalars = 'u',cmap=colormap, smooth_shading=True)
    return u
            
def main():
    # Control Panel General use
    x_div_freq = 10
    geo_file = "C:\\Users\\m10857074\\GithubRepos\\MFS_Project\\Geometry\\1sphere.csv"
    save_sys = False
    eps = 1e-1 #1e-5 # Desired level of accuracy
    U0 = lambda x: 1.0 - x[:,2]

    # Control Panel Expert use
    y_div_freq = x_div_freq - 1 # This should be set such that m = 1.2 n
    u_div_freq = x_div_freq + 1
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.size"] = 15
    plt.rcParams["axes.labelsize"] = 15
    plt.rcParams["xtick.labelsize"] = 15
    plt.rcParams["ytick.labelsize"] = 15
    plt.rcParams["legend.fontsize"] = 12
    plt.rcParams["lines.linewidth"] = 3.0

    # Part 1: Define control volumes, collocation nodes and sources
    y_coords, y_faces = icosphere(y_div_freq)    # Get points for sources
    x_coords, x_faces = icosphere(x_div_freq)     # Get points for boundaries
    centers, radii = geometryReader(geo_file)

    # Solve for the weights
    alpha_ls, A_ls, eta_ls = directSolver(U0, x_coords, y_coords, centers, radii, method = "OLS", eps = eps, verbose = True)
    alpha_ds, A_ds, eta_ds = directSolver(U0, x_coords, y_coords, centers, radii, eps = eps, verbose = True)
    alpha_pc, A_pc, eta_pc = preconSolver(U0, x_coords, y_coords, centers, radii, eps = eps, verbose = True)

    # Solve for u along boundaries
    u_ico_coords , u_faces = icosphere(u_div_freq)  
    u_coords = scaleShiftSphere(u_ico_coords, centers[i,:], radii[i])
    #u_pc = eval_u(u_coords, y_coords, alpha_pc, centers, radii, delta=0.85)
    #u_ls = eval_u(u_coords, y_coords, alpha_ls, centers, radii, delta=0.85)

    # Analyze error between direct and preconditioned solution
    e_hat_pc = np.abs(alpha_ls-alpha_pc)/np.abs(alpha_ls)
    e_hat_ds = np.abs(alpha_ls-alpha_ds)/np.abs(alpha_ls)
    total_err_pc = np.linalg.norm(e_hat_pc,2)
    total_err_ds = np.linalg.norm(e_hat_ds,2)
    print(f"Total relative error in preconditioned weights : {total_err_pc}")
    print(f"Total relative error in unconditioned weights : {total_err_ds}")
    fig1 = plt.figure(1)
    plt.semilogy(np.arange(0,len(e_hat_pc),1), e_hat_pc, marker='.', linestyle='', label='Brom')
    plt.semilogy(np.arange(0,len(e_hat_ds),1), e_hat_ds, marker='.', linestyle='', label = rf'$A^\top A$')
    plt.xlabel(rf"index i for $\alpha_i$")
    plt.ylabel(rf"Relative Error")
    plt.legend()
    plt.savefig("results\\weight_error_plot.png")

    if save_sys:
        np.savetxt("results\\Alpha.csv", alpha_pc, delimiter = ',')
        np.savetxt("results\\Precond_A.csv", A_pc, delimiter = ',')
        np.savetxt("results\\eta.csv", eta_pc, delimiter = ',')

    return 0

if __name__ == '__main__':
    main()