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

#---------#
# Kernels #
#---------#

@njit(fastmath=True)
def G_plate(x,y):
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
    r_1 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]-y[2])**2)
    r_2 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]+y[2])**2)
    return (1/(4*np.pi))*(1/r_1 - 1/r_2)
    #return (1/(4*np.pi))*(1/np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]-y[2])**2) - 1/np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]+y[2])**2))

@njit(fastmath=True)
def gradG_plate(x,y):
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
    denom_1 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]-y[2])**2)**3
    denom_2 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]+y[2])**2)**3
    grad_G[0] = (1/(4*np.pi))*((-1.0*(x[0]-y[0]))/denom_1 + (x[0]-y[0])/denom_2)
    grad_G[1] = (1/(4*np.pi))*((-1.0*(x[1]-y[1]))/denom_1 + (x[1]-y[1])/denom_2)
    grad_G[2] = (1/(4*np.pi))*((-1.0*(x[2]-y[2]))/denom_1 + (x[2]+y[2])/denom_2)
    return grad_G

@njit(fastmath=True)
def G_free_space(x, y):
    dx = x[0] - y[0]
    dy = x[1] - y[1]
    dz = x[2] - y[2]
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    return 1.0 / (4.0 * np.pi * r)

@njit(fastmath=True)
def gradG_fast_free_space(x,y):
    grad_G = np.zeros(3)
    denom_1 = np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]-y[2])**2)**3
    grad_G[0] = (1/(4*np.pi))*(-1.0*(x[0]-y[0]))/denom_1
    grad_G[1] = (1/(4*np.pi))*(-1.0*(x[1]-y[1]))/denom_1
    grad_G[2] = (1/(4*np.pi))*(-1.0*(x[2]-y[2]))/denom_1
    return grad_G

#---------------------------#
# meshing + Preconditioning # Plan to break this into two files, one for meshing and one for preconditioning
#---------------------------#

@njit(parallel=True)
def dirInteractionMatrixBuilder(xi,yj,G):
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

@njit(parallel=True)
def neuInteractionMatrixBuilder(xi,yj,nrm, gradG):
    '''
    Builds the interaction matrix between the collocation nodes (x) in particle i and source nodes (y) in particle j

    Parameters
    ----------
    xi : ndarray of shape (m,3)
        Coords of evaluation point in particle i
    yj : ndarray of shape (n,3)
        Coords of source points in particle j
    n : ndarray of shape (m,3)
        normal vectors of surface at xi

    Returns
    -------
    S : ndarray of shape (m,n)
        Sij - matrix with the contributions of the sources y in particle j to evaluation nodes x in particle i
    '''
    n, m = xi.shape[0], yj.shape[0]
    S = np.zeros((n,m))
    for i in prange(n):
        for j in range(m):
            S[i,j] = np.dot(gradG(xi[i,:],yj[j,:]),nrm[i,:])
    return S

def buildCapSystem(U0, cluster, G=None, gradG=None, precon = True, eps = 1e-3, bcs = (1.0,0.0), verbose = False):
    '''
    Constructs linear system used to solve MFS solution to dielectric spheres.

    Parameters
    ----------
    U0 : 
    cluster : 
    precon : 
    eps : 
    verbose : 

    Returns
    -------
    
    '''
    P = cluster.get_num_spheres()
    m, n = cluster.get_collocations(0).shape[0], cluster.get_sources(0).shape[0]
    S_daggers = []  
    if precon:
        A = np.eye(P*m)
        eta = np.zeros((P*m,))
        if verbose:
            print("Building Linear System...", end='\r')
        for j in range(P):
            if bcs[0] != 0.0:
                if G is None:
                    G = G_plate
                S_dirichlet = dirInteractionMatrixBuilder(cluster.get_collocations(j), cluster.get_sources(j), G)
            else:
                S_dirichlet = np.zeros((m,n))
            if bcs[1] !=0.0:
                if gradG is None:
                    gradG = gradG_plate
                S_neumann = neuInteractionMatrixBuilder(cluster.get_collocations(j), cluster.get_sources(j), cluster.get_normal_vectors(j), gradG)
            else:
                S_neumann = np.zeros((m,n))
            S = bcs[0] * S_dirichlet + bcs[1] * S_neumann
            [U,D,V] = np.linalg.svd(S, full_matrices=False)
            keep = D > eps * D[0] # check to make sure this is what they actually did in the paper
            S_dagger = ((V[keep, :]).T * 1/D[keep]) @ U[:, keep].T
            S_daggers.append(S_dagger)
            for i in range(P):
                if i == j:
                    eta[i*m:(i+1)*m] = U0(cluster.get_collocations(i))
                    continue
                if bcs[0] != 0.0:
                    S_dirichlet = dirInteractionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j), G)
                else:
                    S_dirichlet = np.zeros((m,n))
                if bcs[1] !=0.0:
                    S_neumann = neuInteractionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j), cluster.get_normal_vectors(i),gradG) # need normal derivative at collocations
                else:
                    S_neumann = np.zeros((m,n))
                S = bcs[0] * S_dirichlet + bcs[1] * S_neumann
                A[i*m:(i+1)*m,j*m:(j+1)*m] =  S @ S_dagger
        if verbose:
            print("Linear System Built.           ", end='\n')
    else:
        P = cluster.get_num_spheres()
        m, n = cluster.get_collocations(0).shape[0], cluster.get_sources(0).shape[0]
        A = np.zeros((P*m,P*n))
        eta = np.zeros((P*m,))
        if verbose:
            print("Building Linear System...", end='\r')
        for i in range(P):
            for j in range(P):
                if bcs[0] != 0.0:
                    if G is None:
                        G = G_plate
                    S_dirichlet = dirInteractionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j), G)
                else:
                    S_dirichlet = np.zeros((m,n))
                if bcs[1] !=0.0:
                    if gradG is None:
                        gradG = gradG_plate
                    S_neumann = neuInteractionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j), cluster.get_normal_vectors(i), gradG) # need normal derivative at collocations
                else:
                    S_neumann = np.zeros((m,n))
                S = bcs[0] * S_dirichlet + bcs[1] * S_neumann
                A[i*m:(i+1)*m,j*m:(j+1)*m] = S
                if i == j:
                    eta[i*m:(i+1)*m] = U0(cluster.get_collocations(i)) # check this
        if verbose:
            print("Linear System Built.           ", end='\n')
    return {
        "A": A,
        "eta": eta,
        "S_daggers": S_daggers
    }

def buildElastSystem(Q, cluster, G=None, gradG=None, precon = True, eps = 1e-3, bcs = (1.0,0.0), verbose = False):
    '''
    Constructs linear system used to solve MFS solution to dielectric spheres.

    Parameters
    ----------
    U0 : 
    cluster : 
    precon : 
    eps : 
    verbose : 

    Returns
    -------
    
    '''
    P = cluster.get_num_spheres()
    m, n = cluster.get_collocations(0).shape[0], cluster.get_sources(0).shape[0]
    S_daggers = []  
    L = 1/n*np.ones((n,n)) # check m vs n
    I = np.eye(n)
    L_r = 1/n*np.ones((m,n)) # check m vs n
    if precon:
        A = np.eye(P*m)
        eta = np.zeros((P*m,))
        if verbose:
            print("Building Linear System...", end='\r')
        # Build S_L
        for j in range(P):
            if bcs[0] != 0.0:
                if G is None:
                    G = G_plate
                S_dirichlet = dirInteractionMatrixBuilder(cluster.get_collocations(j), cluster.get_sources(j), G)
            else:
                S_dirichlet = np.zeros((m,n))
            if bcs[1] !=0.0:
                if gradG is None:
                    gradG = gradG_plate
                S_neumann = neuInteractionMatrixBuilder(cluster.get_collocations(j), cluster.get_sources(j), cluster.get_normal_vectors(j), gradG)
            else:
                S_neumann = np.zeros((m,n))
            S = bcs[0] * S_dirichlet + bcs[1] * S_neumann
            S_L = S @ (I - L) + L_r
            eta[j*m:(j+1)*m] -= (Q[j]/n) * S.sum(axis=1)
            [U,D,V] = np.linalg.svd(S_L, full_matrices=False)
            keep = D > eps * D[0] # check to make sure this is what they actually did in the paper
            S_dagger = ((V[keep, :]).T * 1/D[keep]) @ U[:, keep].T
            S_daggers.append(S_dagger)
            for i in range(P):
                if i == j:
                    continue
                if bcs[0] != 0.0:
                    S_dirichlet = dirInteractionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j), G)
                else:
                    S_dirichlet = np.zeros((m,n))
                if bcs[1] !=0.0:
                    S_neumann = neuInteractionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j), cluster.get_normal_vectors(i),gradG) # need normal derivative at collocations
                else:
                    S_neumann = np.zeros((m,n))
                S = bcs[0] * S_dirichlet + bcs[1] * S_neumann
                eta[i*m:(i+1)*m] -= (Q[j]/n) * S.sum(axis=1)
                A[i*m:(i+1)*m,j*m:(j+1)*m] =  S @ (I-L) @ S_dagger
        if verbose:
            print("Linear System Built.           ", end='\n')

    else:
        P = cluster.get_num_spheres()
        m, n = cluster.get_collocations(0).shape[0], cluster.get_sources(0).shape[0]
        A = np.zeros((P*m,P*n))
        eta = np.zeros((P*m,))
        if verbose:
            print("Building Linear System...", end='\r')
        for i in range(P):
            for j in range(P):
                if bcs[0] != 0.0:
                    if G is None:
                        G = G_plate
                    S_dirichlet = dirInteractionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j), G)
                else:
                    S_dirichlet = np.zeros((m,n))
                if bcs[1] !=0.0:
                    if gradG is None:
                        gradG = gradG_plate
                    S_neumann = neuInteractionMatrixBuilder(cluster.get_collocations(i), cluster.get_sources(j), cluster.get_normal_vectors(i), gradG) # need normal derivative at collocations
                else:
                    S_neumann = np.zeros((m,n))
                S = bcs[0] * S_dirichlet + bcs[1] * S_neumann
                eta[i*m:(i+1)*m] -= (Q[j]/n) * S.sum(axis=1)
                A[i*m:(i+1)*m,j*m:(j+1)*m] = S @ (I - L)
                if i == j:
                    A[i*m:(i+1)*m,j*m:(j+1)*m] += L_r
        if verbose:
            print("Linear System Built.           ", end='\n')
    return {
        "A": A,
        "eta": eta,
        "S_daggers": S_daggers
    }

#---------#
# Solvers #
#---------#

def solveForWeights(sys, method = "GMRES", rtol = 1e-5, eps =1e-3, verbose=False):
    '''
    Constructs linear system used to solve MFS solution to dielectric spheres.

    Parameters
    ----------
    A : ndarray of size (,) or linear operator 
        applies matrix that represents linear system being solved
    eta : ndarray

    Method : string

    eps : float

    verbose : bool

    Returns
    -------
 
    '''
    A = sys["A"]
    eta = sys["eta"]
    if verbose:
            print("Solving for source weights...", end='\r')
    match method:
        case "SVD":
            [U,D,V] = np.linalg.svd(A, full_matrices=False)
            keep = D > eps # check to make sure this is what they actually did in the paper
            A_dagger = ((V[keep, :]).T * 1/D[keep]) @ U[:, keep].T
            alpha = A_dagger @ eta
            if verbose:
                print("Weights solved.              ", end='\n')
        case "GMRES":
            # Accepts a linear operator or square matrix A, call GMRES_MAT for non-square systems
            counter = gmres_counter(verbose)
            alpha, exit_code = gmres(A, eta, rtol=rtol, callback=counter, callback_type="legacy")
            if verbose:
                print("Weights solved.              ", end='\n')
                print(f"GMRES Converged in {counter.niter} steps")
        case "GMRES_MAT":
            if A.shape[0] == A.shape[1]:
                counter = gmres_counter(verbose)
                alpha, exit_code = gmres(A.T @ A, A.T @ eta, callback=counter, callback_type="legacy")
            else:
                counter = gmres_counter(verbose)
                alpha, exit_code = gmres(A, eta, callback=counter, callback_type="legacy")
            if verbose:
                print("Weights solved.              ", end='\n')
        case "LSQR":
            #https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html
            sol = lsqr(A, eta, show = verbose)
            alpha = sol[0]
            if verbose:
                print("Weights solved.              ", end='\n')
                print(f"LSQR converged in {sol[2]} steps")
        case "LSMR":
            #https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsmr.html
            sol = lsmr(A, eta, show = verbose)
            alpha = sol[0]
            if verbose:
                print("Weights solved.              ", end='\n')
                print(f"LSMR converged in {sol[2]} steps")
        case _:
            if A.shape[0] == A.shape[1]:
                alpha = np.linalg.inv(A) @ eta
            else:
                alpha = np.linalg.inv(A.T @ A) @ A.T @ eta
            if verbose:
                print("Weights solved.              ", end='\n')
    return alpha

def mfsCapSolver(geo_file, delta, eps, U0, precon, method, x_div, y_div=None, t_div=None, G=None, gradG=None, bc = (1.0, 0), verbose=False):
    '''
    Constructs linear system used to solve MFS solution to dielectric spheres.

    Parameters
    ----------
    geo_file : string



    delta : float
    eps : float
    U0 : 
    precon : bool
    method : stirng
    x_div : int
    y_div : int
    t_div : int
    verbose : bool
    
    Returns
    -------
 
    '''
    if y_div is None:
        y_div = x_div - 1
    if t_div is None:
        t_div = x_div - 1
    
    # Define Geometry
    sim = SphereCluster(geo_file)
    sim.build_spheres(x_div, y_div, t_div, delta)
        
    # Get Linear Systems
    sys = buildCapSystem(U0, sim, G, gradG, precon, eps, bc, verbose)
        
    # Solve Linear System
    alpha = solveForWeights(sys, method, eps, verbose)
    if precon:
        alpha = backoutWeights(alpha, sys)

    return {
        "weights": alpha,
        "cluster": sim
    }

def mfsElastSolver(geo_file, delta, eps, Q, precon, method, x_div, y_div=None, t_div=None, G=None, gradG=None, bc = (1.0, 0), verbose=False):
    '''
    Constructs linear system used to solve MFS solution to dielectric spheres.

    Parameters
    ----------
    geo_file : string



    delta : float
    eps : float
    U0 : 
    precon : bool
    method : stirng
    x_div : int
    y_div : int
    t_div : int
    verbose : bool
    
    Returns
    -------
 
    '''
    if y_div is None:
        y_div = x_div - 1
    if t_div is None:
        t_div = x_div - 1
    
    # Define Geometry
    sim = SphereCluster(geo_file)
    sim.build_spheres(x_div, y_div, t_div, delta)
        
    # Get Linear Systems
    sys = buildElastSystem(Q, sim, G, gradG, precon, eps, bc, verbose)
    
    # Solve Linear System
    alpha = solveForWeights(sys, method, eps, verbose)
    if precon:
        alpha = backoutWeights(alpha, sys)

    return {
        "weights": alpha,
        "cluster": sim
    }

#----------------#
# Post Processor #
#----------------#

def backoutWeights(gamma, sys):
    '''
    Constructs linear system used to solve MFS solution to dielectric spheres.

    Parameters
    ----------
    gamma : 
    S_daggers : 

    Returns
    -------
 
    '''
    S_daggers = sys["S_daggers"]
    m = S_daggers[0].shape[1]
    return np.concatenate([S_daggers[j] @ gamma[j*m:(j+1)*m] for j in range(len(S_daggers))])

def evalUCap(cluster, alpha, G=G_plate):
    '''
    Constructs linear system used to solve MFS solution to dielectric spheres.

    Parameters
    ----------
    cluster : 
    alpha : 

    Returns
    -------
 
    '''
    x = cluster.get_test_coord_array()
    y = np.concatenate([cluster.get_sources(i) for i in range(cluster.get_num_spheres())])
    return dirInteractionMatrixBuilder(x, y, G) @ alpha

def evalUElast(cluster, alpha, Q, G=G_plate, test_sphere_ids=None):
    '''
    Written by Claude Sonnet, medium thinking

    Potential on the boundary for the elastance system:
        u = S (I - L) alpha + L_r alpha
    i.e. the same operator that buildElastSystem enforces.

    test_sphere_ids : int array, one entry per test point, giving the sphere
        each test point lies on. If None, assumes the test points are ordered
        by sphere with an equal count per sphere (check this against SphereCluster).
    '''
    P = cluster.get_num_spheres()
    n = cluster.get_sources(0).shape[0]
    y = np.concatenate([cluster.get_sources(i) for i in range(P)])
    a = alpha.reshape(P, n)
    means = a.mean(axis=1)
    # effective strengths: (I-L) alpha + alpha0, which sum to Q on each sphere
    a_eff = a - means[:, None] + (np.asarray(Q, float) / n)[:, None]
    x = cluster.get_test_coord_array()
    u = dirInteractionMatrixBuilder(x, y, G) @ a_eff.ravel()
    phi = -means                      # eq. (41)
    if test_sphere_ids is None:
        test_sphere_ids = np.repeat(np.arange(P), x.shape[0] // P)
    return u, phi, test_sphere_ids

#--------------------#
# Data Visualization #
#--------------------#

def pv_visualize_boundary(cluster, u, colormap="inferno", window_size=(1280, 960),
                          show_edges=False, title=None, scalar_title="u"):
    faces = cluster.get_face_array().astype(np.int64)
    pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    mesh = pv.PolyData(cluster.get_test_coord_array(), pv_faces)
    mesh.point_data['u'] = u

    plotter = pv.Plotter(window_size=list(window_size))
    plotter.add_mesh(
        mesh,
        scalars='u',
        cmap=colormap,
        smooth_shading=True,
        show_edges=show_edges,
        scalar_bar_args=dict(
            title=scalar_title,
            vertical=True,
            position_x=0.88,      # fraction of window width (left edge of bar)
            position_y=0.15,      # fraction of window height (bottom edge of bar)
            height=0.7,
            width=0.06,
            fmt="%.1e",
            title_font_size=36,
            label_font_size=30,
        ),
    )
    if title:
        plotter.add_text(title, position="upper_edge", font_size=36)
    plotter.show_axes()
    plotter.show()

    return mesh

# def pv_visualize_boundary(cluster, u, colormap="inferno", window_size=(1280, 960), show_edges=False):
#     '''
#     Displays an interactive PyVista window of the MFS solution on the boundary
#     of a sphere cluster.

#     Courtesy of medium Gemini Neon

#     Parameters
#     ----------
#     cluster : object
#         Sphere cluster providing get_face_array() and get_test_coord_array().
#     u : ndarray
#         Solution values at the test points (one per mesh point).
#     colormap : str
#         Matplotlib colormap name.
#     window_size : tuple of int
#         Window resolution in pixels.
#     show_edges : bool
#         If True, overlays the triangle mesh wireframe.

#     Returns
#     -------
#     mesh : pyvista.PolyData
#         The boundary mesh with 'u' stored as point data.
#     '''
#     faces = cluster.get_face_array().astype(np.int64)
#     pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
#     mesh = pv.PolyData(cluster.get_test_coord_array(), pv_faces)
#     mesh.point_data['u'] = u

#     plotter = pv.Plotter(window_size=list(window_size))
#     plotter.add_mesh(
#         mesh,
#         scalars='u',
#         cmap=colormap,
#         smooth_shading=True,
#         show_edges=show_edges,
#     )
#     plotter.show_axes()
#     plotter.show()

#     return mesh

def pv_movie_maker(cluster, u, colormap="inferno", movie_file="rotate.mp4",
                          n_frames=180, framerate=30, window_size=(1280, 960), zoom = 2.0):
    '''
    Visualizes the MFS solution on the boundary of a dielectric sphere cluster
    and saves a video of the camera slowly rotating about the z axis.
    
    Method was written by Claude Sonnet medium thinking

    Parameters
    ----------
    cluster : object
        Sphere cluster providing get_face_array() and get_test_coord_array().
    u : ndarray
        Solution values at the test points (one per mesh point).
    colormap : str
        Matplotlib colormap name.
    movie_file : str or None
        Output path (.mp4 or .gif). If None, shows an interactive plot instead.
    n_frames : int
        Number of frames in one full revolution.
    framerate : int
        Frames per second (n_frames / framerate = video length in seconds).
    window_size : tuple of int
        Video resolution in pixels.

    Returns
    -------
    mesh : pyvista.PolyData
        The boundary mesh with 'u' stored as point data.
    '''
    faces = cluster.get_face_array().astype(np.int64)
    pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    mesh = pv.PolyData(cluster.get_test_coord_array(), pv_faces)
    mesh.point_data['u'] = u

    if movie_file is None:
        mesh.plot(scalars='u', cmap=colormap, smooth_shading=True)
        return mesh

    plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
    plotter.add_mesh(mesh, scalars='u', cmap=colormap, smooth_shading=True)

    plotter.open_movie(movie_file, framerate=framerate)

    # Circular camera path around the z axis, centered on the mesh
    path = plotter.generate_orbital_path(
        factor=zoom,          # orbit radius relative to mesh size
        shift=0.0,           # vertical offset of the orbit
        viewup=[0, 0, 1],
        n_points=n_frames,
    )

    plotter.show(auto_close=False)   # initialize the render
    plotter.orbit_on_path(path, write_frames=True, viewup=[0, 0, 1], step=1 / framerate)
    plotter.close()

    return mesh

def main():
    # Parameters for simulation
    x_div_freq = 8
    t_div_freq = 11
    #geo_file = "Geometry\\1sphere.csv"
    geo_file = "Geometry\\Profiling_tests\\profiling_test_1.csv"
    save_sys = False
    eps = 1e-5 #1e-5 # Desired level of accuracy
    offset = 0.85
    U0 = lambda x: -1.0 * x[:,2]
    Q = [1, 5]
    FS = G_plate
    gradFS = gradG_plate

    #pc_results = mfsElastSolver(geo_file, offset, eps, Q, True, "GMRES", x_div_freq, t_div=t_div_freq, G=FS, gradG=gradFS, bc= (1, 0), verbose=True)
    pc_results = mfsCapSolver(geo_file, offset, eps, U0, True, "GMRES", x_div_freq, t_div=t_div_freq, G=FS, gradG=gradFS, bc= (1, 0), verbose=True)
    #pc_results = mfsCapSolver(geo_file, offset, eps, U0, True, "GMRES", x_div_freq, t_div=t_div_freq, verbose=True)
    #ls_results = mfsCapSolver(geo_file, offset, eps, U0, False, "SVD", x_div_freq, t_div=t_div_freq, verbose=True)
    #qr_results = mfsCapSolver(geo_file, offset, eps, U0, False, "LSQR", x_div_freq, t_div=t_div_freq, verbose=True)
    #mr_results = mfsCapSolver(geo_file, offset, eps, U0, False, "LSMR", x_div_freq, t_div=t_div_freq, verbose=True)
        
    #ls_results = mfsSolver(geo_file, offset, eps, U0, False, "LSMR", x_div_freq, t_div=t_div_freq, verbose=True)

    # Pull values out of results dictionaries
    sim = pc_results["cluster"]
    alpha_pc = pc_results["weights"]
    #alpha_ls = ls_results["weights"]

    u_approx = evalUCap(sim, alpha_pc, G=FS)
    u_exact = U0(sim.get_test_coord_array()) # for Cap problem
    u_err = np.abs(u_approx-u_exact)/np.abs(u_exact)
    
    #u_exact = 1 # for elastance problem
    #u_approx, phi, ids = evalUElast(sim, alpha_pc, Q, G=FS)
    #u_err = np.abs(u_approx - phi[ids]) / np.abs(phi[ids])
    
    #mesh = pv_movie_maker(sim, u_err, movie_file="sol.mp4", n_frames = 360, zoom = 1.5)
    mesh = pv_visualize_boundary(sim, u_err)
    # pv_visualize_boundary(sim, u_err)

if __name__ == '__main__':
    main()