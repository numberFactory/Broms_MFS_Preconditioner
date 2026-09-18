import numpy as np
import pyvista as pv
from scipy.linalg import qr
from icosphere import icosphere
from scipy.spatial.distance import pdist
from numba import njit, prange
from math import erf
import sys

# Parameters

def compute_grid(L,N):
    x = np.linspace(-L*0.5, L*0.5, N)
    y = x.copy()
    z = x.copy()
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    return X, Y, Z


def compute_eval_grid(L,N):
    x = np.linspace(-L*0.5, L*0.5, N)
    y = x.copy()
    z = x.copy()
    Y, Z = np.meshgrid(y, z, indexing='ij')
    return Y, Z


a = 1.0
D = 2.0 * a
N = 144
L_true = 2.0 * np.pi
L = L_true - L_true / N
dx = L/N

X, Y, Z = compute_grid(L, N)
R = np.sqrt(X**2 + Y**2 + Z**2)

# Define the exterior of the sphere (collocation nodes)
nu_1 = 10
x_bdry, faces_bdry = icosphere(nu_1)
print(f"Number of boundary points: {x_bdry.shape[0]}")
h_mesh = pdist(x_bdry).flatten().min()
min_sep = 0.75*dx #1.2 * dx
areg = 1e-4 #min_sep
scale_R = (min_sep / h_mesh)
x_bdry *= scale_R

# Define the interior of the sphere (Source nodes)
nu_2 = 9
x_source, faces_source = icosphere(nu_2)
x_source = 0.5 * scale_R* x_source

a *= scale_R
D *= scale_R

R_sphere = 0.5*np.max(pdist(x_bdry, metric='euclidean')) 
print(f"half R_sphere = {0.5*R_sphere:.8f}")

cut = R < (a-0.01*dx)

# Exact solution
U = 1.0
Psi_exact = U * Z * (0.5 * (a / R)**3)
Phi_exact = U * Z * (1.0 + 0.5 * (a / R)**3)

# Velocity field
Wv = U - 0.5 * U * a**3 * (2 * Z**2 - Y**2 - X**2) / R**5
Vv = -1.5 * U * a**3 * (Z * Y) / R**5
Uv = -1.5 * U * a**3 * (X * Z) / R**5
#Uv[cut] = Vv[cut] = Wv[cut] = 0.0

# Read MFS boundary and source points
#x_bdry = np.loadtxt('./Spherical_T_data/ss009.00048')
#x_source = np.loadtxt('./Spherical_T_data/ss007.00032') * 0.8


@njit(fastmath=True)
def G(x, y, L, Np=0):
    """
    Periodic Green's function for Laplace equation in 3D using direct summation.
    
    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.
    L : float
        Period length.
    Np : int
        Number of periodic images in each direction (default 5).
    
    Returns
    -------
    Green : float
        Summed Green's function value at point x due to y and its periodic images.
    """
    Green = 0.0
    for i in range(-Np, Np+1):
        for j in range(-Np, Np+1):
            for k in range(-Np, Np+1):
                ddx = x[0] - (y[0] + i * L)
                ddy = x[1] - (y[1] + j * L)
                ddz = x[2] - (y[2] + k * L)
                r = np.sqrt(ddx*ddx + ddy*ddy + ddz*ddz)
                if r > 1e-12:
                    Green += 1.0 / (4.0 * np.pi * r)
    return Green



@njit(fastmath=True)
def grad_G(x, y, L, Np=0):
    """
    Gradient of the periodic Green's function for Laplace's equation in 3D.

    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.
    L : float
        Period length.
    Np : int
        Number of periodic images in each direction.

    Returns
    -------
    gradG : ndarray of shape (3,)
        Summed gradient of Green's function at x due to y and its periodic images.
    """
    gradG = np.zeros(3)
    for i in range(-Np, Np+1):
        for j in range(-Np, Np+1):
            for k in range(-Np, Np+1):
                ddx = x[0] - (y[0] + i * L)
                ddy = x[1] - (y[1] + j * L)
                ddz = x[2] - (y[2] + k * L)
                r2 = ddx*ddx + ddy*ddy + ddz*ddz
                if r2 > 1e-12:
                    r3 = r2 * np.sqrt(r2)
                    gradG[0] += -ddx / r3
                    gradG[1] += -ddy / r3
                    gradG[2] += -ddz / r3
    gradG *= 1.0 / (4.0 * np.pi)
    return gradG

@njit
def G_reg(x, y, L, areg, Np=0):
    """
    Periodic Green's function for Laplace equation in 3D using direct summation.
    
    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.
    L : float
        Period length.
    Np : int
        Number of periodic images in each direction (default 5).
    
    Returns
    -------
    Green : float
        Summed Green's function value at point x due to y and its periodic images.
    """
    Green = 0.0
    for i in range(-Np, Np+1):
        for j in range(-Np, Np+1):
            for k in range(-Np, Np+1):
                ddx = x[0] - (y[0] + i * L)
                ddy = x[1] - (y[1] + j * L)
                ddz = x[2] - (y[2] + k * L)
                r = np.sqrt(ddx*ddx + ddy*ddy + ddz*ddz)
                if r > 1e-12:
                    Green += erf(r/(np.sqrt(2)*areg)) / (4.0 * np.pi * r)
    return Green


@njit
def grad_G_reg(x, y, L, areg, Np=0):
    """
    Gradient of the periodic Green's function for Laplace's equation in 3D.

    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.
    L : float
        Period length.
    Np : int
        Number of periodic images in each direction.

    Returns
    -------
    gradG : ndarray of shape (3,)
        Summed gradient of Green's function at x due to y and its periodic images.
    """
    gradG = np.zeros(3)
    for i in range(-Np, Np+1):
        for j in range(-Np, Np+1):
            for k in range(-Np, Np+1):
                ddx = x[0] - (y[0] + i * L)
                ddy = x[1] - (y[1] + j * L)
                ddz = x[2] - (y[2] + k * L)
                r2 = ddx*ddx + ddy*ddy + ddz*ddz
                r = np.sqrt(r2)
                r3 = r2 * r
                if r2 > 1e-12:
                    fact = -1.0 / (2.0*np.sqrt(2.0)*(np.pi**1.5)*areg)
                    g = fact*r*np.exp(-r2/(2.0*areg*areg))
                    g += (1.0/(4.0*np.pi))*erf(r/(np.sqrt(2)*areg))
                    gradG[0] += -g * ddx / r3
                    gradG[1] += -g * ddy / r3
                    gradG[2] += -g * ddz / r3
    return gradG


# Solve MFS
def get_MFS_solve(U0, G, grad_G, n_hat, x_bdry, x_src, Y, Z, x0 = 0.0, Np=0):
    M = x_bdry.shape[0]
    N = x_src.shape[0]
    A = np.zeros((M, N))
    b = np.zeros(M)
    for j in range(M):
        x = x_bdry[j]
        normal = n_hat[j]
        b[j] = -U0 * x[2]
        for i in range(N):
            #A[j, i] = np.dot(normal, grad_G(x, x_src[i], L_true, Np))
             A[j, i] = np.dot(normal, grad_G_reg(x, x_src[i], L, areg, Np))

    # Q, Rm = qr(A, mode='economic')
    # # print rank of Rm
    # print(f"Rank of Rm: {np.linalg.matrix_rank(Rm)}")
    # # print size of Rm
    # print(f"Shape of Rm: {Rm.shape}")
    # alpha = np.linalg.solve(Rm, Q.T @ b)

    U, s, Vh = np.linalg.svd(A, full_matrices=False)

    # Set absolute cutoff threshold
    cutoff = 1e-10

    # Keep only components above cutoff
    keep = s > cutoff
    U_r = U[:, keep]          # Reduced U
    s_r = s[keep]             # Reduced singular values
    Vh_r = Vh[keep, :]        # Reduced V^H

    # Solve using truncated SVD
    alpha = Vh_r.T @ ((U_r.T @ b) / s_r)

    print(f"Rel rsidual norm: {np.linalg.norm(A @ alpha - b)/np.linalg.norm(b):.2e}")

    shape = Y.shape
    Psi = np.zeros_like(Y)
    Umfs = np.zeros_like(Y)
    Vmfs = np.zeros_like(Y)
    Wmfs = np.zeros_like(Y)

    k = 0
    for idx in np.ndindex(Y.shape):
        yval = Y[idx]
        zval = Z[idx]
        x_eval = np.array([x0, yval, zval])
        print(f"Processing point {k+1}/{Y.size}", end='\r')
        k += 1
        #x_eval = np.array([X.flat[k], Y.flat[k], Z.flat[k]])
        #phi_k = U * x_eval[2]
        psi_k = 0.0
        u_k = U0
        v_k = w_k = 0.0
        for kk in range(N):
            y = x_src[kk]
            gval = G_reg(x_eval, y, L, areg, Np)
            ggrad = grad_G_reg(x_eval, y, L, areg, Np)
            # gval = G(x_eval, y, L_true, Np)
            # ggrad = grad_G(x_eval, y, L_true, Np)
            psi_k += alpha[kk] * gval
            u_k += alpha[kk] * ggrad[0]
            v_k += alpha[kk] * ggrad[1]
            w_k += alpha[kk] * ggrad[2]
        Psi[idx] += psi_k
        Umfs[idx] += u_k
        Vmfs[idx] += v_k
        Wmfs[idx] += w_k

    return A, b, Psi, Umfs, Vmfs, Wmfs

# Boundary normals
normals = x_bdry / np.linalg.norm(x_bdry, axis=1)[:, None]
Yeval, Zeval = compute_eval_grid(L,N)
x0 = 0.0
A, b, Psi_mfs, Umfs, Vmfs, Wmfs = get_MFS_solve(U, G, grad_G, normals, x_bdry, x_source, Yeval, Zeval, x0=0.0, Np=0)

# Compute analytic solution and error on Y-Z slice
Reval = np.sqrt(x0**2 + Yeval**2 + Zeval**2)
Psi_exact_2 = U * Zeval * (0.5 * (a / Reval)**3)
Psi_exact_2[Reval < a] = 0.0  # mask interior
#Psi_mfs[Reval < (a+2*dx)] = 0.0
Error = np.abs(Psi_mfs - Psi_exact_2)

print('max Phi exact:', np.max(Psi_exact_2.flatten()))
print('min Phi exact:', np.min(Psi_exact_2.flatten()))

print('max Phi approx:', np.max(Psi_mfs.flatten()))
print('min Phi approx:', np.min(Psi_mfs.flatten()))



# Create 2D grid for PyVista
points = np.c_[np.full_like(Yeval, x0).ravel(order='F'), Yeval.ravel(order='F'), Zeval.ravel(order='F')]
print(f"Points shape: {points.shape}, Psi_mfs shape: {Psi_mfs.shape}, Psi_exact_2 shape: {Psi_exact_2.shape}, Error shape: {Error.shape}")
grid2d = pv.StructuredGrid()
grid2d.points = points
grid2d.dimensions = Yeval.shape + (1,)
MFS_sol = Psi_mfs.ravel(order='F')
# clip to be between exact max an min
MFS_sol = np.clip(MFS_sol, np.min(Psi_exact_2.flatten()), np.max(Psi_exact_2.flatten()))
grid2d["psi_mfs"] = MFS_sol
grid2d["psi_exact"] = Psi_exact_2.ravel(order='F')
grid2d["error"] = Error.ravel(order='F')

# Plot with PyVista
plotter = pv.Plotter(shape=(1, 2))
plotter.subplot(0, 0)
plotter.add_mesh(grid2d, scalars="psi_mfs", cmap="turbo")
plotter.add_text("MFS Approximation on Y-Z Plane", font_size=10)
plotter.set_background("white")

# plot verticees of positions in 3d
plotter.add_mesh(
    pv.PolyData(x_bdry),
    color='black',
    point_size=5,
    render_points_as_spheres=True,
    name="Sphere Points"
)

# plot verticees of positions in 3d
plotter.add_mesh(
    pv.PolyData(x_source),
    color='red',
    point_size=3,
    render_points_as_spheres=True,
    name="Src Points"
)



plotter.subplot(0, 1)
plotter.add_mesh(grid2d, scalars="psi_exact", cmap="turbo")
plotter.add_text("Exact Y-Z Plane", font_size=10)
plotter.set_background("white")



plotter.show(title="YZ Plane Slice of φ with 3D Grid")

# # Solve MFS
# def get_MFS_solve(U, G, grad_G, n_hat, x_bdry, x_src, X, Y, Z):
#     M = x_bdry.shape[0]
#     N = x_src.shape[0]
#     A = np.zeros((M, N))
#     b = np.zeros(M)
#     for j in range(M):
#         x = x_bdry[j]
#         normal = n_hat[j]
#         b[j] = -U * x[2]
#         for i in range(N):
#             A[j, i] = np.dot(normal, grad_G_reg(x, x_src[i], L, areg))
#             # A[j, i] = np.dot(normal, grad_G_reg(x, x_src[i], L, areg))

#     Q, Rm = qr(A, mode='economic')
#     alpha = np.linalg.solve(Rm, Q.T @ b)

#     shape = X.shape
#     Psi = np.zeros_like(X)
#     Umfs = np.zeros_like(X)
#     Vmfs = np.zeros_like(X)
#     Wmfs = np.zeros_like(X)

#     for k in range(X.size):
#         print(f"Processing point {k+1}/{X.size}", end='\r')
#         x_eval = np.array([X.flat[k], Y.flat[k], Z.flat[k]])
#         #phi_k = U * x_eval[2]
#         psi_k = 0.0
#         u_k = U
#         v_k = w_k = 0.0
#         for i in range(N):
#             y = x_src[i]
#             # gval = G_reg(x_eval, y, L, areg)
#             # ggrad = grad_G_reg(x_eval, y, L, areg)
#             gval = G(x_eval, y, L)
#             ggrad = grad_G(x_eval, y, L)
#             psi_k += alpha[i] * gval
#             u_k += alpha[i] * ggrad[0]
#             v_k += alpha[i] * ggrad[1]
#             w_k += alpha[i] * ggrad[2]
#         Psi.flat[k] = psi_k
#         Umfs.flat[k] = u_k
#         Vmfs.flat[k] = v_k
#         Wmfs.flat[k] = w_k

#     return A, b, Psi, Umfs, Vmfs, Wmfs

# # Boundary normals
# normals = x_bdry / np.linalg.norm(x_bdry, axis=1)[:, None]
# A, b, Psi_mfs, Umfs, Vmfs, Wmfs = get_MFS_solve(U, G, grad_G, normals, x_bdry, x_source, X, Y, Z)

# # Mask inside
# Psi_mfs[cut] = Umfs[cut] = Vmfs[cut] = Wmfs[cut] = 0.0
# Psi_exact[cut] = 0.0
# Error = (np.abs(Psi_mfs - Psi_exact) + 1e-14) #np.log
# Error[cut] = 0.0

# # Convert fields to PyVista structured grid
# grid = pv.StructuredGrid()
# grid.points = np.c_[X.ravel(order='F'), Y.ravel(order='F'), Z.ravel(order='F')]
# grid.dimensions = X.shape
# grid["psi_exact"] = Psi_exact.ravel(order='F')
# grid["psi_mfs"] = Psi_mfs.ravel(order='F')
# grid["error"] = Error.ravel(order='F')

# # Vector field for MFS
# vectors = np.c_[Umfs.ravel(order='F'), Vmfs.ravel(order='F'), Wmfs.ravel(order='F')]
# grid["velocity"] = vectors

# # Immersed boundary surface
# sphere = pv.Sphere(radius=a, theta_resolution=100, phi_resolution=100)

# # PyVista plotting
# plotter = pv.Plotter(shape=(1, 2), border=False)

# # Panel 1: Exact solution slice
# plotter.subplot(0, 0)
# plotter.add_mesh(sphere, color=[1.0, 0.0, 0.45], opacity=0.7)
# plotter.add_mesh(grid.slice(normal='x', origin=(0, 0, 0)),
#                  scalars="psi_mfs", cmap="plasma", opacity=1.0)
# plotter.add_axes()
# plotter.view_vector([1, 1, 0.5])
# plotter.set_background("white")
# plotter.add_text("Exact Potential", font_size=10)

# # Panel 2: MFS approximation & error
# plotter.subplot(0, 1)
# plotter.add_mesh(sphere, color=[1.0, 0.0, 0.45], opacity=0.7)
# plotter.add_mesh(grid.slice(normal='x', origin=(0, 0, 0)),
#                  scalars="error", cmap="turbo", opacity=1.0)
# #plotter.add_arrows(grid.points, vectors * 0.05, mag=1.0, color='white', opacity=0.8)
# plotter.add_axes()
# plotter.view_vector([1, 1, 0.5])
# plotter.set_background("white")
# plotter.add_text("MFS Log Error + Velocity", font_size=10)

# plotter.show(title="MFS Potential and Log Error (No Streamslice)")


################################################
