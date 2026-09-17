# Use this code to calvulate actual forces

import numpy as np
import pyvista as pv
from scipy.linalg import qr
from icosphere import icosphere
from scipy.spatial.distance import pdist
from numba import njit, prange
from math import erf
import sys

@njit(fastmath=True)
def G_periodic(x, y, L, Np=0):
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
def grad_G_periodic(x, y, L, Np=0):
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

@njit(fastmath=True)
def grad_G(x, y):
    """
    Gradient of the free-space Green's function for Laplace's equation in 3D.

    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.

    Returns
    -------
    gradG : ndarray of shape (3,)
        Gradient of Green's function at x due to source at y.
    """
    ddx = x[0] - y[0]
    ddy = x[1] - y[1]
    ddz = x[2] - y[2]
    r2 = ddx*ddx + ddy*ddy + ddz*ddz
    if r2 < 1e-12:
        return np.zeros(3)
    r3 = r2 * np.sqrt(r2)
    gradG = np.array([-ddx, -ddy, -ddz]) / r3
    gradG *= 1.0 / (4.0 * np.pi)
    return gradG

@njit(fastmath=True)
def G(x, y):
    """
    Free-space Green's function for Laplace's equation in 3D.

    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.

    Returns
    -------
    Green : float
        Green's function value at x due to source at y.
    """
    ddx = x[0] - y[0]
    ddy = x[1] - y[1]
    ddz = x[2] - y[2]
    r = np.sqrt(ddx*ddx + ddy*ddy + ddz*ddz)
    if r < 1e-12:
        return 0.0
    Green = 1.0 / (4.0 * np.pi * r)
    return Green

@njit
def G_reg(x, y, areg=1e-2):
    """
    Periodic Green's function for Laplace equation in 3D using direct summation.
    
    Parameters
    ----------
    x : ndarray of shape (3,)
        Evaluation point.
    y : ndarray of shape (3,)
        Source point.
    Returns
    -------
    Green : float
        Summed Green's function value at point x due to y and its periodic images.
    """
    ddx = x[0] - y[0]
    ddy = x[1] - y[1]
    ddz = x[2] - y[2]
    r = np.sqrt(ddx*ddx + ddy*ddy + ddz*ddz)
    if r < 1e-12:
        return 0.0
    Green = erf(r/(np.sqrt(2)*areg)) / (4.0 * np.pi * r)
    return Green


@njit
def grad_G_reg(x, y, areg=1e-2):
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
    ddx = x[0] - y[0]
    ddy = x[1] - y[1]
    ddz = x[2] - y[2]
    r2 = ddx*ddx + ddy*ddy + ddz*ddz
    if r2 < 1e-12:
        return np.zeros(3)
    r = np.sqrt(r2)
    r3 = r2 * r
    fact = -1.0 / (2.0*np.sqrt(2.0)*(np.pi**1.5)*areg)
    g = fact*r*np.exp(-r2/(2.0*areg*areg))
    g += (1.0/(4.0*np.pi))*erf(r/(np.sqrt(2)*areg))
    gradG = np.array([-g * ddx, -g * ddy, -g * ddz]) / r3
    return gradG

# Solve MFS
@njit(fastmath=True, parallel=True)
def setup_MFS_solve(E0, E_dir, n_hat, x_bdry, x_src, Lp=None, Np=2):
    M = x_bdry.shape[0]
    N = x_src.shape[0]
    A = np.zeros((M, N))
    b = np.zeros(M)
    for j in prange(M):
        x = x_bdry[j]
        normal = n_hat[j]
        b[j] = -E0 * normal[E_dir]
        for i in range(N):
            if Lp is not None:
                grad = grad_G_periodic(x, x_src[i], Lp, Np)
            else:
                #grad = grad_G(x, x_src[i])
                grad = grad_G_reg(x, x_src[i])
            A[j, i] = np.dot(normal, grad)
    return A, b

@njit(fastmath=True, parallel=True)
def evaluate_MFS_solution(E0, E_dir, x_eval, x_src, coeffs, Lp=None, Np=2):
    N_eval = x_eval.shape[0]
    potential = np.zeros(N_eval)
    E_field = np.zeros((N_eval, 3))
    for j in prange(N_eval):
        x = x_eval[j]
        phi_j = 0.0
        E_j = np.zeros(3)
        for i in range(x_src.shape[0]):
            if Lp is not None:
                phi_j += coeffs[i] * G_periodic(x, x_src[i], Lp, Np)
                E_j += coeffs[i] * grad_G_periodic(x, x_src[i], Lp, Np)
            else:
                # phi_j += coeffs[i] * G(x, x_src[i])
                # E_j += coeffs[i] * grad_G(x, x_src[i])
                phi_j += coeffs[i] * G_reg(x, x_src[i])
                E_j += coeffs[i] * grad_G_reg(x, x_src[i])
        E_far = np.zeros(3)
        E_far[E_dir] = E0
        E_j += E_far
        potential[j] = phi_j
        E_field[j] = E_j
    return potential, E_field

def Maxwell_Stress(E_field, n_hat):
    E_dot_n = np.sum(E_field * n_hat, axis=1)
    E_norm = np.linalg.norm(E_field, axis=1)
    stress = E_dot_n[:, None] * E_field - 0.5 * E_norm[:, None]**2 * n_hat
    return stress

if __name__ == "__main__":
    # Parameters
    E0 = 1.0
    E_dir = 2  # z-direction
    Radius = 0.5

    nu_1 = 6
    x_bdry, faces_bdry = icosphere(nu_1)
    x_bdry = Radius * x_bdry

    normals = x_bdry / np.linalg.norm(x_bdry, axis=1)[:, None]

    nu_2 = 5
    x_src, _ = icosphere(nu_2)
    x_src *= (0.85 * Radius)


    # Setup MFS system
    A, b = setup_MFS_solve(E0, E_dir, normals, x_bdry, x_src)

    # Solve for coefficients
    # coeffs = np.linalg.lstsq(A, b)
    # coeffs = coeffs[0]
    Q, R = qr(A, mode='economic')
    y = Q.T @ b
    coeffs = np.linalg.solve(R, y)
    print("MFS solve residual:", np.linalg.norm(A @ coeffs - b)/np.linalg.norm(b))
    print("Coef norm:", np.linalg.norm(coeffs))

    # Evaluate solution on boundary for verification
    potential_bdry, E_field_bdry = evaluate_MFS_solution(E0, E_dir, x_bdry, x_src, coeffs)

    E_dot_n_bdry = np.sum(E_field_bdry * normals, axis=1)
    print('Boundary E dot n (should be close to -E0 for dir component):', np.mean(np.abs(E_dot_n_bdry)), '±', np.std(np.abs(E_dot_n_bdry)))


    E_field_exact = np.zeros_like(E_field_bdry)
    # Velocity field
    R_xyz = np.sqrt(x_bdry[:,0]**2 + x_bdry[:,1]**2 + x_bdry[:,2]**2)
    E_field_exact[:,E_dir] = E0*(1.0 - 1.5 * (x_bdry[:,E_dir]**2) * (Radius**3) / (R_xyz**5) + 0.5 * Radius**3 / (R_xyz**3))
    E_field_exact[:,((E_dir-2)%3)] = -1.5 * E0 * Radius**3 * (x_bdry[:,E_dir] * x_bdry[:,((E_dir-2)%3)]) / R_xyz**5
    E_field_exact[:,((E_dir-1)%3)] = -1.5 * E0 * Radius**3 * (x_bdry[:,((E_dir-1)%3)] * x_bdry[:,E_dir]) / R_xyz**5

    # Compute Maxwell stress on boundary
    stress_bdry = Maxwell_Stress(E_field_bdry, normals)
    stress_exact = Maxwell_Stress(E_field_exact, normals)

    print("Norm of E dot n on boundary:", np.mean(np.abs(np.sum(E_field_bdry * normals, axis=1))))
    print("Norm of E exact dot n on boundary:", np.mean(np.abs(np.sum(E_field_exact * normals, axis=1))))

    # plot a quiver of the E field on the sphere
    plotter = pv.Plotter()
    plotter.add_mesh(pv.PolyData(x_bdry), color='white', point_size=5, render_points_as_spheres=True)
    plotter.add_arrows(x_bdry, E_field_bdry-E_field_exact, mag=0.1)
    #plotter.add_arrows(x_bdry, , mag=0.1, color='red')
    plotter.add_axes()
    plotter.show()
    

    # faces_pv = np.hstack([
    # np.full((faces_bdry.shape[0], 1), 3, dtype=np.int32),
    # faces_bdry
    # ]).ravel()

    # mesh = pv.PolyData(x_bdry, faces_pv)
    # mesh["Stress Magnitude"] = np.linalg.norm(stress_bdry, axis=1)

    # plotter = pv.Plotter()
    # plotter.add_mesh(mesh, scalars="Stress Magnitude", cmap="viridis")
    # plotter.add_axes()
    # plotter.show()

