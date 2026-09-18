# Uses the methods outlined in https://doi.org/10.1007/s10444-025-10258-4 to efficiently solve the MFS sphere problem
import numpy as np
from numba import njit
from scipy.space.distance import pdist
from icosphere import icosphere
import sys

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

def geometryReader(filename):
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
    '''
    spheres = np.loadtext('filename', delimeter=',')
    centers, radii = spheres[:3,:], spheres[3,:]
    return centers, radii

def sysBuilder():
    A = np.zeros

def main():
    # Control Panel General use
    x_div_freq = 10
    geo_file = "Geometry\\1sphere.csv"

    # Control Panel Expert use
    y_div_freq = x_div_freq -1

    # Part 1: Define control volumes, collocation nodes and sources
    y_coords, y_faces = icosphere(y_div_freq)    # Get points for sources
    x_coords, x_faces = icosphere(x_div_freq)     # Get points for boundaries
    geometryReader(geo_file)

    #Part : Build the A matrix
    

    # Part : Calculate pseudo inverse/preconditioner (can also do error bonding here)


    # Part : Solve preconditioned problem

    return 0

if __name__ == '__main__':
    main()