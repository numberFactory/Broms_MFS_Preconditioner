import numpy as np
from icosphere import icosphere
from numba import njit

class SphereCluster:
    def __init__(self, filename = None):
        self.centers = []
        self.radii = []
        self.source_coords = []
        self.collocation_coords = []
        self.testing_coords = []
        self.faces = []
        self.num_spheres = 0
        self.normal_vecs = []
        if filename is not None:
            self.centers, self.radii = geometryReader(filename)
            self.num_spheres = len(self.radii)

    def set_spheres(self, filename):
        self.centers, self.radii = geometryReader(filename)
        self.num_spheres = len(self.radii)
        return 0

    #def set_spheres_from_arrays(self, source_coords, collocation_coords, testing_coords, faces):

    def set_sphere_over_wall(self,r,d):
        '''
        Defines geomretry for a single sphere over a conducting plate in free space
        r - radius of sphere
        d - distance from wall to sphere
        '''
        self.centers = np.array([[0,0,d+r]])
        self.radii = np.array([r])
        self.num_spheres = 1
        return 0

    def set_pair(self,r,d):
        '''
        Defines geometry for 2 spheres in free space
        r - radius of spheres
        d - distance between spheres (edge to edge)
        '''
        self.centers = np.array([[(d/2)+r,0,0], [(-d/2.0)-r,0,0]])
        self.radii = np.array([r,r])
        self.num_spheres = 2
        return 0

    # Setters
    def build_spheres(self, x_freq, y_freq = None, t_freq = None, delta = .85):
        if y_freq is None:
            y_freq = x_freq - 1
        if t_freq is None:
            t_freq = x_freq + 1
        y_coords, y_faces = icosphere(y_freq)    # Get points for sources
        x_coords, x_faces = icosphere(x_freq)
        test_coords, test_faces = icosphere(t_freq)
        for i in range(self.num_spheres):
            self.source_coords.append(scaleShiftSphere(y_coords, self.centers[i], self.radii[i]*delta))
            self.collocation_coords.append(scaleShiftSphere(x_coords, self.centers[i], self.radii[i]))
            self.testing_coords.append(scaleShiftSphere(test_coords, self.centers[i], self.radii[i]))
            self.faces.append(test_faces + i*test_coords.shape[0])
        return 0

    def calc_vecs(self):
        for i in range(self.num_spheres):
            n_vecs = self.collocation_coords[i] - self.centers[i]
            norms = np.linalg.norm(n_vecs, axis=1, keepdims=True)
            self.normal_vecs.append(n_vecs / norms)

    # Getters
    def get_sources(self, which_sphere):
        return self.source_coords[which_sphere]

    def get_collocations(self, which_sphere):
        return self.collocation_coords[which_sphere]

    def get_test_coord_array(self):
        return np.concatenate(self.testing_coords, axis=0)

    def get_face_array(self):
        return np.concatenate(self.faces, axis=0)

    def get_num_spheres(self):
        return self.num_spheres

    def get_normal_vectors(self, which_sphere):
        return self.normal_vecs[which_sphere]


#------------------#
# Helper functions #
#------------------#

@njit(fastmath=True)
def scaleShiftSphere(coords, center, r):
    '''
    Takes coordinates of icosphere and scales them

    Parameters
    ----------
    coords : ndarry of shape (n,3)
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