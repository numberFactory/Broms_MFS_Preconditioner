from icosphere import icosphere
import sys

from sphereCluster import SphereCluster

def icosphere_example():
    coords, faces = icosphere(1)
    print(coords)
    print(faces)

def main():
    #icosphere_example()
    geo_file = "Geometry\\1sphere.csv"
    sim = SphereCluster(geo_file)
    sim.build_spheres(1)
    sim.calc_vecs()
    print(sim.get_normal_vectors(1))

    return 0

if __name__ == "__main__":
    main()