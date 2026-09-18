from icosphere import icosphere

def icosphere_example():
    coords, faces = icosphere(1)
    print(coords)
    print(faces)

def main():
    icosphere_example()

    return 0

if __name__ == "__main__":
    main()