import numpy as np
import time 

def generate_matrix(n,m):
    return np.random.rand(n,m)

def cpu_matmul(A,B):
    start = time.time()
    C = np.dot(A,B)
    end = time.time()
    return C,end - start


