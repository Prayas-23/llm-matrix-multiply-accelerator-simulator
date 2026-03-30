import numpy as np
import time

class AcceleratorConfig:
    def __init__(self, tile_size=32, num_cores=4, bandwidth=1e9):
        self.tile_size = tile_size
        self.num_cores = num_cores
        self.bandwidth = bandwidth  # bytes/sec


class AcceleratorStats:
    def __init__(self):
        self.memory_access = 0
        self.compute_ops = 0
        self.time_taken = 0


class MatrixAccelerator:
    def __init__(self, config: AcceleratorConfig):
        self.config = config

    def tiled_matmul(self, A, B):
        n, k = A.shape
        k2, m = B.shape
        assert k == k2

        tile = self.config.tile_size
        stats = AcceleratorStats()

        C = np.zeros((n, m))
        start_time = time.time()

        for i in range(0, n, tile):
            for j in range(0, m, tile):
                for t in range(0, k, tile):

                    A_tile = A[i:i+tile, t:t+tile]
                    B_tile = B[t:t+tile, j:j+tile]

                    # Memory access simulation
                    stats.memory_access += A_tile.size + B_tile.size

                    # Compute simulation
                    C[i:i+tile, j:j+tile] += np.dot(A_tile, B_tile)
                    stats.compute_ops += 2 * A_tile.shape[0] * B_tile.shape[1] * A_tile.shape[1]

        end_time = time.time()
        stats.time_taken = end_time - start_time

        return C, stats