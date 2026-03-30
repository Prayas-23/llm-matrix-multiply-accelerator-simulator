from utils import generate_matrix, cpu_matmul
from accelerator import MatrixAccelerator, AcceleratorConfig

import matplotlib.pyplot as plt


def run_simulation(n, accelerator):
    print(f"\nRunning simulation for {n}x{n} matrices")

    A = generate_matrix(n, n)
    B = generate_matrix(n, n)

    # CPU baseline
    _, cpu_time = cpu_matmul(A, B)

    # Accelerator
    _, stats = accelerator.tiled_matmul(A, B)

    speedup = cpu_time / stats.time_taken

    print(f"CPU Time        : {cpu_time:.4f} sec")
    print(f"Accelerator Time: {stats.time_taken:.4f} sec")
    print(f"Memory Access   : {stats.memory_access}")
    print(f"Compute Ops     : {stats.compute_ops}")
    print(f"Speedup         : {speedup:.2f}x")

    return cpu_time, stats.time_taken, speedup


def run_experiments():
    sizes = [128, 256, 512, 768]

    cpu_times = []
    acc_times = []
    speedups = []

    config = AcceleratorConfig(tile_size=64, num_cores=8)
    accelerator = MatrixAccelerator(config)

    print("\n===== LLM Accelerator Simulation =====")

    for n in sizes:
        cpu, acc, sp = run_simulation(n, accelerator)

        cpu_times.append(cpu)
        acc_times.append(acc)
        speedups.append(sp)

    plot_results(sizes, cpu_times, acc_times, speedups)


def plot_results(sizes, cpu_times, acc_times, speedups):
    plt.figure()

    plt.plot(sizes, cpu_times, marker='o', label="CPU")
    plt.plot(sizes, acc_times, marker='o', label="Accelerator")

    plt.xlabel("Matrix Size")
    plt.ylabel("Time (seconds)")
    plt.title("Performance Comparison")
    plt.legend()
    plt.grid()

    plt.show()

    # Speedup plot
    plt.figure()
    plt.plot(sizes, speedups, marker='o')
    plt.xlabel("Matrix Size")
    plt.ylabel("Speedup")
    plt.title("Accelerator Speedup")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    run_experiments()