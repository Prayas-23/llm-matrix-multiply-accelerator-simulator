import streamlit as st
import matplotlib.pyplot as plt

from utils import generate_matrix, cpu_matmul
from accelerator import MatrixAccelerator, AcceleratorConfig


st.set_page_config(page_title="LLM Accelerator Simulator", layout="wide")

st.title("🚀 LLM Matrix Multiply Accelerator Simulator")

st.markdown("Simulating hardware acceleration (tiling + compute optimization)")


# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Configuration")

matrix_size = st.sidebar.slider("Matrix Size", 64, 1024, 256, step=64)
tile_size = st.sidebar.selectbox("Tile Size", [16, 32, 64, 128], index=2)
num_cores = st.sidebar.selectbox("Cores", [2, 4, 8, 16], index=2)

run_button = st.sidebar.button("Run Simulation")

# ---------------- RUN ----------------
if run_button:
    st.subheader("📊 Running Simulation...")

    A = generate_matrix(matrix_size, matrix_size)
    B = generate_matrix(matrix_size, matrix_size)

    # CPU
    _, cpu_time = cpu_matmul(A, B)

    # Accelerator
    config = AcceleratorConfig(tile_size=tile_size, num_cores=num_cores)
    accelerator = MatrixAccelerator(config)

    _, stats = accelerator.tiled_matmul(A, B)

    speedup = cpu_time / stats.time_taken

    # ---------------- RESULTS ----------------
    col1, col2, col3 = st.columns(3)

    col1.metric("CPU Time (s)", f"{cpu_time:.4f}")
    col2.metric("Accelerator Time (s)", f"{stats.time_taken:.4f}")
    col3.metric("Speedup", f"{speedup:.2f}x")

    st.markdown("---")

    st.write("### 📈 Detailed Stats")
    st.write(f"Memory Access: {stats.memory_access}")
    st.write(f"Compute Ops: {stats.compute_ops}")

    # ---------------- GRAPH ----------------
    st.write("### 📊 Comparison")

    labels = ["CPU", "Accelerator"]
    values = [cpu_time, stats.time_taken]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Performance Comparison")

    st.pyplot(fig)