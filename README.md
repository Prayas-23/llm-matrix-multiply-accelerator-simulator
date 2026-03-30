# LLM Matrix Multiply Accelerator Simulator

## Overview
This project simulates a hardware accelerator for matrix multiplication,
a core operation in Large Language Models (LLMs).

## Features
- CPU baseline using NumPy
- Tiled matrix multiplication (cache-efficient)
- Memory access simulation
- Compute operation counting
- Performance comparison

## Concepts Demonstrated
- Data tiling (like GPU tensor cores)
- Parallel computation abstraction
- Memory bandwidth constraints
- Compute vs memory bottleneck

## Future Improvements
- Add systolic array simulation
- Simulate GPU warp execution
- Add quantization (INT8)
- Model attention computation

