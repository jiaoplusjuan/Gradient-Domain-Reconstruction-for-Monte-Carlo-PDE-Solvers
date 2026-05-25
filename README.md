<!-- <p align="center">
<img src="imgs/logo.png" height="70.4" width="349.6">
</p> -->

<h1 align="center">Gradient-Domain Reconstruction for Monte Carlo PDE Solvers</h1>

<p align="center">
<strong>Official Code for <em>Gradient-Domain Reconstruction for Monte Carlo PDE Solvers</em></strong><br>
ACM Transactions on Graphics (SIGGRAPH 2026)<br>
<strong>SIGGRAPH 2026 Technical Papers Honorable Mention Award</strong>
</p>

<p align="center">
<a href="https://jiaoplusjuan.github.io/GDMCPDE.html">Project Page</a> |
<a href="https://jiaoplusjuan.github.io/paper/Gradient-Domain-Reconstruction-for-Monte-Carlo-PDE-Solvers.pdf">Paper PDF</a>
</p>

<p align="center">
<img src="demo/imgs/teaser2.png" width="100%">
</p>

## Overview

This repository contains the official implementation for **Gradient-Domain Reconstruction for Monte Carlo PDE Solvers**.

Our code is based on [Zombie](https://github.com/rohan-sawhney/zombie/tree/main), and adds a lightweight 2D demo implementation of the gradient-domain reconstruction pipeline for Monte Carlo PDE solvers.

## Build

```bash
git clone https://github.com/jiaoplusjuan/Gradient-Domain-Reconstruction-for-Monte-Carlo-PDE-Solvers.git
cd Gradient-Domain-Reconstruction-for-Monte-Carlo-PDE-Solvers
git submodule update --init --recursive
mkdir build
cd build
cmake ..
make -j4
```

## Demo

The main demo code lives under `demo/`. The lightweight 2D example and related model-problem assets are provided in `demo/model_problems/`.

## License

This project builds on [Zombie](https://github.com/rohan-sawhney/zombie/tree/main). The original Zombie MIT license and copyright notice are retained in [LICENSE](LICENSE).
