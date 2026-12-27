# 2D Eulerian Smoke Simulation

A real-time 2D incompressible smoke and fluid simulation written from scratch in C++20 and OpenGL 4.3 Core Profile, accelerated with GLSL compute shaders.

## MAC Staggered Grid:

In a collocated grid where pressure and velocity share the same cell center, checkerboard pressure artifacts (odd-even decoupling) can appear. A MAC (Marker-and-Cell) grid avoids this by staggering where each value lives:

1. Cell centers (width x height): Pressure, divergence, smoke density, and solid flags.
2. Vertical cell faces ((width + 1) x height): Horizontal velocity u.
3. Horizontal cell faces (width x (height + 1)): Vertical velocity v.

## Simulation Pipeline:

Every frame, the simulation updates the fluid on the fixed grid in this order:

1. Solid Boundaries:
   Obstacle cells are stored in a solid mask texture (GL_R8). Velocity components pointing into solid walls are zeroed out so smoke flows around obstacles instead of passing through them.

2. Pressure, Gauss-Seidel, and SOR (Incompressibility):
   The solver computes the divergence (net flow in and out) of each cell. It then solves the Pressure Poisson equation iteratively using Red-Black Gauss-Seidel with Successive Over-Relaxation (SOR) to converge faster while keeping omega below 2 for stability. Subtracting the pressure gradient from the velocity field forces the flow to swirl with near-zero divergence.

3. Vorticity Confinement:
   Grid-based updates naturally smooth out fine details. This step measures the local curl (swirl) of the velocity field and applies a small rotational force back in to keep the smoke lively and turbulent.

4. Semi-Lagrangian Advection:
   Instead of pushing values forward (which can blow up numerically), each cell looks backward along the velocity field (prevPos = pos - velocity * dt) to find where the fluid came from. Double-buffered fields (uTemp, vTemp, densityTemp) are swapped so values are not overwritten mid-step.

5. Bilinear Interpolation:
   Because the backtraced position usually lands between grid points, bilinear interpolation blends the 4 nearest neighboring cells (with clamping at boundaries) to sample smooth values for density and velocity.

## GPU Acceleration:

OpenGL 4.3 compute shaders run the grid updates in parallel on the GPU using image2D textures:

1. Scalar and velocity fields use GL_R32F (32-bit floating point) for simulation precision.
2. The solid obstacle mask uses GL_R8 (8-bit unsigned integer) for wall and fluid flags.
3. Red-Black SOR splits pressure updates into two alternating checkerboard passes so neighboring GPU threads do not overwrite each other while reading and writing VRAM.

## Tech Stack:

1. Language: C++20
2. Graphics and Compute: OpenGL 4.3 Core Profile, GLSL Compute Shaders
3. Libraries: GLFW, GLAD, Dear ImGui
4. Build System: CMake and Ninja (MSYS2 UCRT64 on Windows 11)

## Build and Run (Windows 11 / MSYS2 UCRT64):

Open an MSYS2 UCRT64 terminal in the project root folder (where CMakeLists.txt is located) and run:

```bash
cmake -S . -B build -G Ninja
cmake --build build
./build/SmokeSimulation.exe
```

## Project Structure:

```text
src/                C++20 source and header files (MACGrid, solver, render loop)
shaders/            GLSL vertex, fragment, and compute shaders
CMakeLists.txt      CMake build configuration
.gitignore          Excludes build artifacts and local IDE settings
README.md
```

## Roadmap:

1. Thermal buoyancy plumes (temperature-driven rising smoke)
2. Karman vortex shedding preset
3. RGB image swirl canvas

## Reference:

Inspired by Sebastian Lague's smoke simulation video (https://www.youtube.com/watch?v=Q78wvrQ9xsU).

## License:

This project is open source and available under the MIT License.
