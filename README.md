# Galaxy Sim

A 2D galaxy simulation in one C file, compiled to a single HTML page with Emscripten.
Watch two galaxies collide, or run one galaxy and throw black holes into it.

![Galaxy collision](docs/screenshots/collision.png)

## Run

Open `index.html` in a browser. No server or install is needed.

## Controls

- **Galaxy collision** / **One galaxy** restart with that scene.
- **Throw black hole**: turn it on, then drag and release to launch one.
- **Pause** and **Speed** (1x to 8x) control time.
- With Throw black hole off, drag to pan. Scroll or pinch to zoom.

## How it works

- Gravity: particle-mesh FFT (Hockney and Eastwood).
- Gas: smoothed particle hydrodynamics with Monaghan viscosity.
- Galaxies: live disks in Hernquist halos, kick-drift leapfrog.
- Stars form from dense cool gas, and supernovae return it, so new stars can form from the debris.

It is a simplified model: a 2D sheet with a fixed SPH radius, fitted dynamical friction and compressed stellar lifetimes.

## Build

Needs the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html).

```sh
emcc universe.c -O3 -sSINGLE_FILE=1 -o index.html
```

## Screenshots

| One galaxy | Black holes thrown in |
|---|---|
| ![One galaxy](docs/screenshots/one-galaxy.png) | ![Black holes](docs/screenshots/black-holes.png) |
