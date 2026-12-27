# Code for Figures 2–8

These scripts and notebooks accompany the paper *Reshaping nonclassical properties and metrological performance of entangled coherent states via post-selected von Neumann measurements*.

| Figure | What the code plots | Source files |
| --- | --- | --- |
| 2 | Post-selection success probability versus coupling strength | [Figure 2.nb](./Figure%202.nb) |
| 3 | Two-mode quadrature squeezing and sum squeezing versus coupling strength | [Figure 3.nb](./Figure%203.nb) · [Figure 3.py](./Figure%203.py) |
| 4 | Cross sections of the joint quasiprobability and Wigner functions of the reduced single-mode state | [Figure 4..nb](./Figure%204..nb) |
| 5(a) | Hillery–Zubairy correlation versus coherent amplitude *r* | [Figure 5a.nb](./Figure%205a.nb) |
| 5(b) | Hillery–Zubairy correlation versus the common coupling strength | [Figure 5b.nb](./Figure%205b.nb) |
| 5(c) | Hillery–Zubairy correlation as the two couplings vary independently | [Figure 5c.py](./Figure%205c.py) |
| 5(d) | Linear entropy versus coherent amplitude *r* | [Figure 5d.nb](./Figure%205d.nb) |
| 5(e) | Linear entropy versus the common coupling strength | [Figure 5e.nb](./Figure%205e.nb) |
| 5(f) | Linear entropy as the two couplings vary independently | [Figure 5f.py](./Figure%205f.py) |
| 6 | Effective quantum Cramér–Rao bound for phase estimation versus post-selected mean photon number and pre-selection angles | [Figure 6.nb](./Figure%206.nb) · [Figure 6.py](./Figure%206.py) |
| 7 | Fidelity between the initial and post-selected states versus coupling strength | [Figure 7.nb](./Figure%207.nb) |
| 8(a) | Entanglement negativity over time under local photon loss for θ₁ = 0 and θ₂ = 4π/5 | [Figure 8.nb](./Figure%208.nb) · [Figure 8a.py](./Figure%208a.py) |
| 8(b) | Entanglement negativity over time under local photon loss for θ₁ = θ₂ = 4π/5 | [Figure 8.nb](./Figure%208.nb) · [Figure 8b.py](./Figure%208b.py) |

## Software

- Open `.nb` files in **Wolfram Mathematica**.
- The **Python** scripts (`.py`) use NumPy and Matplotlib. Figures 3 and 5 also use QuTiP, and Figures 6 and 8 use SciPy. `Figure 8a.py` selects the macOS plotting backend.

### Wolfram Quantum Framework

The [Wolfram Quantum Framework](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/) is a Wolfram Language package for symbolic and numerical calculations with quantum states and operators. The notebooks for Figures 2, 5 and 7 load its `SecondQuantization` module to model the two optical modes. For example, [Figure 5d.nb](./Figure%205d.nb) uses `QuantumPartialTrace` to obtain the reduced state of one mode and then calculates its linear entropy.
