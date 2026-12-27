# Code for Figures 2–8

These notebooks and scripts accompany *Reshaping nonclassical properties and metrological performance of entangled coherent states via post-selected von Neumann measurements*.

**Can greater phase sensitivity compensate for discarded trials?** Figure 2 shows how often post-selection succeeds. Figure 6 shows how that probability enters the effective quantum Cramér–Rao bound (QCRB) for phase estimation.

## Figure guide

The coherent amplitude is *r*. The couplings vary together (*s*₁ = *s*₂ = *s*) or independently (*s*₁, *s*₂).

| Fig. | Quantity | Scan | Mathematica | Python |
| :---: | :--- | :---: | :---: | :---: |
| **2** | Success probability | *s* | [Figure 2.nb](./Figure%202.nb) | — |
| **3** | Two‑mode squeezing | *s* | [Figure 3.nb](./Figure%203.nb) | [Figure 3.py](./Figure%203.py) |
| **4** | Phase‑space maps | *γ*, *β* / *x*, *p* | [Figure 4..nb](./Figure%204..nb) | — |
| **5(a)** | Hillery–Zubairy *E* | *r* | [Figure 5a.nb](./Figure%205a.nb) | — |
| **5(b)** | Hillery–Zubairy *E* | *s* | [Figure 5b.nb](./Figure%205b.nb) | — |
| **5(c)** | Hillery–Zubairy *E* | *s*₁, *s*₂ | — | [Figure 5c.py](./Figure%205c.py) |
| **5(d)** | Linear entropy | *r* | [Figure 5d.nb](./Figure%205d.nb) | — |
| **5(e)** | Linear entropy | *s* | [Figure 5e.nb](./Figure%205e.nb) | — |
| **5(f)** | Linear entropy | *s*₁, *s*₂ | — | [Figure 5f.py](./Figure%205f.py) |
| **6** | Effective QCRB | *N*<sub>post</sub>, θ₁, θ₂ | [Figure 6.nb](./Figure%206.nb) | [Figure 6.py](./Figure%206.py) |
| **7** | State fidelity | *s* | [Figure 7.nb](./Figure%207.nb) | — |
| **8(a)** | Negativity (θ₁ ≠ θ₂) | *τ* | [Figure 8.nb](./Figure%208.nb) | [Figure 8a.py](./Figure%208a.py) |
| **8(b)** | Negativity (θ₁ = θ₂) | *τ* | [Figure 8.nb](./Figure%208.nb) | [Figure 8b.py](./Figure%208b.py) |

- **Figure 3** tracks quadrature and sum squeezing. **Figure 7** compares the post-selected state with the initial state.
- **Figure 4** shows real-axis slices of the joint quasiprobability in (Re γ, Re β) and the single-mode Wigner function in (*x*, *p*).
- **Figure 5** compares the Hillery–Zubairy correlation *E* with linear entropy. Panels (a, d), (b, e) and (c, f) share the same scan.
- **Figure 6** varies the post-selected mean photon number *N*<sub>post</sub> in (a) and the pre-selection angles in (b) and (c).
- **Figure 8** tracks entanglement under local photon loss for **(a)** θ₁ = 0, θ₂ = 4π/5 and **(b)** θ₁ = θ₂ = 4π/5.

## Wolfram Quantum Framework

[Official website](https://www.wolfram.com/quantum-computation-framework/) · [Package and installation](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/) · [Second quantization tutorial](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/tutorial/SecondQuantization.html)

The Wolfram Quantum Framework provides tools for symbolic and numerical calculations with quantum states and operators. The Mathematica notebooks for Figures 2, 5 and 7 load its `SecondQuantization` module to describe light in the photon-number basis.

**How can one optical mode reveal entanglement between two?** The notebook for [Figure 5(d)](./Figure%205d.nb) starts with the normalized post-selected state. It uses [`QuantumPartialTrace`](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/ref/QuantumPartialTrace.html) to trace out mode *b*, then computes the linear entropy of mode *a*.

$$
\rho_a = \mathrm{Tr}_b(|\Phi\rangle\langle\Phi|), \qquad
E_{\mathrm{lin}} = 1 - \mathrm{Tr}(\rho_a^2).
$$

Before photon loss, the two modes form a pure state. A positive linear entropy for either mode therefore signals entanglement between them.

## Running the code

- **Mathematica** · For Figures 2, 5 and 7, install the framework once with `PacletInstall["Wolfram/QuantumFramework"]`. Open the `.nb` file and evaluate the cells in order.
- **Python** · The scripts use NumPy and Matplotlib. Figures 3 and 5 also use QuTiP, while Figures 6 and 8 use SciPy. `Figure 8a.py` selects the macOS plotting backend.
