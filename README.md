# Code for Figures 2–8

These notebooks and scripts accompany *Reshaping nonclassical properties and metrological performance of entangled coherent states via post-selected von Neumann measurements*.

**Can greater phase sensitivity compensate for discarded trials?** Figure 2 shows how often post-selection succeeds. Figure 6 shows how that probability enters the effective quantum Cramér–Rao bound (QCRB) for phase estimation.

## Figure guide

The coherent amplitude is *r*. The couplings vary together (*s*₁ = *s*₂ = *s*) or independently (*s*₁, *s*₂).

| In the paper | Quantity | Scan | Mathematica | Python |
| :---: | :--- | :---: | :---: | :---: |
| **Figure.1** | ECS preparation | Schematic | — | — |
| **Figure.2** | Success probability | *s* | [Figure 2.nb](./Figure%202.nb) | — |
| **Figure.3** | Two‑mode squeezing | *s* | [Figure 3.nb](./Figure%203.nb) | [Figure 3.py](./Figure%203.py) |
| **Figure.4** | Phase‑space maps | *γ*, *β* / *x*, *p* | [Figure 4..nb](./Figure%204..nb) | — |
| **Figure.5(a)** | Hillery–Zubairy *E* | *r* | [Figure 5a.nb](./Figure%205a.nb) | — |
| **Figure.5(b)** | Hillery–Zubairy *E* | *s* | [Figure 5b.nb](./Figure%205b.nb) | — |
| **Figure.5(c)** | Hillery–Zubairy *E* | *s*₁, *s*₂ | [Figure 5c.nb](./Figure%205c.nb) | [Figure 5c.py](./Figure%205c.py) |
| **Figure.5(d)** | Linear entropy | *r* | [Figure 5d.nb](./Figure%205d.nb) | — |
| **Figure.5(e)** | Linear entropy | *s* | [Figure 5e.nb](./Figure%205e.nb) | — |
| **Figure.5(f)** | Linear entropy | *s*₁, *s*₂ | [Figure 5f.nb](./Figure%205f.nb) | [Figure 5f.py](./Figure%205f.py) |
| **Figure.6** | Effective QCRB | *N*<sub>post</sub>, θ₁, θ₂ | [Figure 6.nb](./Figure%206.nb) | [Figure 6.py](./Figure%206.py) |
| **Figure.7** | State fidelity | *s* | [Figure 7.nb](./Figure%207.nb) | — |
| **Figure.8** | Negativity (a and b) | *τ* | [Figure 8.nb](./Figure%208.nb) | [Figure 8.py](./Figure%208.py) |
| **Figure.8(a)** | Negativity (θ₁ ≠ θ₂) | *τ* | [Figure 8.nb](./Figure%208.nb) | [Figure 8a.py](./Figure%208a.py) |
| **Figure.8(b)** | Negativity (θ₁ = θ₂) | *τ* | [Figure 8.nb](./Figure%208.nb) | [Figure 8b.py](./Figure%208b.py) |

- **Figure 3** tracks quadrature and sum squeezing. **Figure 7** compares the post-selected state with the initial state.
- **Figure 4** shows real-axis slices of the joint quasiprobability in (Re γ, Re β) and the single-mode Wigner function in (*x*, *p*).
- **Figure 5** compares the Hillery–Zubairy correlation *E* with linear entropy. Panels (a, d) vary *r* and (b, e) vary the common coupling *s*. Both Mathematica and Python map the independent couplings *s*₁ and *s*₂ in **5(c)** (81 × 81 grid) and **5(f)** (100 × 100 grid).
- **Figure 6** varies the post-selected mean photon number *N*<sub>post</sub> in (a) and the pre-selection angles in (b) and (c).
- **Figure 8** tracks entanglement under local photon loss for **(a)** θ₁ = 0, θ₂ = 4π/5 and **(b)** θ₁ = θ₂ = 4π/5.

## Wolfram Quantum Framework

[Official website](https://www.wolfram.com/quantum-computation-framework/) · [Installation](#installation) · [Second quantization tutorial](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/tutorial/SecondQuantization.html)

The Wolfram Quantum Framework provides tools for symbolic and numerical calculations with quantum states and operators. The Mathematica notebooks for Figures 2, 5 and 7 load its `SecondQuantization` module to describe light in the photon-number basis.

### Installation

In a new Mathematica notebook, evaluate **one** of the following commands with **Shift + Enter**. If the framework is already installed, skip to [Load the framework](#load-the-framework).

**Released version** · [Wolfram Paclet Repository](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/)

```wolfram
PacletInstall["Wolfram/QuantumFramework"]
```

**Development version** · [Wolfram Research on GitHub](https://github.com/WolframResearch/QuantumFramework)

```wolfram
PacletInstall["https://www.wolfr.am/DevWQCF",ForceVersionInstall->True]
```

> [!NOTE]
> [`ForceVersionInstall`](https://reference.wolfram.com/language/ref/PacletInstall.html) allows installation even if the development build is older than the installed version.

### Load the framework

The notebooks for Figures 5(c) and 5(f) load both packages in the first cell. To check the setup in a fresh kernel, evaluate the same two lines.

```wolfram
Needs["Wolfram`QuantumFramework`"]
Needs["Wolfram`QuantumFramework`SecondQuantization`"]
```

### Example from Figure 5

**How can one optical mode reveal entanglement between two?** The notebook for [Figure 5(d)](./Figure%205d.nb) starts with the normalized post-selected state. It uses [`QuantumPartialTrace`](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/ref/QuantumPartialTrace.html) to trace out mode *b*, then computes the linear entropy of mode *a*.

$$
\rho_a = \mathrm{Tr}_b(|\Phi\rangle\langle\Phi|), \qquad
E_{\mathrm{lin}} = 1 - \mathrm{Tr}(\rho_a^2).
$$

Before photon loss, the two modes form a pure state. A positive linear entropy for either mode therefore signals entanglement between them.

## Running the code

- **Mathematica** · For Figures 2, 5 and 7, follow the [installation steps](#installation) above. Open the `.nb` file and choose **Evaluation → Evaluate Notebook** to run all cells in order.
- **Python** · The scripts use NumPy and Matplotlib. Figures 3 and 5 also use QuTiP, while Figures 6 and 8 use SciPy. `Figure 8a.py` selects the macOS plotting backend.
