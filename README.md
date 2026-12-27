# Code for Figures 2–8

These notebooks and scripts accompany *Reshaping nonclassical properties and metrological performance of entangled coherent states via post-selected von Neumann measurements*.

**Can greater phase sensitivity compensate for discarded trials?** Figure 2 shows how often post-selection succeeds. The effective bound in Figure 6 weights the quantum Fisher information of the accepted state by that success probability.

## Figure guide

The coherent amplitude is *r*. The couplings vary together (*s*₁ = *s*₂ = *s*) or independently (*s*₁, *s*₂).

| Fig. | Quantity | Scan | Mathematica | Python |
| :---: | :--- | :--- | :---: | :---: |
| **2** | Post-selection probability | Coupling *s* | [Figure 2.nb](./Figure%202.nb) | — |
| **3** | Quadrature and sum squeezing | Coupling *s* | [Figure 3.nb](./Figure%203.nb) | [Figure 3.py](./Figure%203.py) |
| **4** | Phase-space distributions | (Re γ, Re β), (*x*, *p*) | [Figure 4..nb](./Figure%204..nb) | — |
| **5(a)** | Hillery–Zubairy correlation | Amplitude *r* | [Figure 5a.nb](./Figure%205a.nb) | — |
| **5(b)** | Hillery–Zubairy correlation | Coupling *s* | [Figure 5b.nb](./Figure%205b.nb) | — |
| **5(c)** | Hillery–Zubairy correlation | Couplings *s*₁, *s*₂ | — | [Figure 5c.py](./Figure%205c.py) |
| **5(d)** | Linear entropy | Amplitude *r* | [Figure 5d.nb](./Figure%205d.nb) | — |
| **5(e)** | Linear entropy | Coupling *s* | [Figure 5e.nb](./Figure%205e.nb) | — |
| **5(f)** | Linear entropy | Couplings *s*₁, *s*₂ | — | [Figure 5f.py](./Figure%205f.py) |
| **6** | Phase-estimation bound | *N*<sub>post</sub>, θ₁, θ₂ | [Figure 6.nb](./Figure%206.nb) | [Figure 6.py](./Figure%206.py) |
| **7** | Fidelity with the initial state | Coupling *s* | [Figure 7.nb](./Figure%207.nb) | — |
| **8(a)** | Negativity at unequal angles | Time *τ* | [Figure 8.nb](./Figure%208.nb) | [Figure 8a.py](./Figure%208a.py) |
| **8(b)** | Negativity at equal angles | Time *τ* | [Figure 8.nb](./Figure%208.nb) | [Figure 8b.py](./Figure%208b.py) |

- **Figure 4** pairs real-axis slices of the joint quasiprobability with the single-mode Wigner function.
- **Figure 6** shows how the effective quantum Cramér–Rao bound depends on the post-selected mean photon number *N*<sub>post</sub> in (a) and on the pre-selection angles in (b) and (c).
- **Figure 8** tracks entanglement under local photon loss for **(a)** θ₁ = 0, θ₂ = 4π/5 and **(b)** θ₁ = θ₂ = 4π/5.

## Wolfram Quantum Framework

[Official website](https://www.wolfram.com/quantum-computation-framework/) · [Package and installation](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/) · [Second quantization tutorial](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/tutorial/SecondQuantization.html)

The Wolfram Quantum Framework provides tools for symbolic and numerical calculations with quantum states and operators. The Mathematica notebooks for Figures 2, 5 and 7 load its `SecondQuantization` module to describe light in the photon-number basis.

**How can one optical mode reveal entanglement between two?** The notebook for [Figure 5(d)](./Figure%205d.nb) starts with the normalized post-selected state. It uses [`QuantumPartialTrace`](https://resources.wolframcloud.com/PacletRepository/resources/Wolfram/QuantumFramework/ref/QuantumPartialTrace.html) to trace out mode *b*, then computes the linear entropy of mode *a*.

$$
\rho_a = \operatorname{Tr}_b\!\left(|\Phi\rangle\langle\Phi|\right), \qquad
E_{\mathrm{lin}} = 1 - \operatorname{Tr}\!\left(\rho_a^2\right).
$$

Before photon loss, the two modes form a pure state. A positive linear entropy for either mode therefore signals entanglement between them.

## Running the code

- **Mathematica** · For Figures 2, 5 and 7, install the framework once with `PacletInstall["Wolfram/QuantumFramework"]`. Open the `.nb` file and evaluate the cells in order.
- **Python** · The scripts use NumPy and Matplotlib. Figures 3 and 5 also use QuTiP, while Figures 6 and 8 use SciPy. `Figure 8a.py` selects the macOS plotting backend.
