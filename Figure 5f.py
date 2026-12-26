import numpy as np
import matplotlib.pyplot as plt
from qutip import coherent, destroy, qeye, tensor, expect, ptrace
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D

# =========================
# Drawing style
# =========================
plt.rcParams.update({
    "axes.labelsize": 28,
    "xtick.labelsize": 26,
    "ytick.labelsize": 26,
    "legend.fontsize": 26,
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.labelweight": "normal",
    "mathtext.fontset": "custom",
    "axes.linewidth": 1.95,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "font.size": 26
})

# =========================
# parameter
# =========================
mu = np.pi / 2
delta1 = np.pi / 2
delta2 = np.pi / 2
theta1 = 4 * np.pi / 5
theta2 = 4 * np.pi / 5
curly_phi = np.pi / 2
r = 1

alpha = r * np.exp(1j * mu)
A = np.exp(1j * delta1) * np.tan(theta1 / 2)
B = -1j * np.exp(1j * delta2) * np.tan(theta2 / 2)

N0 = 1 / np.sqrt(2 * (1 + np.exp(-np.abs(alpha) ** 2)))

AA = (1 + A) * (1 + B)
BB = (1 - A) * (1 + B)
CC = (1 + A) * (1 - B)
DD = (1 - A) * (1 - B)

# =========================
# Fock
# =========================
Ncut = 10

a = tensor(destroy(Ncut), qeye(Ncut))
b = tensor(qeye(Ncut), destroy(Ncut))

# =========================
# state
# =========================
def coherent_2mode(x, y):
    return tensor(coherent(Ncut, x), coherent(Ncut, y))

def mode_state(s1, s2, idx):
    phase_s1_minus = np.exp(-1j * np.imag(s1 * alpha / 2))
    phase_s1_plus  = np.exp(+1j * np.imag(s1 * alpha / 2))

    phase_s2_minus = np.exp(-1j * np.imag(s2 * alpha * np.exp(1j * curly_phi) / 2))
    phase_s2_plus  = np.exp(+1j * np.imag(s2 * alpha * np.exp(1j * curly_phi) / 2))

    if idx == 1:
        return (
            phase_s1_minus * coherent_2mode(alpha + s1/2, s2/2)
            + phase_s2_minus * coherent_2mode(s1/2, s2/2 + alpha*np.exp(1j*curly_phi))
        )
    elif idx == 2:
        return (
            phase_s1_plus * coherent_2mode(alpha - s1/2, s2/2)
            + phase_s2_minus * coherent_2mode(-s1/2, s2/2 + alpha*np.exp(1j*curly_phi))
        )
    elif idx == 3:
        return (
            phase_s1_minus * coherent_2mode(alpha + s1/2, -s2/2)
            + phase_s2_plus * coherent_2mode(s1/2, alpha*np.exp(1j*curly_phi) - s2/2)
        )
    elif idx == 4:
        return (
            phase_s1_plus * coherent_2mode(alpha - s1/2, -s2/2)
            + phase_s2_plus * coherent_2mode(-s1/2, alpha*np.exp(1j*curly_phi) - s2/2)
        )

def psi_state(s1, s2):
    phi = 0.25 * N0 * (
        AA * mode_state(s1, s2, 1)
        + BB * mode_state(s1, s2, 2)
        + CC * mode_state(s1, s2, 3)
        + DD * mode_state(s1, s2, 4)
    )
    return phi.unit()   # Auto-normalization

# =========================
# Linear entropy
# =========================
def linear_entropy(s1, s2):
    psi = psi_state(s1, s2)

    rho = psi.proj()
    rho_A = ptrace(rho, 0)   # Perform a bias trace on the second module

    purity = (rho_A * rho_A).tr()
    Elin = 1 - np.real_if_close(purity)

    return Elin

# =========================
# Scan
# =========================
s1_vals = np.linspace(0.0, 1.0, 100)
s2_vals = np.linspace(0.0, 1.0, 100)

ELIN = np.zeros((len(s2_vals), len(s1_vals)))

for i, s2 in enumerate(s2_vals):
    for j, s1 in enumerate(s1_vals):
        ELIN[i, j] = linear_entropy(s1, s2)

S1, S2 = np.meshgrid(s1_vals, s2_vals)

# =========================
# Extreme value
# =========================
max_idx = np.unravel_index(np.argmax(ELIN), ELIN.shape)
min_idx = np.unravel_index(np.argmin(ELIN), ELIN.shape)

s1_max, s2_max = S1[max_idx], S2[max_idx]
s1_min, s2_min = S1[min_idx], S2[min_idx]
elin_max = ELIN[max_idx]
elin_min = ELIN[min_idx]

# =========================
# Fig
# =========================
fig, ax = plt.subplots(figsize=(5417 / 600, 3650 / 600))

cf = ax.contourf(S1, S2, ELIN, levels=200, cmap="rainbow")

# Elin = 0
cs = ax.contour(S1, S2, ELIN,
                levels=[0.0],
                colors="black",
                linewidths=1.5,
                linestyles="--")

ax.clabel(cs, fmt={0.0: r"$E_L=0$"}, fontsize=26)

# Extreme point
ax.scatter(s1_max, s2_max, marker="*", s=17**2,
           color="red", edgecolor="black", linewidth=1.5, zorder=10,clip_on=False)

ax.scatter(s1_min, s2_min, marker="o", s=11**2,
           color="violet", edgecolor="black", linewidth=1.5, zorder=10,clip_on=False)

# Axis
ax.set_xlabel(r"$s_1$", fontsize=28, fontweight="normal")
ax.set_ylabel(r"$s_2$", fontsize=28, fontweight="normal")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

#ax.set_xticks([0.0, 0.5,1.0,1.5, 2.0])
#ax.set_yticks([0.0, 0.5,1.0,1.5, 2.0])

ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

ax.tick_params(direction="in", width=1.4, length=5, pad=6, top=True, right=True)

# colorbar
cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.05)
cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
cbar.ax.tick_params(direction="in", labelsize=26)

# Legend
legend_elements = [
    Line2D([0],[0], marker="*", linestyle="None",
           markerfacecolor="red", markeredgecolor="black",
           markersize=17, markeredgewidth=1.5, label=f"Max: {elin_max:.3g}"),

    Line2D([0],[0], marker="o", linestyle="None",
           markerfacecolor="violet", markeredgecolor="black",
           markersize=11, markeredgewidth=1.5, label=f"Min: {elin_min:.3g}")
]

for spine in ax.spines.values():
    spine.set_linewidth(1.95)

ax.legend(handles=legend_elements, loc="upper center",
          frameon=True, facecolor="white", edgecolor="0.7")

plt.tight_layout()
plt.savefig("/Users/jana/Desktop/Fig5f_linear_entropy_ECS_style.png", dpi=600)
plt.show()