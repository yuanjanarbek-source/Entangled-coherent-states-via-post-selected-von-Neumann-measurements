import numpy as np
import matplotlib.pyplot as plt
from qutip import coherent, destroy, qeye, tensor, expect
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D

# =========================
# Drawing style settings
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
# Parameter Settings
# =========================
mu = np.pi / 2
delta1 = np.pi / 2
delta2 = np.pi / 2
theta1 = 4 *  np.pi / 5
theta2 = 4 *  np.pi / 5
beta = np.pi / 2
r = 1.0

alpha = r * np.exp(1j * mu)
A = np.exp(1j * delta1) * np.tan(theta1 / 2)
B = -1j * np.exp(1j * delta2) * np.tan(theta2 / 2)

N0 = 1 / np.sqrt(2 * (1 + np.exp(-np.abs(alpha) ** 2)))

AA = (1 + A) * (1 + B)
BB = (1 - A) * (1 + B)
CC = (1 + A) * (1 - B)
DD = (1 - A) * (1 - B)

# =========================
# Fock space
# =========================
Ncut = 10

a = tensor(destroy(Ncut), qeye(Ncut))
b = tensor(qeye(Ncut), destroy(Ncut))

# =========================
# two-mode coherent state
# =========================
def coherent_2mode(x, y):
    return tensor(coherent(Ncut, x), coherent(Ncut, y))

def mode_state(s1, s2, mode_index):
    phase_s1_minus = np.exp(-1j * np.imag((s1 * alpha) / 2))
    phase_s1_plus  = np.exp(+1j * np.imag((s1 * alpha) / 2))

    phase_s2_minus = np.exp(-1j * np.imag((s2 * alpha * np.exp(1j * beta)) / 2))
    phase_s2_plus  = np.exp(+1j * np.imag((s2 * alpha * np.exp(1j * beta)) / 2))

    if mode_index == 1:
        return (
            phase_s1_minus * coherent_2mode(alpha + s1 / 2, s2 / 2)
            + phase_s2_minus * coherent_2mode(s1 / 2, s2 / 2 + alpha * np.exp(1j * beta))
        )
    elif mode_index == 2:
        return (
            phase_s1_plus * coherent_2mode(alpha - s1 / 2, s2 / 2)
            + phase_s2_minus * coherent_2mode(-s1 / 2, s2 / 2 + alpha * np.exp(1j * beta))
        )
    elif mode_index == 3:
        return (
            phase_s1_minus * coherent_2mode(alpha + s1 / 2, -s2 / 2)
            + phase_s2_plus * coherent_2mode(s1 / 2, alpha * np.exp(1j * beta) - s2 / 2)
        )
    elif mode_index == 4:
        return (
            phase_s1_plus * coherent_2mode(alpha - s1 / 2, -s2 / 2)
            + phase_s2_plus * coherent_2mode(-s1 / 2, alpha * np.exp(1j * beta) - s2 / 2)
        )
    else:
        raise ValueError("mode_index must be 1, 2, 3, or 4")

def psi_state(s1, s2):
    phi = 0.25 * N0 * (
        AA * mode_state(s1, s2, 1)
        + BB * mode_state(s1, s2, 2)
        + CC * mode_state(s1, s2, 3)
        + DD * mode_state(s1, s2, 4)
    )
    return phi.unit()

# =========================
# operator
# =========================
x1_op = a * b
x2_op = a.dag() * a
x3_op = b.dag() * b

def en_value(s1, s2):
    psi = psi_state(s1, s2)

    xx1 = expect(x1_op, psi)
    xx2 = expect(x2_op, psi)
    xx3 = expect(x3_op, psi)

    EN = xx2 * xx3 - np.abs(xx1) ** 2 
    return np.real_if_close(EN)

# =========================
# Scan the grid
# =========================
s1_vals = np.linspace(0.0, 1.0, 81)
s2_vals = np.linspace(0.0, 1.0, 81)

EN_map = np.zeros((len(s2_vals), len(s1_vals)))

for i, s2 in enumerate(s2_vals):
    for j, s1 in enumerate(s1_vals):
        EN_map[i, j] = en_value(s1, s2)

S1, S2 = np.meshgrid(s1_vals, s2_vals)

# =========================
# Extreme value
# =========================
max_idx = np.unravel_index(np.argmax(EN_map), EN_map.shape)
min_idx = np.unravel_index(np.argmin(EN_map), EN_map.shape)

s1_max, s2_max = S1[max_idx], S2[max_idx]
s1_min, s2_min = S1[min_idx], S2[min_idx]
en_max = EN_map[max_idx]
en_min = EN_map[min_idx]

# =========================
# Fig
# =========================
fig, ax = plt.subplots(figsize=(5417 / 600, 3650 / 600))

cf = ax.contourf(
    S1, S2, EN_map,
    levels=200,
    cmap="rainbow"
)

# EN = 0 
cs = ax.contour(
    S1, S2, EN_map,
    levels=[0.0],
    colors="black",
    linewidths=1.5,
    linestyles="--"
)

ax.clabel(
    cs,
    fmt={0.0: r"$E=0$"},
    fontsize=26
)

# Maximum/Minimum Point
ax.scatter(
    s1_max, s2_max,
    marker="*",
    s=17**2,
    color="red",
    edgecolor="black",
    linewidth=1.5,
    zorder=10,
    clip_on=False
)

ax.scatter(
    s1_min, s2_min,
    marker="o",
    s=11**2,
    color="violet",
    edgecolor="black",
    linewidth=1.5,
    zorder=10,
    clip_on=False
)

# ax
ax.set_xlabel(r"$s_1$", fontsize=28, fontweight="normal")
ax.set_ylabel(r"$s_2$", fontsize=28, fontweight="normal")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

# Scale: Less is more, written as you prefer
#ax.set_xticks([0.0, 0.5,1.0])
#ax.set_yticks([0.0, 0.5,1.0])

ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

ax.tick_params(
    direction="in",
    width=1.4,
    length=5, pad=6,
    top=True,
    right=True
)

# colorbar
cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.05)
cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
cbar.ax.tick_params(direction="in", labelsize=26)

# Fig
legend_elements = [
    Line2D([0], [0],
           marker="*", linestyle="None",
           markerfacecolor="red", markeredgecolor="black",
           markersize=17, markeredgewidth=1.5, label=f"Max: {en_max:.3g}"),

    Line2D([0], [0],
           marker="o", linestyle="None",
           markerfacecolor="violet", markeredgecolor="black",
           markersize=11, markeredgewidth=1.5, label=f"Min: {en_min:.3g}")
]

for spine in ax.spines.values():
    spine.set_linewidth(1.95)

ax.legend(
    handles=legend_elements,
    loc="upper center",
    frameon=True,
    facecolor="white",
    edgecolor="0.7"
)

plt.tight_layout()
plt.savefig("/Users/jana/Desktop/Fig5c_Hillery_Zubairy_ECS_style.png", dpi=600)
plt.show()