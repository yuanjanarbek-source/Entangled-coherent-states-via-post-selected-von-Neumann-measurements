from pathlib import Path

import matplotlib
matplotlib.use('macosx')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.linalg import expm, eigvalsh
from scipy.special import comb, gammaln


# =============== 1. Physical parameters for theta1 = 0 and theta2 = 4π/5 ===============
N = 14                             # Fock cutoff for each optical mode
r = 1.0
mu = np.pi / 2
phi = np.pi / 2
theta1 = 10 * np.pi / 12 * 0
theta2 = 4 * np.pi / 5
delta1 = np.pi / 2
delta2 = np.pi / 2
s_values = (0.0, 0.5, 1.0, 1.5, 2.0)   # Set s1 = s2 = s for each curve.
gamma_a = 0.5                    # Local photon loss rate for optical mode a
gamma_b = 0.5                    # Local photon loss rate for optical mode b
tau_list = np.linspace(0, 5, 101)
y_max = 0.35                     # The largest initial negativity exceeds 0.30 when theta1 = 0.
line_width = 2.0
marker_size = 5.5
output = Path(__file__).resolve().parent / 'Fig8_theta1_0_labeled.png'


# =============== 2. Initial ECS and two independent postselections ===============
def coherent_state(alpha):
    n = np.arange(N)
    return np.exp(-abs(alpha) ** 2 / 2) * alpha ** n * np.exp(-0.5 * gammaln(n + 1))


def displacement(beta):
    a = np.diag(np.sqrt(np.arange(1, N)), 1)
    return expm(beta * a.conj().T - np.conj(beta) * a)


def initial_ecs_vector():
    alpha = r * np.exp(1j * mu)
    vacuum = np.zeros(N, dtype=complex)
    vacuum[0] = 1.0
    state = np.kron(coherent_state(alpha), vacuum) + np.kron(vacuum, coherent_state(alpha * np.exp(1j * phi)))
    return state / np.linalg.norm(state)


# Construct the postselected state from Eq. (6), then use it as the initial state at tau = 0 in Eq. (26).
def prepared_ecs(s1, s2):
    # Weak values of the two auxiliary systems. When theta1 = 0, Aw_x vanishes and Aw_y is nonzero.
    Aw_x = np.exp(1j * delta1) * np.tan(theta1 / 2)
    Aw_y = -1j * np.exp(1j * delta2) * np.tan(theta2 / 2)

    # The exact finite-coupling postselection operators in Eq. (6) use weak values without a weak-coupling approximation.
    Kx = np.cos(theta1 / 2) / 2 * ((1 + Aw_x) * displacement(s1 / 2) + (1 - Aw_x) * displacement(-s1 / 2))
    Ky = np.cos(theta2 / 2) / 2 * ((1 + Aw_y) * displacement(s2 / 2) + (1 - Aw_y) * displacement(-s2 / 2))
    unnormalized = np.kron(Kx, Ky) @ initial_ecs_vector()
    p_success = float(np.vdot(unnormalized, unnormalized).real)
    if p_success <= 1e-14:
        raise ValueError(f'Postselection probability is too small for s1={s1}, s2={s2}')
    return unnormalized / np.sqrt(p_success), p_success


# =============== 3. Exact channel solution of the Lindblad equation for local photon loss, Eq. (26) ===============
# d rho_ab^post(tau) / d tau = (gamma_a / 2) D[a] rho_ab^post(tau) + (gamma_b / 2) D[b] rho_ab^post(tau)
# where D[A] rho = 2 A rho A^dag - A^dag A rho - rho A^dag A
# The amplitude damping parameters are eta_a = exp(-gamma_a tau) and eta_b = exp(-gamma_b tau).
def loss_channel(rho, eta_a, eta_b):
    rho = rho.reshape(N, N, N, N)
    after_a = np.zeros_like(rho)
    for k in range(N):
        n = np.arange(N - k)
        weights = np.sqrt(comb(n + k, k)) * eta_a ** (n / 2) * (1 - eta_a) ** (k / 2)
        after_a[:N - k, :, :N - k, :] += np.einsum('i,j,ibjd->ibjd', weights, weights, rho[k:, :, k:, :])
    after_b = np.zeros_like(rho)
    for k in range(N):
        n = np.arange(N - k)
        weights = np.sqrt(comb(n + k, k)) * eta_b ** (n / 2) * (1 - eta_b) ** (k / 2)
        after_b[:, :N - k, :, :N - k] += np.einsum('i,j,aicj->aicj', weights, weights, after_a[:, k:, :, k:])
    return after_b.reshape(N * N, N * N)


# =============== 4. Entanglement negativity of the two optical modes ===============
def negativity(rho):
    rho_pt = rho.reshape(N, N, N, N).transpose(2, 1, 0, 3)
    eig = eigvalsh(rho_pt.reshape(N * N, N * N), check_finite=False)
    return max(0.0, float((np.abs(eig).sum() - 1) / 2))


# =============== 5. Solve Eq. (26) for five coupling strengths with s1 = s2 ===============
def calculate_curves():
    curves = {}
    for s in s_values:
        phi_post, p_success = prepared_ecs(s, s)
        rho0 = np.outer(phi_post, phi_post.conj())      # Initial state rho_ab^post(0) in Eq. (26)
        values = []
        for tau in tau_list:
            rho_tau = loss_channel(rho0, np.exp(-gamma_a * tau), np.exp(-gamma_b * tau))
            values.append(negativity(rho_tau))
        values = np.asarray(values)
        if not np.isfinite(values).all() or np.any(np.diff(values) > 1e-6):
            raise AssertionError(f'Negativity check failed for s1=s2={s}')
        curves[s] = values
        print(f's1=s2={s:<3},  Ps={p_success:.8f},  Ne(0)={values[0]:.8f},  Ne(5)={values[-1]:.8f}')
    return curves


# =============== 6. Main plot and inset for tau in [0, 0.2] ===============
def draw_figure(curves):
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix'})
    colors = ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00']
    markers = ['o', '^', 'D', 's', 'v']
    linestyles = ['-', (0, (14.8, 6.4)), (0, (4, 6.6)), (0, (25.6, 6.4, 4, 6.4)), '-']

    fig, ax = plt.subplots(figsize=(650 / 72, 438 / 72), dpi=100)
    handles = []
    for s, color, marker, line in zip(s_values, colors, markers, linestyles):
        ax.plot(tau_list, curves[s], color=color, ls=line, lw=line_width, marker=marker, ms=marker_size, markevery=5, markeredgewidth=0)
        handles.append(Line2D([0], [0], color=color, ls=line, lw=line_width, marker=marker, ms=marker_size, markeredgewidth=0))

    ax.set(xlim=(0, 5), ylim=(0, y_max), xlabel=r'$\tau$', ylabel=r'$N_e(\tau)$')
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.xaxis.set_minor_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_minor_locator(MultipleLocator(0.01))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.label.set_size(28)
    ax.yaxis.label.set_size(28)
    ax.tick_params(which='major', direction='in', top=True, right=True, width=1.4, length=10, labelsize=26, pad=8)
    ax.tick_params(which='minor', direction='in', top=True, right=True, width=1, length=5)
    for spine in ax.spines.values():
        spine.set_color('black')
        spine.set_linewidth(1.95)
    ax.legend(handles, [rf'$s_1=s_2={s}$' for s in s_values], loc='center right', bbox_to_anchor=(1.0, 0.36), frameon=False, fontsize=18, handlelength=39 / 18, handletextpad=0.6, labelspacing=0.35)
    ax.text(0.965, 0.95, '(a)', transform=ax.transAxes, ha='right', va='top', fontsize=40, fontfamily='serif')  # Panel label

    tau_min, tau_max_zoom = 0.0, 0.2
    mask = (tau_list >= tau_min) & (tau_list <= tau_max_zoom)
    zoom_y_all = np.concatenate([curves[s][mask] for s in s_values])
    zoom_y_min = zoom_y_all.min()
    zoom_y_max = zoom_y_all.max()
    pad = 0.08 * (zoom_y_max - zoom_y_min if zoom_y_max > zoom_y_min else 1.0)

    axins = inset_axes(ax, width="40%", height="34%", loc='upper center', borderpad=1.2)
    for s, color, marker, line in zip(s_values, colors, markers, linestyles):
        axins.plot(tau_list, curves[s], color=color, ls=line, lw=line_width, marker=marker, ms=marker_size * 0.85, markevery=1, markeredgewidth=0)
    axins.set_xlim(tau_min, tau_max_zoom)
    axins.set_ylim(zoom_y_min - pad, zoom_y_max + pad)
    axins.xaxis.set_major_locator(MultipleLocator(0.1))
    axins.xaxis.set_minor_locator(MultipleLocator(0.05))
    axins.yaxis.set_major_locator(MultipleLocator(0.05))
    axins.yaxis.set_minor_locator(MultipleLocator(0.01))
    axins.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    axins.tick_params(which='major', direction='in', top=True, right=True, width=1.0, length=8, labelsize=26, pad=4)
    axins.tick_params(axis='x', which='major', pad=5)  # Move the inset tick labels closer to the x-axis.
    axins.tick_params(which='minor', direction='in', top=True, right=True, width=0.8, length=4)
    for spine in axins.spines.values():
        spine.set_color('black')
        spine.set_linewidth(1.2)

    # Use the same dotted line style for the zoom box on the left and both connectors.
    corners = [(tau_min, zoom_y_min - pad), (tau_max_zoom, zoom_y_min - pad), (tau_max_zoom, zoom_y_max + pad), (tau_min, zoom_y_max + pad)]
    for start, end in zip(corners, corners[1:] + corners[:1]):
        fig.add_artist(ConnectionPatch(start, end, 'data', 'data', axesA=ax, axesB=ax, color='black', lw=1.0, linestyle=':'))
    for source, target in [((tau_max_zoom, zoom_y_max + pad), (0, 1)), ((tau_max_zoom, zoom_y_min - pad), (0, 0))]:
        fig.add_artist(ConnectionPatch(source, target, 'data', 'axes fraction', axesA=ax, axesB=axins, color='black', lw=1.0, linestyle=':'))

    fig.subplots_adjust(left=0.18, right=0.975, bottom=0.19, top=0.965)
    fig.savefig(output, dpi=600, facecolor='white')
    plt.show()
    plt.close(fig)


# =============== 7. Main program ===============
if __name__ == '__main__':
    draw_figure(calculate_curves())
    print(f'PNG saved to {output}')
