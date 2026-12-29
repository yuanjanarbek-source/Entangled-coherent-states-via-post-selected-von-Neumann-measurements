from pathlib import Path
import argparse
import time

import numpy as np
import matplotlib.pyplot as plt
from qutip import coherent, destroy, qeye, tensor, expect

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.labelweight": "bold",
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "font.size": 11,
})

def calculate_q1(r, s_values, theta=4 * np.pi / 5):
    mu = np.pi / 2
    delta1 = np.pi / 2
    delta2 = np.pi / 2
    theta1 = theta
    theta2 = theta
    curly_phi = np.pi / 2

    alpha = r * np.exp(1j * mu)
    A = np.exp(1j * delta1) * np.tan(theta1 / 2)
    B = -1j * np.exp(1j * delta2) * np.tan(theta2 / 2)

    N0 = 1 / np.sqrt(2 * (1 + np.exp(-np.abs(alpha) ** 2)))

    AA = (1 + A) * (1 + B)
    BB = (1 - A) * (1 + B)
    CC = (1 + A) * (1 - B)
    DD = (1 - A) * (1 - B)

    # =========================
    # Fock space cutoff
    # =========================
    Ncut = 40

    a = tensor(destroy(Ncut), qeye(Ncut))
    b = tensor(qeye(Ncut), destroy(Ncut))

    # =========================
    # Two-mode coherent state
    # =========================
    def coherent_2mode(x, y):
        return tensor(coherent(Ncut, x), coherent(Ncut, y))

    def mode_state(s1, s2, mode_index):
        phase_s1_minus = np.exp(-1j * np.imag(s1 * alpha / 2))
        phase_s1_plus  = np.exp(+1j * np.imag(s1 * alpha / 2))

        phase_s2_minus = np.exp(-1j * np.imag(s2 * alpha * np.exp(1j * curly_phi) / 2))
        phase_s2_plus  = np.exp(+1j * np.imag(s2 * alpha * np.exp(1j * curly_phi) / 2))

        if mode_index == 1:
            return (
                phase_s1_minus * coherent_2mode(alpha + s1 / 2, s2 / 2)
                + phase_s2_minus * coherent_2mode(s1 / 2, s2 / 2 + alpha * np.exp(1j * curly_phi))
            )
        elif mode_index == 2:
            return (
                phase_s1_plus * coherent_2mode(alpha - s1 / 2, s2 / 2)
                + phase_s2_minus * coherent_2mode(-s1 / 2, s2 / 2 + alpha * np.exp(1j * curly_phi))
            )
        elif mode_index == 3:
            return (
                phase_s1_minus * coherent_2mode(alpha + s1 / 2, -s2 / 2)
                + phase_s2_plus * coherent_2mode(s1 / 2, alpha * np.exp(1j * curly_phi) - s2 / 2)
            )
        elif mode_index == 4:
            return (
                phase_s1_plus * coherent_2mode(alpha - s1 / 2, -s2 / 2)
                + phase_s2_plus * coherent_2mode(-s1 / 2, alpha * np.exp(1j * curly_phi) - s2 / 2)
            )
        else:
            raise ValueError("mode_index must be 1, 2, 3, or 4")

    def psi_state(s1, s2):
        phi = (N0 / 4) * (
            AA * mode_state(s1, s2, 1)
            + BB * mode_state(s1, s2, 2)
            + CC * mode_state(s1, s2, 3)
            + DD * mode_state(s1, s2, 4)
        )
        return phi.unit()

    # =========================
    # Operators
    # =========================
    nOp1 = a.dag() * a
    nOp2 = b.dag() * b
    nOp3 = a * a
    nOp4 = b * b
    nOp5 = a * b
    nOp6 = a.dag() * b
    nOp7 = a
    nOp8 = b

    def qss_value(s1, s2):
        psi = psi_state(s1, s2)

        meanN1 = expect(nOp1, psi)
        meanN2 = expect(nOp2, psi)
        meanN3 = expect(nOp3, psi)
        meanN4 = expect(nOp4, psi)
        meanN5 = expect(nOp5, psi)
        meanN6 = expect(nOp6, psi)
        meanN7 = expect(nOp7, psi)
        meanN8 = expect(nOp8, psi)

        qss = (
            0.25 * (meanN1 + meanN2 + np.real(meanN3) + np.real(meanN4))
            + 0.5 * (np.real(meanN5) + np.real(meanN6))
            - 0.5 * (np.real(meanN7) + np.real(meanN8))**2
        )
        return np.real_if_close(qss)
    return np.array([qss_value(s, s) for s in s_values], dtype=float)


def calculate_q2(r, s_values, theta=4 * np.pi / 5):
    mu = np.pi / 2
    delta1 = np.pi / 2
    delta2 = np.pi / 2
    theta1 = theta
    theta2 = theta
    curly_phi = np.pi / 2

    alpha = r * np.exp(1j * mu)
    A = np.exp(1j * delta1) * np.tan(theta1 / 2)
    B = -1j * np.exp(1j * delta2) * np.tan(theta2 / 2)

    N0 = 1 / np.sqrt(2 * (1 + np.exp(-np.abs(alpha) ** 2)))

    AA = (1 + A) * (1 + B)
    BB = (1 - A) * (1 + B)
    CC = (1 + A) * (1 - B)
    DD = (1 - A) * (1 - B)

    # =========================
    # Fock space cutoff
    # =========================
    Ncut = 40

    a = tensor(destroy(Ncut), qeye(Ncut))
    b = tensor(qeye(Ncut), destroy(Ncut))

    # =========================
    # Two-mode coherent state
    # =========================
    def coherent_2mode(x, y):
        return tensor(coherent(Ncut, x), coherent(Ncut, y))

    def mode_state(s1, s2, mode_index):
        phase_s1_minus = np.exp(-1j * np.imag(s1 * alpha / 2))
        phase_s1_plus  = np.exp(+1j * np.imag(s1 * alpha / 2))

        phase_s2_minus = np.exp(-1j * np.imag(s2 * alpha * np.exp(1j * curly_phi) / 2))
        phase_s2_plus  = np.exp(+1j * np.imag(s2 * alpha * np.exp(1j * curly_phi) / 2))

        if mode_index == 1:
            return (
                phase_s1_minus * coherent_2mode(alpha + s1 / 2, s2 / 2)
                + phase_s2_minus * coherent_2mode(s1 / 2, s2 / 2 + alpha * np.exp(1j * curly_phi))
            )
        elif mode_index == 2:
            return (
                phase_s1_plus * coherent_2mode(alpha - s1 / 2, s2 / 2)
                + phase_s2_minus * coherent_2mode(-s1 / 2, s2 / 2 + alpha * np.exp(1j * curly_phi))
            )
        elif mode_index == 3:
            return (
                phase_s1_minus * coherent_2mode(alpha + s1 / 2, -s2 / 2)
                + phase_s2_plus * coherent_2mode(s1 / 2, alpha * np.exp(1j * curly_phi) - s2 / 2)
            )
        elif mode_index == 4:
            return (
                phase_s1_plus * coherent_2mode(alpha - s1 / 2, -s2 / 2)
                + phase_s2_plus * coherent_2mode(-s1 / 2, alpha * np.exp(1j * curly_phi) - s2 / 2)
            )
        else:
            raise ValueError("mode_index must be 1, 2, 3, or 4")

    def psi_state(s1, s2):
        phi = (N0 / 4) * (
            AA * mode_state(s1, s2, 1)
            + BB * mode_state(s1, s2, 2)
            + CC * mode_state(s1, s2, 3)
            + DD * mode_state(s1, s2, 4)
        )
        return phi.unit()

    # =========================
    # Operators
    # =========================
    nOp1 = a.dag() * a
    nOp2 = b.dag() * b
    nOp3 = a * a
    nOp4 = b * b
    nOp5 = a * b
    nOp6 = a.dag() * b
    nOp7 = a
    nOp8 = b

    def qss_value(s1, s2):
        psi = psi_state(s1, s2)

        meanN1 = expect(nOp1, psi)
        meanN2 = expect(nOp2, psi)
        meanN3 = expect(nOp3, psi)
        meanN4 = expect(nOp4, psi)
        meanN5 = expect(nOp5, psi)
        meanN6 = expect(nOp6, psi)
        meanN7 = expect(nOp7, psi)
        meanN8 = expect(nOp8, psi)

        qss = (
            0.25 * (meanN1 + meanN2 - np.real(meanN3) - np.real(meanN4))
            - 0.5 * np.real(meanN5) + 0.5 * np.real(meanN6)
            - 0.5 * (np.imag(meanN7) + np.imag(meanN8))**2
        )
        return np.real_if_close(qss)
    return np.array([qss_value(s, s) for s in s_values], dtype=float)


def calculate_sum(r, s_values, theta=4 * np.pi / 5):
    Theta = np.pi / 2
    mu = np.pi / 2
    delta1 = np.pi / 2
    delta2 = np.pi / 2
    theta1 = theta
    theta2 = theta
    beta = np.pi / 2

    alpha = r * np.exp(1j * mu)
    A = np.exp(1j * delta1) * np.tan(theta1 / 2)
    B = -1j * np.exp(1j * delta2) * np.tan(theta2 / 2)

    N0 = 1 / np.sqrt(2 * (1 + np.exp(-np.abs(alpha) ** 2)))

    AA = (1 + A) * (1 + B)
    BB = (1 - A) * (1 + B)
    CC = (1 + A) * (1 - B)
    DD = (1 - A) * (1 - B)

    # =========================
    # Fock space cutoff
    # =========================
    Ncut = 40

    a = tensor(destroy(Ncut), qeye(Ncut))
    b = tensor(qeye(Ncut), destroy(Ncut))

    # =========================
    # Two-mode coherent state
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
            raise ValueError("mode_index must be 1–4")

    def psi_state(s1, s2):
        phi = 0.25 * N0 * (
            AA * mode_state(s1, s2, 1)
            + BB * mode_state(s1, s2, 2)
            + CC * mode_state(s1, s2, 3)
            + DD * mode_state(s1, s2, 4)
        )

        norm = np.real_if_close(phi.norm()**2)
        return phi / np.sqrt(norm)

    # =========================
    # Operators
    # =========================
    #nOp1 = a.dag() * a.dag() * a * a
    nOp1 = a * a * b * b
    #nOp2 = a.dag() * b
    nOp2 = a * b
    #nOp3 = a.dag() * a * b.dag() * b
    nOp3 = a.dag() * a * b.dag() * b
    nOp4 = a.dag() * a
    nOp5 = b.dag() * b

    def sq_value(s1, s2):
        psi = psi_state(s1, s2)

        meanN1 = expect(nOp1, psi)
        meanN2 = expect(nOp2, psi)
        meanN3 = expect(nOp3, psi)
        meanN4 = expect(nOp4, psi)
        meanN5 = expect(nOp5, psi)

        sq = 2 * (
            np.real(np.exp(-2j * Theta) * meanN1)
            - 2 * (np.real(np.exp(-1j * Theta) * meanN2))**2
            + meanN3
        ) / (1 + meanN4 + meanN5)

        return np.real_if_close(sq)
    return np.array([sq_value(s, s) for s in s_values], dtype=float)

S_VALUES = np.linspace(0.0, 3.0, 501)
R_FIXED = 1.0  #r=1
THETA_VALUES = (np.pi / 5, 2 * np.pi / 5, 3 * np.pi / 5, 4 * np.pi / 5)
THETA_LABELS = (r"\pi/5", r"2\pi/5", r"3\pi/5", r"4\pi/5")
OUTPUT_PNG = Path(__file__).resolve().with_suffix(".png")


def calculate_panels():
    panels = []
    for calculate in (calculate_q1, calculate_q2, calculate_sum):
        values = np.array([calculate(R_FIXED, S_VALUES, theta) for theta in THETA_VALUES])
        if values.shape != (4, 501) or not np.isfinite(values).all():
            raise ValueError("Expected four finite curves with 501 points per panel")
        panels.append(values)
    return panels


def make_figure(panels):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.875, bottom=0.205,
                        wspace=0.22)
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
    line_styles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "d"]
    ylabels = (r"$Q_1$", r"$Q_2$", r"$SS$")
    for idx, (ax, values) in enumerate(zip(axes, panels)):
        for curve, theta_label, color, line_style, marker in zip(
            values, THETA_LABELS, colors, line_styles, markers
        ):
            ax.plot(S_VALUES, curve, color=color, linestyle=line_style,
                    linewidth=1.8, marker=marker, markersize=4.8,
                    markevery=list(range(50, len(S_VALUES) - 1, 50)),
                    markerfacecolor=color, markeredgecolor=color,
                    markeredgewidth=0.5,
                    label=rf"$\theta_1=\theta_2={theta_label}$")
        ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", zorder=0)
        ax.set_xlabel(r"$s_1=s_2$", fontsize=20, fontname="Times New Roman", labelpad=5)
        ax.set_ylabel(ylabels[idx], fontsize=20, fontname="Times New Roman", labelpad=0)
        ax.set_xlim(0.0, 3.0)
        ax.set_xticks(np.arange(0.0, 3.01, 0.5))
        data_min = min(0.0, float(values.min()))
        data_max = max(0.0, float(values.max()))
        data_span = max(data_max - data_min, 1e-12)
        lower = -0.1 if idx == 1 else data_min - 0.035 * data_span
        ax.set_ylim(lower, data_max + 0.08 * data_span)
        if idx == 0:
            ax.set_yticks(np.arange(0.0, 1.51, 0.5))
        elif idx == 1:
            ax.set_yticks(np.arange(-0.1, 0.31, 0.1))
        else:
            ax.set_yticks(np.arange(0.0, 0.51, 0.1))
        ax.tick_params(direction="in", width=1.2, length=4,
                       top=True, right=True, labelsize=22, pad=1)
        ax.tick_params(axis="x", pad=16)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        ax.legend(loc="upper left", frameon=False, fontsize=15,
                  handlelength=2.6, handletextpad=0.6, labelspacing=0.45,
                  borderaxespad=0.7)
        ax.text(0.6, 0.97, f"({chr(97+idx)})", transform=ax.transAxes,
                ha="center", va="top", fontsize=28, fontweight="normal",
                fontname="Times New Roman")
    return fig, axes


def check_figure(fig, axes, panels):
    assert len(axes) == 3 and len(fig.texts) == 0
    assert axes[1].get_ylim()[0] == -0.1
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight_boxes = [ax.get_tightbbox(renderer) for ax in axes]
    outer_boxes = []
    for i, (ax, curves, box) in enumerate(zip(axes, panels, tight_boxes)):
        assert len(ax.lines) == 5 and len(ax.get_legend().texts) == 4
        for line, curve in zip(ax.lines, curves):
            np.testing.assert_array_equal(line.get_xdata(), S_VALUES)
            np.testing.assert_array_equal(line.get_ydata(), curve)
        assert len(ax.texts) == 1
        title = ax.texts[0].get_window_extent(renderer)
        frame = ax.get_window_extent(renderer)
        assert abs((title.x0 + title.x1)/2 - (frame.x0 + 0.6 * frame.width)) < 0.1
        assert frame.x0 <= title.x0 < title.x1 <= frame.x1
        assert frame.y0 <= title.y0 < title.y1 <= frame.y1
        assert not any(title.overlaps(artist.get_window_extent(renderer))
                       for artist in ax.get_legend().get_texts() + ax.get_legend().get_lines())
        assert box.x0 >= 0 and box.y0 >= 0
        assert box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        xtick_texts = [text for value, text in zip(ax.get_xticks(), ax.get_xticklabels())
                      if xmin <= value <= xmax]
        ytick_texts = [text for value, text in zip(ax.get_yticks(), ax.get_yticklabels())
                      if ymin <= value <= ymax]
        outer_boxes.append([text.get_window_extent(renderer) for text in
                            xtick_texts + ytick_texts + [ax.xaxis.label, ax.yaxis.label]])
        for xtext in xtick_texts:
            for ytext in ytick_texts:
                assert not xtext.get_window_extent(renderer).overlaps(
                    ytext.get_window_extent(renderer)
                ), "Tick labels overlap at an axis corner"
        print(f"Panel {chr(97+i)}: 4 curves, right-shifted title; range "
              f"[{curves.min():.8g}, {curves.max():.8g}]", flush=True)
    for i, (left, right) in enumerate(zip(axes, axes[1:])):
        for box in outer_boxes[i]:
            assert not box.overlaps(right.bbox), "Left-panel text overlaps the next frame"
        for box in outer_boxes[i+1]:
            assert not box.overlaps(left.bbox), "Right-panel text overlaps the preceding frame"
        for left_box in outer_boxes[i]:
            for right_box in outer_boxes[i+1]:
                assert not left_box.overlaps(right_box), "Adjacent-panel text overlaps"
        gap = (right.bbox.x0-left.bbox.x1)/fig.dpi
        assert gap < 0.9596571429, "Panel frames were not moved closer together"
        print(f"Frame-to-frame gap: {gap:.3f} inches", flush=True)


def main(show=True):
    started = time.perf_counter()
    panels = calculate_panels()
    fig, axes = make_figure(panels)
    check_figure(fig, axes, panels)
    fig.savefig(OUTPUT_PNG, dpi=800, facecolor="white")
    print(f"PNG saved to: {OUTPUT_PNG}", flush=True)
    print(f"Completed in {time.perf_counter()-started:.1f} seconds.", flush=True)
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Three angle-scan squeezing panels.")
    parser.add_argument("--no-show", action="store_true",
                        help="Save the PNG without opening a window")
    args = parser.parse_args()
    main(show=not args.no_show)
