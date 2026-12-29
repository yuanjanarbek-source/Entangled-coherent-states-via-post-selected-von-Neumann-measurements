from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, FuncFormatter
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "axes.linewidth": 2, "xtick.direction": "in", "ytick.direction": "in", "figure.facecolor": "white"})

# α = r exp(iμ) and β = α exp(iφ). The number of input trials is ν. The Fock cutoffs for each panel are listed below.
MU = 1 * np.pi / 2
PHI = 1 * np.pi / 2
DELTA1 = 1 * np.pi / 2
DELTA2 = 1 * np.pi / 2

THETA1 = 1 * np.pi / 9
THETA2 = 5 * np.pi / 9
NU = 1
N_FOCK = 50       # Fock cutoff per mode for panel (a)
N_FOCK_BC = 12    # Cutoff used for panels (b) and (c) in the paper. Set to 50 to check convergence.
N_FIXED = 2.0     # Fix the mean photon number in (b). In (c), impose this value only at the reference angle.
S_C = 0.5
S_VALUES = [0.0, 0.5, 0.85, 1.0]
S_CHECK = S_VALUES[2]

# All three panels use the same postselected state and effective estimation bound.
# For real x, the displacement satisfies D(x)|γ> = exp[-i x Im(γ)] |γ+x>.
class Pointer:
    def __init__(self, dim):
        self.n = np.arange(dim)
        self.sqrt_fact = np.exp(0.5*gammaln(self.n+1))
        self.total = self.n[:, None]+self.n[None, :]

    def coherent(self, z):
        return np.exp(-abs(z)**2/2)*z**self.n/self.sqrt_fact

    def filtered(self, z, s, theta, phase):
        c, w = np.cos(theta/2), phase*np.sin(theta/2)
        x = s/2
        p = np.exp(-1j*x*z.imag)
        return ((c+w)*p*self.coherent(z+x) + (c-w)*p.conjugate()*self.coherent(z-x))/2

    def raw(self, r, s, t1, t2, phi):
        alpha, beta = r*np.exp(1j*MU), r*np.exp(1j*(MU+phi))
        def a(z): return self.filtered(z,s,t1,np.exp(1j*DELTA1))
        def b(z): return self.filtered(z,s,t2,-1j*np.exp(1j*DELTA2))
        return (np.outer(a(alpha),b(0j))+np.outer(a(0j),b(beta)))/np.sqrt(2*(1+np.exp(-r*r)))

    def nbar(self, r, s, t1=THETA1, t2=THETA2):
        psi = self.raw(r,s,t1,t2,PHI)
        prob = abs(psi)**2
        return np.sum(self.total*prob)/np.sum(prob)

    def metrics(self, r, s, t1=THETA1, t2=THETA2, h=1e-5):
        raw = self.raw(r,s,t1,t2,PHI)
        ps = np.vdot(raw,raw).real
        psi = raw/np.sqrt(ps)
        def normalized(phi):
            state = self.raw(r,s,t1,t2,phi)
            return state/np.linalg.norm(state)
        # Take the phase derivative at fixed r, s, and preselection angles.
        dpsi = (normalized(PHI+h)-normalized(PHI-h))/(2*h)
        qfi = 4*(np.vdot(dpsi,dpsi).real-abs(np.vdot(psi,dpsi))**2)
        bound = 1/np.sqrt(NU*ps*qfi) if ps*qfi>0 else np.inf
        return ps, qfi, bound

model_a = Pointer(N_FOCK)
model_bc = Pointer(N_FOCK_BC)
nbar = model_a.nbar

# Fig. 6(a)
def effective_bound(r,s):
    return model_a.metrics(r,s)[2]

# For these parameters, N_post is monotonic on each side of its minimum. Compare the effective bounds when two roots exist.

def solve_r_values(ns,s):
    rmin = minimize_scalar(lambda r: nbar(r,s), bounds=(0,3), method='bounded',
                           options={'xatol':1e-11}).x if s else 0.0
    grid = np.unique([0.0,rmin,3.0])  # The interval up to r = 3 covers N_post = 5.
    values = np.array([nbar(r,s) for r in grid])
    roots = []
    for n in ns:
        intervals = np.where((values[:-1]-n)*(values[1:]-n)<=0)[0]
        found = [brentq(lambda r: nbar(r,s)-n,grid[i],grid[i+1]) for i in intervals]
        if len(found)>1:
            bounds = [effective_bound(r,s) for r in found]
            if s == S_CHECK and n in (0.15,0.25):
                print(f's={s}, N_post={n}, bare ECS={deltaC(n):.8f}')
                for r,q in zip(found,bounds):
                    print(f'  r={r:.9f}, effective bound={q:.9f}')
            roots.append(found[np.argmin(bounds)])
        else:
            roots.append(found[0] if found else np.nan)
    return roots

# For the NOON state |NOON> = (|N,0> + |0,N>)/√2, δφ = 1/(√ν N).
def deltaN(n): return 1/(np.sqrt(NU)*n)

# For the bat state, F = N(N/2+1) and δφ = 1/√[ν N(N/2+1)]. Use analytic continuation for noninteger N.
def deltaB(n): return 1/np.sqrt(NU*n*(n/2+1))

# For the bare ECS, N = r²/(1+exp(-r²)), F = 4𝒩²r²[1+(1-𝒩²)r²], and δφ = 1/√(νF).
def deltaC(n):
    r = brentq(lambda a: a*a/(1+np.exp(-a*a))-n,0,np.sqrt(2*n+2))
    norm2 = 1/(2*(1+np.exp(-r*r)))
    return 1/np.sqrt(NU*4*norm2*r*r*(1+(1-norm2)*r*r))

# The effective QCRB is δφ_eff = 1/√(ν Ps F_post). Record N_post, Ps, F_post, r, N_in, and the ratio to the bare ECS bound.
def generate_data(s):
    rows = []
    ns = np.r_[np.arange(2,200)/200, np.linspace(1,5,121)]
    for n,r in zip(ns,solve_r_values(ns,s)):
        if np.isfinite(r):
            Ps,F,q = model_a.metrics(r,s)
            rows.append([n,q,Ps,F,r,r*r/(1+np.exp(-r*r)),q/deltaC(n)])
        else: rows.append([n]+[np.nan]*6)
    return np.array(rows)

# Find each crossing by solving for a zero of the difference between the curves within the grid interval.
def crossings(d,s):
    def gap(r):
        return effective_bound(r,s)-deltaC(nbar(r,s))
    idx = np.flatnonzero((d[:-1,6]-1)*(d[1:,6]-1)<0)
    return [nbar(brentq(gap,d[i,4],d[i+1,4]),s) for i in idx]

def marker_indices(x):
    return np.unique(np.searchsorted(x,np.arange(x[0],x[-1],0.27))).tolist()


def draw_a(ax):
    data = [generate_data(s) for s in S_VALUES]
    cross = crossings(data[2],S_CHECK)
    for x in cross:
        print(f's={S_CHECK}, crossing N_post={x:.9f}, bound={deltaC(x):.9f}')
    colors = [(0.9,0.2,0.2),(0.2,0.4,0.9),(0.1,0.7,0.3),(1,0.5,0)]
    lines = [(0,(4,3)),':','--','-.']
    for s,d,color,line,marker in zip(S_VALUES,data,colors,lines,['^','D','s','o']):
        ok = np.isfinite(d[:,1])
        s_label = f'{s:.2f}'.removesuffix('0')
        ax.plot(d[ok,0],d[ok,1],color=color,ls=line,lw=2,marker=marker,ms=6,mfc='white',mew=1.3,
                markevery=marker_indices(d[ok,0]),label=fr'$s_1=s_2={s_label}$')

    n = np.unique(np.r_[np.linspace(0.01,5,400),data[0][:,0],cross])
    ax.plot(n,deltaN(n),color='black',lw=2,label='NOON')
    ax.plot(n,deltaB(n),color=(0.6,0.1,0.6),ls='--',lw=2,label='bat')
    ax.plot(n,[deltaC(x) for x in n],color=(0.1,0.45,0.55),ls='-.',lw=2,label='ECS')
    ax.set(xlim=(0,5),ylim=(0,1.8),xlabel=r'$N_{\mathrm{post}}$',ylabel=r'$\delta\varphi_{\mathrm{eff}}$')
    ax.set_box_aspect(0.618)
    ax.xaxis.set_major_locator(MultipleLocator(1)); ax.xaxis.set_minor_locator(MultipleLocator(0.25))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    ax.yaxis.set_major_locator(MultipleLocator(0.4)); ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: '' if abs(y) < 1e-12 else f'{y:.1f}'))
    ax.tick_params(which='minor',direction='in',top=True,right=True,width=1.2,length=4)
    ax.legend(loc='upper right',frameon=False,fontsize=22,ncol=1,labelspacing=0.25,handlelength=1.0,markerscale=1.4)
    ax.grid(False)

    # Allow space for labels in the lower left of the inset while keeping the axis limits fixed.
    axins = ax.inset_axes([0.28, 0.543, 0.365, 0.427])
    inset_fontsize = 18
    for s,d,color,line,marker in zip(S_VALUES,data,colors,lines,['^','D','s','o']):
        ok = np.isfinite(d[:,1])
        axins.plot(d[ok,0],d[ok,1],color=color,ls=line,lw=1.5,marker=marker,ms=4,mfc='white',mew=0.9,
                   markevery=marker_indices(d[ok,0]))
    axins.plot(n,deltaN(n),color='black',lw=1.5)
    axins.plot(n,deltaB(n),color=(0.6,0.1,0.6),ls='--',lw=1.5)
    axins.plot(n,[deltaC(x) for x in n],color=(0.1,0.45,0.55),ls='-.',lw=1.5)
    # Use the computed roots for the black dots and arrows. Round only the labels to four decimal places.
    y_cross = [deltaC(x) for x in cross]
    axins.scatter(cross, y_cross, s=17, color='black', zorder=5)
    if len(cross) == 2:
        # Left-align both labels. Start the first arrow above its label and the second to the right of its label.
        labels = [(0.86, (0.24, 1.0), -0.08), (0.635, (1.0, 0.5), 0.06)]
        for x, y, (text_y, anchor, bend) in zip(cross, y_cross, labels):
            axins.annotate(
                f'{x:.4f}', xy=(x, y), xytext=(0.045, text_y),
                ha='left', va='center', fontsize=inset_fontsize, color='black',
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.15,
                                mutation_scale=12, relpos=anchor, shrinkA=0, shrinkB=3.6,
                                connectionstyle=f'arc3,rad={bend}'),
                zorder=4,
            )
    axins.set(xlim=(0,1),ylim=(0.5,1.8))
    axins.xaxis.set_major_locator(MultipleLocator(0.5)); axins.xaxis.set_minor_locator(MultipleLocator(0.25))
    axins.yaxis.set_major_locator(MultipleLocator(0.5)); axins.yaxis.set_minor_locator(MultipleLocator(0.25))
    axins.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    axins.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    axins.tick_params(which='major',direction='in',top=True,right=True,width=1.2,length=5,labelsize=inset_fontsize)
    axins.tick_params(axis='x',pad=8)
    for value,label in zip(axins.get_xticks(),axins.get_xticklabels()):
        if value in (0.0,1.0): label.set_ha('left' if value == 0.0 else 'right')
    axins.tick_params(which='minor',direction='in',top=True,right=True,width=0.8,length=3)
    for edge in axins.spines.values(): edge.set_color('black'); edge.set_linewidth(1.2)
    axins.grid(False)
    _, upper_link, lower_link = mark_inset(ax,axins,loc1=2,loc2=3,fc='none',ec='0.45',lw=1,alpha=0.6)
    upper_link.loc1, upper_link.loc2, lower_link.loc2 = 1, 1, 4
    return np.asarray(data)


# In Fig. 6(b), solve for r at each angle so that N_post = 2.
def r_from_nbar(s,t1,t2):
    return brentq(lambda r: model_bc.nbar(r,s,t1,t2)-N_FIXED,0,2.5)

def angle_scan(s,theta_values):
    rows = []
    for t in theta_values:
        r = r_from_nbar(s,t,t)
        ps,_,q = model_bc.metrics(r,s,t,t)
        rows.append([t,r,ps,q])
    return np.asarray(rows)

def draw_b(ax):
    theta_values = np.linspace(np.pi/9,8*np.pi/9,60)
    data = [angle_scan(s,theta_values) for s in S_VALUES]
    colors = [(0.9,0.2,0.2),(0.2,0.4,0.9),(0.1,0.7,0.3),(1,0.5,0)]
    lines = [(0,(4,3)),':','--','-.']
    for s,d,color,line,marker in zip(S_VALUES,data,colors,lines,['^','D','s','o']):
        ok = np.isfinite(d[:,3])
        s_label = f'{s:.2f}'.removesuffix('0')
        ax.plot(d[ok,0],d[ok,3],color=color,ls=line,lw=2,marker=marker,ms=6,mfc='white',mew=1.3,
                markevery=6,label=fr'$s_1=s_2={s_label}$')
    ax.set(xlim=(np.pi/9,8*np.pi/9),ylim=(0,7.2),xlabel=r'$\theta_1=\theta_2$',ylabel=r'$\delta\varphi_{\mathrm{eff}}$')
    ax.set_box_aspect(0.618)
    ax.set_xticks(np.arange(1,9)*np.pi/9,[fr'${i if i>1 else ""}\pi/9$' for i in range(1,9)])
    ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:'' if abs(y)<1e-12 else f'{y:g}'))
    ax.tick_params(which='minor',direction='in',top=True,right=True,width=1.2,length=4)
    ax.legend(loc='upper left',frameon=False,fontsize=22,ncol=1,labelspacing=0.25,handlelength=2.5,markerscale=1.4)
    ax.grid(False)
    return np.asarray(data)


# In Fig. 6(c), solve for r once at the reference angle and hold it fixed throughout the 2D scan.
def pi9(x,_):
    k = round(9*x/np.pi)
    return fr'${k if k!=1 else ""}\pi/9$'

def draw_c(ax, cax):
    th = np.linspace(np.pi/9,8*np.pi/9,30)
    TH1, TH2 = np.meshgrid(th,th)
    Z = np.full_like(TH1,np.nan,dtype=float)
    r_fix = r_from_nbar(S_C,np.pi/2,np.pi/2)
    for i in range(TH1.shape[0]):
        for j in range(TH1.shape[1]):
            Z[i,j] = model_bc.metrics(r_fix,S_C,TH1[i,j],TH2[i,j])[2]/S_C
    imax, imin = np.unravel_index(np.nanargmax(Z),Z.shape), np.unravel_index(np.nanargmin(Z),Z.shape)
    t1M,t2M,zM,t1m,t2m,zm = TH1[imax],TH2[imax],Z[imax],TH1[imin],TH2[imin],Z[imin]
    ax.set_rasterization_zorder(0)  # Prevent white seams between adjacent filled contours in the PDF.
    cf = ax.contourf(TH1,TH2,Z,levels=200,cmap='rainbow',zorder=-1)
    ax.scatter(t1M,t2M,marker='*',s=360,facecolor='red',edgecolor='black',linewidth=1.5,zorder=5,clip_on=False)
    ax.scatter(t1m,t2m,marker='o',s=150,facecolor='violet',edgecolor='black',linewidth=1.5,zorder=5,clip_on=False)
    ax.set(xlabel=r'$\theta_1$',ylabel=r'$\theta_2$',xlim=(np.pi/9,8*np.pi/9),ylim=(np.pi/9,8*np.pi/9))
    ax.xaxis.set_major_locator(MultipleLocator(np.pi/9)); ax.yaxis.set_major_locator(MultipleLocator(np.pi/9))
    ax.xaxis.set_major_formatter(FuncFormatter(pi9)); ax.yaxis.set_major_formatter(FuncFormatter(pi9))
    cbar = ax.figure.colorbar(cf,cax=cax)
    cbar.ax.tick_params(labelsize=28,direction='in',width=1.8,length=5)
    cbar.outline.set_linewidth(2)
    cbar.set_label(r'$\delta\varphi_{\mathrm{eff}}/(s_1=s_2)$',fontsize=30)
    lg = [Line2D([0],[0],marker='*',linestyle='None',markerfacecolor='red',markeredgecolor='black',markersize=18,label=fr'Max: {zM:.3f}'),
          Line2D([0],[0],marker='o',linestyle='None',markerfacecolor='violet',markeredgecolor='black',markersize=12,label=fr'Min: {zm:.3f}')]
    ax.legend(handles=lg,loc='upper center',frameon=True,facecolor='white',edgecolor='0.7',fontsize=22)
    return Z


def make_figure():
    fig_width = 27.91
    fig = plt.figure(figsize=(fig_width,6.5),facecolor='white')
    # Use equal panel dimensions and reserve space for the colorbar to keep the frames and labels aligned.
    bottom, height = 1.25/6.5, 7.4*0.618/6.5
    axes = [fig.add_axes([left/fig_width,bottom,7.4/fig_width,height]) for left in (1.14,9.40,18.38)]
    cax = fig.add_axes([26.08/fig_width,bottom,0.30/fig_width,height])
    data = (draw_a(axes[0]),draw_b(axes[1]),draw_c(axes[2],cax))
    for ax,label in zip(axes,('(a)','(b)','(c)')):
        ax.xaxis.label.set_size(30); ax.yaxis.label.set_size(30)
        ax.tick_params(which='major',direction='in',top=True,right=True,width=2,length=7,labelsize=28)
        ax.tick_params(axis='x',pad=18)
        for edge in ax.spines.values(): edge.set_color('black'); edge.set_linewidth(2)
        x, align = (0.965,'right') if label == '(c)' else (0.035,'left')
        ax.text(x,0.12,label,transform=ax.transAxes,ha=align,va='bottom',fontsize=54,
                fontfamily='serif',fontweight='normal',color='black',zorder=10)
    return fig, axes, data


if __name__ == '__main__':
    fig, axes, data = make_figure()
    output = Path(__file__).resolve().with_suffix('.png')
    fig.savefig(output,dpi=300,facecolor='white')
    fig.savefig(output.with_suffix('.pdf'),dpi=300,facecolor='white')
    print(f'Fig. 6(c) min={data[2].min():.6f}, max={data[2].max():.6f}')
    if plt.get_backend().lower() != 'agg': plt.show()
