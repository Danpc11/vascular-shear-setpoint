"""
figures_procb.py — Figures 1–4 of the manuscript from the outputs of ensembles.py, replicas.py,
retina_segment.py and retina_bilateral.py, and from the campaign table (summary.tsv).

Usage: python src/figures_procb.py --summary-tsv summary.tsv --out results/figures
"""
import argparse, json, os, pickle, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
from replicas import make_graph, Net, dense, staged, dtilde
from ensembles import load_exponent
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold',
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'legend.fontsize': 6.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.0, 'lines.markersize': 3, 'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.borderaxespad': 0.2,
    'axes.titlelocation': 'left', 'axes.titlepad': 4, 'axes.labelpad': 2.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
CD, CS, CO, CG = '#1b4f72', '#c0392b', '#e67e22', '0.55'
W2 = 7.0    # double-column width (in)
R = 'results'
L_ = lambda f: pickle.load(open(f'{R}/{f}', 'rb'))

def fmt_p(p):
    if p >= 0.001: return f'p = {p:.1g}'
    e = int(np.floor(np.log10(p))); return f'p = {p / 10 ** e:.0f} × 10$^{{{e}}}$'

def letters(fig, pairs, dy=0.012, tol=0.1):
    """Panel letters aligned on a common left edge per column and a common top per row."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); info = []
    for axs, s in pairs:
        axs = axs if isinstance(axs, (list, tuple)) else [axs]
        bb = [inv.transform(a.get_tightbbox(r)) for a in axs]
        info.append([min(b[0, 0] for b in bb), max(max(b[1, 1] for b in bb), max(a.get_position().y1 for a in axs)), s])
    for k in (0, 1):
        for i in info:
            grp = [j for j in info if abs(j[k] - i[k]) < tol]
            v = min(j[k] for j in grp) if k == 0 else max(j[k] for j in grp)
            for j in grp: j[k] = v
    for x, y, s in info: fig.text(x, y + dy, s, fontsize=9, fontweight='bold', ha='left', va='bottom')

def repel(y, gap):
    """Spread label positions so that neighbours are at least gap apart (same units as y)."""
    o = np.argsort(y); y = np.array(y, float); z = y[o].copy()
    for k in range(1, len(z)): z[k] = max(z[k], z[k - 1] + gap)
    z -= (z.mean() - y[o].mean()) * 0.5; y[o] = z; return y

def save(fig, out, name):
    fig.savefig(f'{out}/{name}.pdf', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(f'{out}/{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.03); plt.close(fig)

def draw_tree(ax, P, E, alive, r, hl, scale=2.6):
    idx = np.nonzero(alive)[0]; w = r[idx] / r[idx].max()
    ax.add_collection(LineCollection([P[E[e]] for e in idx], linewidths=0.35 + scale * w, colors=[CS if hl[e] else 'k' for e in idx], capstyle='round'))
    ax.set_xlim(-1.03, 1.03); ax.set_ylim(-1.03, 1.03); ax.set_aspect('equal'); ax.set_anchor('W'); ax.axis('off')
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.4, color='0.75'))

def contingent(S):
    p = np.mean(S, 0); return ((p > 0) & (p < 1)).sum() / (p > 0).sum()

FRAC = {0.25: '1/4', 0.5: '1/2', 0.75: '3/4', 1.0: '1'}

def figure1(out, tsv):
    fig = plt.figure(figsize=(W2, 4.7))
    top = fig.add_gridspec(1, 4, left=0.08, right=0.985, top=0.95, bottom=0.6, wspace=0.62, width_ratios=[1, 1, 1.05, 0.42])
    bot = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.44, bottom=0.02, wspace=0.08, width_ratios=[1, 1, 0.72])
    # a, left: shear target against radius at fixed length
    a1 = fig.add_subplot(top[0]); r = np.logspace(-2, 0, 50)
    for b, ls in ((1, '-'), (0.75, '--'), (0.5, '-.'), (0.25, ':')):
        a1.loglog(r, r ** (b - 1), ls, color='k', lw=1)
        a1.text(0.0085, 0.01 ** (b - 1), f'b = {FRAC[b]}', ha='right', va='center', fontsize=6.5)
    a1.set_xlim(0.0016, 1.25); a1.set_ylim(0.7, 50)
    a1.set_xticks([0.01, 0.1, 1]); a1.set_xlabel(r'radius $r/r_{\max}$'); a1.set_ylabel(r'shear target $\tau_{\mathrm{set}}/\tau_0$')
    # a, right: the penalised cost F decreases during adaptation of a dense plexus
    P, E, L = make_graph(250, 7); net = Net(P, E, L, 0.75); rng = np.random.default_rng(2)
    lr = np.log(0.05) + 0.1 * rng.standard_normal(net.m); alive = np.ones(net.m, bool); al = 0.375; lam = 1 / al; F = []
    for _ in range(5000):
        rr = np.exp(lr); f, _, w, _ = net.solve(rr, alive)
        F.append(np.sum(f[alive] ** 2 / w[alive]) + lam * np.sum(L[alive] ** (3 * 0.75 / 2) * w[alive] ** al))
        dz = np.where(alive, np.abs(f) / rr ** 3 / net.tauset(rr) - 1, 0)
        if np.max(np.abs(dz)) < 1e-5: break
        lr = lr + np.clip(0.2 * dz, -0.02, 0.02); alive &= lr > np.max(lr[alive]) + np.log(1e-3)
    a2 = fig.add_subplot(top[1]); F = np.array(F); a2.semilogy(np.arange(len(F) - 1), F[:-1] - F[-1], color='k', lw=1)
    a2.set_xlabel('iteration'); a2.set_ylabel(r'$F - F_\infty$ (a.u.)'); a2.set_yticks([1e-4, 1e0, 1e4, 1e8])
    # b: excess dissipation of adapted networks over the best tree found (table S1)
    T = pd.read_csv(tsv, sep='\t'); T['E'] = 100 * (T['D_ratio'] - 1)
    G = T[(T.exp == 'growth') & (T.growth_mode == 'peripheral') & (T.stages == 24) & (T.r_seed == 0.05)]
    ax = fig.add_subplot(top[2]); ends = []
    for lab, q, c in (('random radii', T[T.exp == 'starts'], CG), ('dense plexus', T[T.exp == 'dense'], CD),
                      ('staged, no regrowth', G[G.reactivate == False], CO), ('staged + regrowth', G[G.reactivate == True], CS)):
        m = q.groupby(['n_sinks', 'b'])['E'].mean(); e = []
        for N, ls, mk in ((400, '-', 'o'), (700, '--', 's')):
            y = m.loc[N]; ax.plot(y.index, y.values, ls, marker=mk, ms=2.4, lw=0.9, color=c, mfc=c if N == 400 else 'white', mew=0.8); e.append(y.values[-1])
        ends.append((np.exp(np.mean(np.log(e))), lab, c))
    ax.set_yscale('log'); ax.set_ylim(6, 260)
    yl = np.exp(repel(np.log([e[0] for e in ends]), 0.2))
    for y, (_, lab, c) in zip(yl, ends): ax.text(1.06, y, lab, color=c, fontsize=6.5, va='center', ha='left', clip_on=False)
    bs = sorted(T.b.unique()); ax.set_xticks(bs); ax.set_xticklabels([FRAC.get(round(b, 3), '') for b in bs]); ax.set_xlim(0.2, 1.04)
    ax.set_xlabel('maintenance exponent b'); ax.set_ylabel('excess dissipation over best tree (%)')
    ax.legend([Line2D([], [], color='k', ls='-', marker='o', ms=2.4, lw=0.9), Line2D([], [], color='k', ls='--', marker='s', ms=2.4, lw=0.9, mfc='white')],
              ['N = 400', 'N = 700'], loc='upper right', handlelength=2.4, bbox_to_anchor=(1.0, 1.02))
    b_ax = ax
    # c: two rest points of the same rule on one candidate graph
    P, E, L = make_graph(400, 3)
    n1 = Net(P, E, L, 0.75); a1_, l1 = dense(n1, 0.1, np.random.default_rng(5))
    n2 = Net(P, E, L, 0.75); a2_, l2 = staged(n2, 0.1, np.random.default_rng(5))
    d1, d2 = dtilde(n1, a1_, l1), dtilde(n2, a2_, l2)
    c1 = fig.add_subplot(bot[0]); draw_tree(c1, P, E, a1_, np.exp(l1), a1_ & ~a2_); c1.set_title(rf'dense plexus, $\tilde{{D}}$ = {d1 / d2:.2f}', loc='center')
    c2 = fig.add_subplot(bot[1]); draw_tree(c2, P, E, a2_, np.exp(l2), a2_ & ~a1_); c2.set_title(r'staged + regrowth, $\tilde{D}$ = 1', loc='center')
    lx = fig.add_subplot(bot[2]); lx.axis('off')
    lx.legend([Line2D([], [], color='k', lw=2), Line2D([], [], color=CS, lw=2)], ['vessel in both trees', 'vessel absent from\nthe other tree'],
              loc='center left', bbox_to_anchor=(0.0, 0.62), handlelength=1.6, labelspacing=0.9)
    lx.text(0.0, 0.34, 'line width scales with vessel radius', transform=lx.transAxes, fontsize=6.5, va='center')
    letters(fig, [([a1, a2], 'a'), (b_ax, 'b'), ([c1, c2], 'c')])
    save(fig, out, 'Figure1'); return d1 / d2, int((a1_ & ~a2_).sum())

def figure2(out):
    P, E, L = make_graph(400, 3); fig = plt.figure(figsize=(W2, 4.9)); cmap = plt.get_cmap('viridis')
    top = fig.add_gridspec(1, 3, left=0.08, right=0.94, top=0.95, bottom=0.45, wspace=0.04, width_ratios=[1, 1, 0.04])
    bot = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.35, bottom=0.08, wspace=0.42, width_ratios=[1, 1.15, 1.75])
    ta = []
    for j, (fn, tt) in enumerate((('shared_dense_b0.75_eta0.1_N400_d3.pkl', 'dense plexus'), ('shared_staged_b0.75_eta0.1_N400_d3.pkl', 'staged + regrowth'))):
        p = np.mean(L_(fn)['S'], 0); ax = fig.add_subplot(top[j]); idx = np.nonzero(p > 0)[0]; idx = idx[np.argsort(p[idx])]
        ax.add_collection(LineCollection([P[E[e]] for e in idx], linewidths=0.35 + 1.5 * p[idx], colors=cmap(p[idx]), capstyle='round'))
        ax.set_xlim(-1.03, 1.03); ax.set_ylim(-1.03, 1.03); ax.set_aspect('equal'); ax.set_anchor('W'); ax.axis('off'); ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.4, color='0.75'))
        ax.set_title(tt, loc='center'); ta.append(ax)
    cax = fig.add_subplot(top[2]); pos = cax.get_position(); cax.set_position([pos.x0, pos.y0 + 0.2 * pos.height, pos.width, 0.6 * pos.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), cax=cax); cb.set_label('survival probability'); cb.outline.set_linewidth(0.5)
    cb.set_ticks([0, 0.5, 1])
    d = [L_(f'shared_dense_b0.75_eta{e}_N400_d3.pkl') for e in ('0.01', '0.1', '0.3')]; D0 = np.mean(d[1]['D'])
    rng = np.random.default_rng(0)
    def bci(D):
        n = len(D); v = [np.mean(np.array(D)[rng.integers(0, n, n)]) / D0 for _ in range(500)]
        return np.percentile(v, [2.5, 97.5])
    # b: noise amplitude
    bx = fig.add_subplot(bot[0]); eta = [1, 10, 30]; cf = [contingent(x['S']) for x in d]
    bx.plot(eta, cf, 'o-', color=CD, ms=3)
    y = np.array([np.mean(x['D']) / D0 for x in d]); ci = np.array([bci(x['D']) for x in d])
    bx.errorbar(eta, y, [y - ci[:, 0], ci[:, 1] - y], fmt='s--', color=CS, ms=3, capsize=1.5, lw=1)
    bx.text(1, 1.07, 'relative dissipation', color=CS, fontsize=6.5, va='bottom')
    bx.text(3.2, 0.42, 'contingent\nfraction', color=CD, fontsize=6.5, va='center', ha='left')
    bx.set_xscale('log'); bx.set_xticks(eta); bx.set_xticklabels(['1%', '10%', '30%']); bx.minorticks_off(); bx.set_xlim(0.75, 40)
    bx.set_ylim(0, 1.2); bx.set_yticks([0, 0.5, 1]); bx.set_xlabel('initial radius noise'); bx.set_ylabel('fraction or ratio')
    # c: protocols
    cx = fig.add_subplot(bot[1]); pr = [('dense\nplexus', 'dense'), ('staged,\nno regrowth', 'staged_noregrow'), ('staged +\nregrowth', 'staged')]
    dd = [L_(f'shared_{m}_b0.75_eta0.1_N400_d3.pkl') for _, m in pr]; x = np.arange(3)
    yD = np.array([np.mean(q['D']) / D0 for q in dd]); cD = np.array([bci(q['D']) for q in dd]); yS = np.array([contingent(q['S']) for q in dd])
    cx.bar(x - 0.19, yD, 0.36, color=CS, yerr=[yD - cD[:, 0], cD[:, 1] - yD], capsize=1.5, error_kw=dict(lw=0.6, capthick=0.6))
    cx.bar(x + 0.19, yS, 0.36, color=CD)
    cx.text(-0.19, 0.06, 'relative dissipation', rotation=90, color='white', fontsize=6, ha='center', va='bottom')
    cx.text(0.19, 0.06, 'contingent fraction', rotation=90, color='white', fontsize=6, ha='center', va='bottom')
    cx.set_xticks(x); cx.set_xticklabels([a for a, _ in pr]); cx.tick_params(axis='x', length=0); cx.set_ylim(0, 1.2); cx.set_yticks([0, 0.5, 1]); cx.set_xlim(-0.55, 2.55)
    # d: AUC
    dx = fig.add_subplot(bot[2]); its = [0, 10, 25, 50, 100, 200]; fs = [L_(f'fate_b0.75_eta0.1_N400_d{dm}.pkl') for dm in (3, 4, 5)]
    for q, lab, st in (('flow', 'flow', '-'), ('tau', 'shear stress', ':'), ('z', 'shear / target', '--'), ('Dc', 'dissipation / cost', '-.'), ('r', 'radius', '-')):
        yv = [np.nanmean([A[t][q] for f in fs for A in f['A']]) for t in its]
        dx.plot(its, yv, st, marker='o', ms=2.2, lw=0.9, color=CG if q == 'r' else 'k', label=lab)
    dx.set_xlabel('iteration at which the signal is read'); dx.set_ylabel('AUC for final survival'); dx.set_ylim(0.5, 1.0); dx.set_xlim(-6, 206)
    dx.legend(loc='upper left', bbox_to_anchor=(0.0, 1.02), handlelength=2.2, labelspacing=0.25)
    letters(fig, [(ta, 'a'), (bx, 'b'), (cx, 'c'), (dx, 'd')])
    save(fig, out, 'Figure2')

def figure3(out):
    js = json.load(open(f'{R}/ensembles_summary.json'))
    fig = plt.figure(figsize=(W2, 2.45)); gs = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.9, bottom=0.17, wspace=0.55, width_ratios=[1, 1.05, 0.95])
    ax = fig.add_subplot(gs[0]); a_ax = ax
    ax.axvspan(2, 40, color='0.93', zorder=0, lw=0); ax.text(np.sqrt(2 * 40), 1.6, 'fit window', ha='center', va='bottom', fontsize=6.5, color='0.35')
    for mode, c, lab in (('dense', CD, 'dense plexus'), ('staged', CS, 'staged + regrowth')):
        for v in L_(f'indep_{mode}_b0.75_N800_ind.pkl').values():
            xs = np.sort(np.round(v['load'])); ax.loglog(xs, 1 - np.arange(len(xs)) / len(xs), color=c, lw=0.5, alpha=0.45)
        ax.plot([], [], color=c, lw=1, label=lab)
    ax.set_ylim(8e-4, 3); ax.set_xlim(0.8, 900)
    ax.set_xlabel('downstream load (sinks supplied)'); ax.set_ylabel('P(load ≥ x)'); ax.legend(loc='lower left')
    ax = fig.add_subplot(gs[1]); b_ax = ax; bs = [0.5, 0.75, 1.0]; labs = []
    for mode, c, mk in (('dense', CD, 'o'), ('staged', CS, 's')):
        g = np.array([js[f'indep_{mode}_b{b}_N800_ind.pkl']['gamma'] for b in bs]); h = np.array([js[f'indep_{mode}_b{b}_N800_ind.pkl']['hack'] for b in bs])
        ax.errorbar(bs, g[:, 0], g[:, 1], fmt=mk + '-', color=c, ms=3, capsize=1.5, lw=1)
        ax.errorbar(bs, h[:, 0], h[:, 1], fmt=mk + '--', color=c, ms=3, capsize=1.5, lw=1, mfc='white')
        labs += [(g[-1, 0], f'γ, {"dense" if mode == "dense" else "staged"}', c), (h[-1, 0], f'h, {"dense" if mode == "dense" else "staged"}', c)]
    yl = repel([l[0] for l in labs], 0.028)
    for y, (_, t, c) in zip(yl, labs): ax.text(1.05, y, t, color=c, fontsize=6.5, va='center')
    ax.set_xticks(bs); ax.set_xticklabels(['1/2', '3/4', '1']); ax.set_xlim(0.43, 1.25); ax.set_ylim(0.55, 0.97); ax.spines['bottom'].set_bounds(0.5, 1.0)
    ax.set_xlabel('maintenance exponent b'); ax.set_ylabel('exponent (mean ± s.d.)')
    ax = fig.add_subplot(gs[2]); c_ax = ax; x = np.arange(2); rng = np.random.default_rng(3)
    for k, mode in enumerate(('dense', 'staged')):
        for dxo, key, col in ((-0.19, 'shared', '0.35'), (0.19, 'independent', '0.75')):
            v = np.array(js[f'overlap_{mode}'][key + '_pairs'])
            ax.bar(k + dxo, v.mean(), 0.34, color=col, label=(key + (' substrate' if key == 'shared' else ' substrates')) if k == 0 else None)
            ax.scatter(k + dxo + rng.uniform(-0.09, 0.09, len(v)), v, s=3, color='k', lw=0, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(['dense plexus', 'staged +\nregrowth']); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('spatial overlap between replicas'); ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.5, 1]); ax.set_xlim(-0.5, 1.5)
    ax.legend(loc='upper right', bbox_to_anchor=(1.02, 1.04), handlelength=1.0)
    letters(fig, [(a_ax, 'a'), (b_ax, 'b'), (c_ax, 'c')])
    save(fig, out, 'Figure3')

def figure4(out):
    import retina_bilateral as RB
    db, ok = RB.load(f'{R}/eyes.pkl'); rows = L_('overlap.pkl')
    own = {r[0]: r[3] for r in rows if r[2]}
    vals = np.array([own[i] for i in ok]); lo_, hi_ = np.percentile(vals, [40, 60])
    mid = [i for i, v in zip(ok, vals) if lo_ <= v <= hi_]
    pick = max(mid, key=lambda i: len(RB.pts(db[i + 'OD'], False)[0]) + len(RB.pts(db[i + 'OS'], True)[0]))
    A, _ = RB.pts(db[pick + 'OD'], False); B, _ = RB.pts(db[pick + 'OS'], True)
    best = max(np.deg2rad(np.arange(-20, 21, 2)), key=lambda a: np.mean(cKDTree(RB.rot(B, a)).query(A)[0] < RB.TOL)); Br = RB.rot(B, best)
    fig = plt.figure(figsize=(W2, 5.0))
    top = fig.add_gridspec(1, 2, left=0.03, right=0.985, top=0.93, bottom=0.53, wspace=0.18, width_ratios=[0.62, 1])
    bot = fig.add_gridspec(1, 1, left=0.25, right=0.985, top=0.40, bottom=0.08)
    axA = fig.add_subplot(top[0])
    axA.scatter(A[:, 0], -A[:, 1], s=0.12, color='k', lw=0, rasterized=True); axA.scatter(Br[:, 0], -Br[:, 1], s=0.12, color=CS, lw=0, rasterized=True)
    for rr in (1, RB.R1, RB.R2): axA.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.5, color='0.6', ls='-' if rr == 1 else (0, (1, 1.5))))
    axA.set_aspect('equal'); axA.set_xlim(-3.75, 3.75); axA.set_ylim(-3.75, 3.75); axA.axis('off')
    axA.plot([-3.6, -1.6], [-3.75, -3.75], color='k', lw=1, solid_capstyle='butt'); axA.text(-2.6, -3.85, '2 disc radii', ha='center', va='top', fontsize=6.5)
    axA.text(-3.75, 3.95, 'right eye', color='k', fontsize=6.5, va='bottom'); axA.text(-1.45, 3.95, 'left eye, mirrored', color=CS, fontsize=6.5, va='bottom')
    rob = json.load(open(f'{R}/robustness.json')); runs = [L_(f'sens_seed{k}.pkl') for k in (11, 12, 13)]
    okset = set(ok); ceil = rob['ceiling']
    axB = fig.add_subplot(top[1])
    for c, cname in enumerate(('all', 'large', 'thin')):
        own_, oth = {}, {}
        for rr in runs:
            for i, jj, same, res in rr['rows']:
                if i not in okset: continue
                v = res[0.06][c]
                if v != v: continue
                if same: own_[i] = v
                elif jj in okset: oth.setdefault(i, []).append(v)
        ii = [i for i in own_ if len(oth.get(i, [])) >= 3]; o = np.array([own_[i] for i in ii]); m = np.array([np.mean(oth[i]) for i in ii])
        xs = c + np.array([-0.18, 0.18])
        for a_, b_ in zip(m, o): axB.plot(xs, [a_, b_], color='0.82', lw=0.3, zorder=1)
        axB.boxplot([m, o], positions=xs, widths=0.22, showfliers=False, patch_artist=True, zorder=2,
                    medianprops=dict(color='k', lw=0.9), boxprops=dict(facecolor='white', lw=0.7), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
        axB.text(c, 0.585, ('all', 'large', 'thin')[c] + ' vessels', ha='center', fontsize=7)
        axB.text(c, 0.52, f'excess +{np.mean(o - m):.3f}', ha='center', fontsize=6.5); axB.text(c, 0.455, fmt_p(wilcoxon(o - m).pvalue), ha='center', fontsize=6.5)
    axB.axhspan(ceil['lo'], ceil['hi'], color='0.92', zorder=0, lw=0); axB.axhline(ceil['mean'], color='0.4', ls='--', lw=0.7)
    axB.text(2.5, ceil['hi'] + 0.015, 'same eye re-imaged', ha='right', va='bottom', fontsize=6.5, color='0.3')
    axB.set_xticks([c + d for c in range(3) for d in (-0.18, 0.18)]); axB.set_xticklabels(['unrelated', 'same\nperson'] * 3, fontsize=6)
    axB.tick_params(axis='x', length=0)
    axB.set_xlim(-0.5, 2.5); axB.set_ylim(-0.02, 1.0); axB.set_yticks([0, 0.25, 0.5, 0.75, 1]); axB.set_ylabel('identity overlap')
    axC = fig.add_subplot(bot[0])
    idp = rob['identity_percentile']; stp = rob['statistics_percentile']
    stats = ['branch points per area', 'vessel length per area', 'mean calibre', 'vessels crossing 2.5 disc radii', 'vessel area fraction', 'Murray-type capacity']
    items = [('all vessels', idp['all']), ('large vessels', idp['large']), ('thin vessels', idp['thin'])] + [(n, stp[n]) for n in stats]
    ys = np.arange(len(items))[::-1].astype(float); ys[:3] += 0.7
    for k, (y, (lab, s_)) in enumerate(zip(ys, items)):
        col = CS if k < 3 else CD
        axC.plot([s_['lo'], s_['hi']], [y, y], color=col, lw=1.1, solid_capstyle='butt'); axC.plot(s_['percentile'], y, 'o', ms=4, color=col, mfc=col if s_['lo'] > 0.5 else 'white', mew=1)
    axC.axvline(0.5, color='0.4', lw=0.6, ls='--')
    axC.set_yticks(ys); axC.set_yticklabels([lab for lab, _ in items], fontsize=6.5); axC.tick_params(axis='y', length=0)
    axC.set_xlim(0.4, 0.7); axC.set_xticks([0.4, 0.5, 0.6, 0.7]); axC.set_ylim(ys[-1] - 0.7, ys[0] + 0.8); axC.spines['left'].set_visible(False)
    axC.set_xlabel("probability that the other eye is more similar than an unrelated eye (0.5, no individual signal)")
    axC.text(0.7, np.mean(ys[:3]), 'vessel layout', color=CS, fontsize=7, ha='right', va='center', fontweight='bold')
    axC.text(0.7, np.mean(ys[3:]), 'network statistics,\nadjusted', color=CD, fontsize=7, ha='right', va='center', fontweight='bold')
    letters(fig, [(axA, 'a'), (axB, 'b'), (axC, 'c')])
    save(fig, out, 'Figure4'); return pick

def figure_s1(out):
    rob = json.load(open(f'{R}/robustness.json')); T = rob['identity']
    fig = plt.figure(figsize=(W2, 2.3)); gs = fig.add_gridspec(1, 4, left=0.08, right=0.985, top=0.86, bottom=0.2, wspace=0.12, width_ratios=[1, 1, 1, 0.55])
    gs4 = fig.add_gridspec(1, 4, left=0.08, right=0.985, top=0.86, bottom=0.2, wspace=0.55, width_ratios=[1, 1, 1, 0.55])
    cols = {'all': 'k', 'large': CS, 'thin': CD}; qcs = [None, 0.3, 0.5, 0.7]; ql = ['none', '0.3', '0.5', '0.7']; axs = []
    for k, tol in enumerate((0.03, 0.06, 0.12)):
        ax = fig.add_subplot(gs[k], sharey=axs[0] if axs else None); axs.append(ax)
        for cls, col in cols.items():
            rows = [next(t for t in T if t['qc'] == q and t['tol'] == tol and t['cls'] == cls and t['controls'] == 'pooled') for q in qcs]
            x = np.arange(4) + {'all': -0.16, 'large': 0, 'thin': 0.16}[cls]
            ax.errorbar(x, [r['excess'] for r in rows], [[r['excess'] - r['lo'] for r in rows], [r['hi'] - r['excess'] for r in rows]], fmt='o', color=col, ms=2.6, capsize=0, lw=0.8, label=cls)
        ax.axhline(0, color='0.6', lw=0.5); ax.set_xticks(range(4)); ax.set_xticklabels(ql); ax.set_xlim(-0.5, 3.5)
        ax.set_title(f'tolerance {tol} disc radii', loc='center')
        if k == 1: ax.set_xlabel('quality threshold (fraction of median vessel length per area)')
        if k == 0: ax.set_ylabel('excess overlap,\nsame person − unrelated'); ax.legend(loc='upper left', ncol=3, handletextpad=0.1, columnspacing=0.8, handlelength=1.0)
        else: plt.setp(ax.get_yticklabels(), visible=False)
    axs[0].set_ylim(-0.012, 0.042)
    d = [next(t for t in T if t['qc'] == 0.5 and t['tol'] == 0.06 and t['cls'] == 'all' and t['controls'] == f'draw{k}') for k in (1, 2, 3)]
    ins = fig.add_subplot(gs4[3])
    ins.errorbar([1, 2, 3], [x['excess'] for x in d], [[x['excess'] - x['lo'] for x in d], [x['hi'] - x['excess'] for x in d]], fmt='s', color='k', ms=2.6, capsize=0, lw=0.8)
    ins.axhline(0, color='0.6', lw=0.5); ins.set_xticks([1, 2, 3]); ins.set_xlim(0.5, 3.5); ins.set_ylim(-0.012, 0.042); ins.set_xlabel('draw of controls')
    ins.set_title('all vessels', loc='center')
    letters(fig, [(axs, 'a'), (ins, 'b')])
    save(fig, out, 'FigureS1')

def figure_s2(out):
    rob = json.load(open(f'{R}/robustness.json')); c = json.load(open(f'{R}/ceiling20.json'))['values']
    fig = plt.figure(figsize=(5.0, 2.2)); gs = fig.add_gridspec(1, 2, left=0.11, right=0.985, top=0.86, bottom=0.2, wspace=0.55)
    ax = fig.add_subplot(gs[0]); a_ax = ax
    ax.hist(c, bins=np.linspace(0.2, 1, 33), color='0.6', lw=0); ax.axvline(np.mean(c), color='k', ls='--', lw=0.8)
    ax.text(np.mean(c) - 0.01, ax.get_ylim()[1] * 0.98, f"mean {rob['ceiling']['mean']:.2f}\n[{rob['ceiling']['lo']:.2f}, {rob['ceiling']['hi']:.2f}]", ha='right', va='top', fontsize=6.5)
    ax.set_xlabel('overlap of re-imaged eye with original'); ax.set_ylabel('eyes'); ax.set_xlim(0.2, 1); ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax = fig.add_subplot(gs[1]); b_ax = ax; nm = rob['normalized_identity']
    for k, cls in enumerate(('all', 'large', 'thin')):
        v = nm[cls]; ax.errorbar(k, v['mean'], [[v['mean'] - v['lo']], [v['hi'] - v['mean']]], fmt='o', color=CS, capsize=0, ms=3.5, lw=1)
    ax.axhline(0, color='0.6', lw=0.5); ax.set_xticks(range(3)); ax.set_xticklabels(['all', 'large', 'thin']); ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.01, 0.06)
    ax.set_xlabel('vessels'); ax.set_ylabel('shared layout (0, unrelated;\n1, same eye re-imaged)')
    letters(fig, [(a_ax, 'a'), (b_ax, 'b')])
    save(fig, out, 'FigureS2')

def figure_s3(out):
    sc = json.load(open(f'{R}/scaling.json')); Ns = [200, 400, 800, 1600]
    fig = plt.figure(figsize=(W2, 2.35)); gs = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.9, bottom=0.18, wspace=0.5)
    axs = [fig.add_subplot(gs[k]) for k in range(3)]
    for mode, col, mk in (('dense', CD, 'o'), ('staged', CS, 's')):
        g = []
        for N in Ns:
            vals = [load_exponent(v['load'], N) for v in L_(f'indep_{mode}_b0.75_N{N}_ind.pkl').values()]
            g.append((np.mean(vals), np.std(vals)))
        g = np.array(g); h = np.array([sc[f'{mode}_N{N}']['hack'] for N in Ns])
        lab = 'dense plexus' if mode == 'dense' else 'staged + regrowth'
        axs[0].errorbar(Ns, g[:, 0], g[:, 1], fmt=mk + '-', color=col, ms=3, capsize=1.5, lw=1, label=lab)
        axs[1].errorbar(Ns, h[:, 0], h[:, 1], fmt=mk + '-', color=col, ms=3, capsize=1.5, lw=1)
        axs[2].plot(Ns, [100 * sc[f'{mode}_N{N}']['cv_hack'] for N in Ns], mk + '-', color=col, ms=3, lw=1)
        axs[2].plot(Ns, [100 * sc[f'{mode}_N{N}']['cv_D'] for N in Ns], mk + '--', color=col, ms=3, lw=1, mfc='white')
    for ax in axs:
        ax.set_xscale('log'); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xlim(160, 2000)
        ax.set_xlabel('network size N')
    axs[2].set_yscale('log'); axs[2].set_yticks([1, 2, 5, 10]); axs[2].set_yticklabels(['1', '2', '5', '10']); axs[2].set_ylim(0.8, 14)
    axs[2].plot(Ns, 6 * (np.array(Ns) / 200) ** -0.5, ':', color='0.5', lw=0.8)
    axs[0].set_ylabel('load exponent γ (loads 2 to N/20)'); axs[0].legend(loc='upper left', bbox_to_anchor=(0, 1.04)); axs[0].set_ylim(0.55, 1.12)
    axs[1].set_ylabel('Hack exponent h'); axs[2].set_ylabel('coefficient of variation (%)')
    axs[2].legend([Line2D([], [], color='k', marker='o', ms=3, lw=1), Line2D([], [], color='k', ls='--', marker='o', ms=3, lw=1, mfc='white'), Line2D([], [], color='0.5', ls=':', lw=0.8)],
                  ['Hack exponent', r'dissipation $\tilde{D}$', r'$N^{-1/2}$'], loc='upper right', handlelength=2.2, bbox_to_anchor=(1.02, 1.04))
    letters(fig, [(axs[0], 'a'), (axs[1], 'b'), (axs[2], 'c')])
    save(fig, out, 'FigureS3')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--summary-tsv', required=True); ap.add_argument('--out', default=f'{R}/figures')
    ap.add_argument('--only', default='1234S'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if '1' in a.only: print('Figure 1: dense/staged example D ratio %.2f, %d differing edges' % figure1(a.out, a.summary_tsv))
    if '2' in a.only: figure2(a.out); print('Figure 2 done')
    if '3' in a.only: figure3(a.out); print('Figure 3 done')
    if '4' in a.only: print('Figure 4: example individual', figure4(a.out))
    if 'S' in a.only: figure_s1(a.out); figure_s2(a.out); figure_s3(a.out); print('Supplementary figures done')
