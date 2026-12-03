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
sys.path.insert(0, os.path.dirname(__file__))
from replicas import make_graph, Net, dense, staged, dtilde
from ensembles import load_exponent
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
CD, CS, CO = '#1b4f72', '#c0392b', '#e67e22'
R = 'results'
L_ = lambda f: pickle.load(open(f'{R}/{f}', 'rb'))

def tag(ax, s): ax.text(-0.14, 1.05, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')

def save(fig, out, name):
    fig.savefig(f'{out}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{name}.png', dpi=300, bbox_inches='tight'); plt.close(fig)

def draw_tree(ax, P, E, alive, r, hl, scale=3.5):
    idx = np.nonzero(alive)[0]; w = r[idx] / r[idx].max()
    ax.add_collection(LineCollection([P[E[e]] for e in idx], linewidths=0.3 + scale * w, colors=[CS if hl[e] else 'k' for e in idx]))
    ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02); ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.4, color='0.7'))

def contingent(S):
    p = np.mean(S, 0); return ((p > 0) & (p < 1)).sum() / (p > 0).sum()

def figure1(out, tsv):
    fig = plt.figure(figsize=(7.0, 5.3)); gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.55, height_ratios=[1, 1.05])
    # a, left: shear target against radius at fixed length
    ax = fig.add_subplot(gs[0, 0]); r = np.logspace(-2, 0, 50)
    for b, ls in ((1, '-'), (0.75, '--'), (0.5, '-.'), (0.25, ':')):
        ax.loglog(r, r ** (b - 1), ls, color='k', lw=1, label=f'b = {b:g}'.replace('0.75', '3/4').replace('0.5', '1/2').replace('0.25', '1/4'))
    ax.set_xlabel(r'radius $r/r_{\max}$'); ax.set_ylabel(r'shear target $\tau_{\mathrm{set}}/\tau_0$'); ax.legend(frameon=False, fontsize=7); tag(ax, 'a')
    # a, right: the penalised cost F decreases during adaptation of a dense plexus
    P, E, L = make_graph(250, 7); net = Net(P, E, L, 0.75); rng = np.random.default_rng(2)
    lr = np.log(0.05) + 0.1 * rng.standard_normal(net.m); alive = np.ones(net.m, bool); al = 0.375; lam = 1 / al; F = []
    for _ in range(5000):
        rr = np.exp(lr); f, _, w, _ = net.solve(rr, alive)
        F.append(np.sum(f[alive] ** 2 / w[alive]) + lam * np.sum(L[alive] ** (3 * 0.75 / 2) * w[alive] ** al))
        dz = np.where(alive, np.abs(f) / rr ** 3 / net.tauset(rr) - 1, 0)
        if np.max(np.abs(dz)) < 1e-5: break
        lr = lr + np.clip(0.2 * dz, -0.02, 0.02); alive &= lr > np.max(lr[alive]) + np.log(1e-3)
    ax = fig.add_subplot(gs[0, 1]); F = np.array(F); ax.semilogy(np.arange(len(F) - 1), F[:-1] - F[-1], color='k', lw=1)
    ax.set_xlabel('iteration'); ax.set_ylabel(r'$F - F_\infty$ (a.u.)')
    # b: excess dissipation of adapted networks over the best tree found (table S1)
    T = pd.read_csv(tsv, sep='\t'); T['E'] = 100 * (T['D_ratio'] - 1)
    G = T[(T.exp == 'growth') & (T.growth_mode == 'peripheral') & (T.stages == 24) & (T.r_seed == 0.05)]
    ax = fig.add_subplot(gs[0, 2])
    for lab, q, c in (('random radii', T[T.exp == 'starts'], '0.6'), ('dense plexus', T[T.exp == 'dense'], CD),
                      ('staged, no regrowth', G[G.reactivate == False], CO), ('staged + regrowth', G[G.reactivate == True], CS)):
        m = q.groupby(['n_sinks', 'b'])['E'].mean()
        for N, ls, mk in ((400, '-', 'o'), (700, '--', 's')):
            y = m.loc[N]; ax.plot(y.index, y.values, ls, marker=mk, ms=2.5, lw=1, color=c, label=lab if N == 400 else None)
    bs = sorted(T.b.unique()); ax.set_xticks(bs); ax.set_xticklabels(['1/4', '1/2', '\n2/3', '3/4', '1'][:len(bs)])
    ax.set_yscale('log'); ax.set_xlabel('maintenance exponent b'); ax.set_ylabel('excess dissipation (%)'); tag(ax, 'b')
    leg_b = ax.get_legend_handles_labels()
    ax.legend([Line2D([], [], color='k', ls='-', marker='o', ms=2.5, lw=1), Line2D([], [], color='k', ls='--', marker='s', ms=2.5, lw=1)],
              ['N = 400', 'N = 700'], frameon=False, fontsize=6.5, loc='upper right', handlelength=2.4)
    # c: two rest points of the same rule on one candidate graph
    P, E, L = make_graph(400, 3)
    n1 = Net(P, E, L, 0.75); a1, l1 = dense(n1, 0.1, np.random.default_rng(5))
    n2 = Net(P, E, L, 0.75); a2, l2 = staged(n2, 0.1, np.random.default_rng(5))
    d1, d2 = dtilde(n1, a1, l1), dtilde(n2, a2, l2)
    ax = fig.add_subplot(gs[1, 0]); draw_tree(ax, P, E, a1, np.exp(l1), a1 & ~a2); tag(ax, 'c'); ax.set_title(rf'dense plexus ($\tilde{{D}}$ = {d1 / d2:.2f})', fontsize=8)
    ax = fig.add_subplot(gs[1, 1]); draw_tree(ax, P, E, a2, np.exp(l2), a2 & ~a1); ax.set_title(r'staged growth ($\tilde{D}$ = 1)', fontsize=8)
    lx = fig.add_subplot(gs[1, 2]); lx.axis('off')
    lb = lx.legend(*leg_b, frameon=False, fontsize=6.5, loc='upper left', bbox_to_anchor=(0.0, 1.0), title='panel b', title_fontsize=6.5, handlelength=2.4); lb._legend_box.align = 'left'; lx.add_artist(lb)
    lx.legend([Line2D([], [], color='k', lw=2.5), Line2D([], [], color=CS, lw=2.5), Line2D([], [], color='k', lw=0.6), Line2D([], [], color='k', lw=4)],
              ['present in both trees', 'absent from the other tree', 'narrow vessel', 'wide vessel'], frameon=False, fontsize=6.5, loc='lower left', bbox_to_anchor=(0.0, 0.0), title='panel c', title_fontsize=6.5)._legend_box.align = 'left'
    save(fig, out, 'Figure1'); return d1 / d2, int((a1 & ~a2).sum())

def figure2(out):
    P, E, L = make_graph(400, 3); fig = plt.figure(figsize=(7.0, 5.6)); gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.6, height_ratios=[1.25, 1]); cmap = plt.get_cmap('viridis')
    gb = gs[1, :].subgridspec(1, 3, width_ratios=[1, 1.35, 2.1], wspace=0.45)
    for j, (fn, tt) in enumerate((('shared_dense_b0.75_eta0.1_N400_d3.pkl', 'dense plexus'), ('shared_staged_b0.75_eta0.1_N400_d3.pkl', 'staged growth'))):
        p = np.mean(L_(fn)['S'], 0); ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2]); idx = np.nonzero(p > 0)[0]
        ax.add_collection(LineCollection([P[E[e]] for e in idx], linewidths=0.4 + 1.6 * p[idx], colors=cmap(p[idx])))
        ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02); ax.set_aspect('equal'); ax.axis('off'); ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.4, color='0.7'))
        ax.set_title(tt, fontsize=8)
        if j == 0: tag(ax, 'a')
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=fig.axes, fraction=0.02, pad=0.01, location='right'); cb.set_label('survival probability', fontsize=8)
    d = [L_(f'shared_dense_b0.75_eta{e}_N400_d3.pkl') for e in ('0.01', '0.1', '0.3')]; D0 = np.mean(d[1]['D'])
    rng = np.random.default_rng(0)
    def bci(D):
        n = len(D); v = [np.mean(np.array(D)[rng.integers(0, n, n)]) / D0 for _ in range(500)]
        return np.percentile(v, [2.5, 97.5])
    ax = fig.add_subplot(gb[0]); eta = [1, 10, 30]
    ax.plot(eta, [contingent(x['S']) for x in d], 'o-', color=CD, ms=3, lw=1, label='contingent fraction')
    y = np.array([np.mean(x['D']) / D0 for x in d]); ci = np.array([bci(x['D']) for x in d])
    ax.errorbar(eta, y, [y - ci[:, 0], ci[:, 1] - y], fmt='s--', color=CS, ms=3, lw=1, capsize=2, label='relative dissipation')
    ax.set_xscale('log'); ax.set_xticks(eta); ax.set_xticklabels(['1%', '10%', '30%']); ax.set_ylim(0, 1.15); ax.set_xlabel('initial noise'); tag(ax, 'b')
    ax.legend(frameon=False, fontsize=7, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.08))
    ax = fig.add_subplot(gb[1]); pr = [('dense', 'dense'), ('staged,\nno\nregrowth', 'staged_noregrow'), ('staged,\nregrowth', 'staged')]
    dd = [L_(f'shared_{m}_b0.75_eta0.1_N400_d3.pkl') for _, m in pr]; x = np.arange(3)
    yD = np.array([np.mean(q['D']) / D0 for q in dd]); cD = np.array([bci(q['D']) for q in dd]); yS = np.array([contingent(q['S']) for q in dd])
    ax.bar(x - 0.18, yD, 0.36, color=CS, yerr=[yD - cD[:, 0], cD[:, 1] - yD], capsize=2, error_kw=dict(lw=0.8))
    ax.bar(x + 0.18, yS, 0.36, color=CD)
    ax.set_xticks(x); ax.set_xticklabels([a for a, _ in pr], fontsize=6.5, va='top'); ax.set_ylim(0, 1.15); tag(ax, 'c')
    ax = fig.add_subplot(gb[2]); its = [0, 10, 25, 50, 100, 200]; fs = [L_(f'fate_b0.75_eta0.1_N400_d{dm}.pkl') for dm in (3, 4, 5)]
    for q, lab, st in (('flow', 'flow', '-'), ('tau', 'shear', ':'), ('z', 'shear / target', '--'), ('Dc', 'dissipation / cost', '-.'), ('r', 'radius', '-')):
        y = [np.nanmean([A[t][q] for f in fs for A in f['A']]) for t in its]
        ax.plot(its, y, st, marker='o', ms=2.5, lw=1, color='0.6' if q == 'r' else 'k', label=lab)
    ax.set_xlabel('iteration at which the signal is read'); ax.set_ylabel('AUC for final survival'); ax.set_ylim(0.5, 1.01); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc='lower left', bbox_to_anchor=(0.02, 0.12)); tag(ax, 'd')
    save(fig, out, 'Figure2')

def figure3(out):
    js = json.load(open(f'{R}/ensembles_summary.json')); fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.55))
    ax = axs[0]
    for mode, c, lab in (('dense', CD, 'dense plexus'), ('staged', CS, 'staged growth')):
        for v in L_(f'indep_{mode}_b0.75_N800_ind.pkl').values():
            xs = np.sort(np.round(v['load'])); ax.loglog(xs, 1 - np.arange(len(xs)) / len(xs), color=c, lw=0.4, alpha=0.35)
        ax.plot([], [], color=c, lw=1, label=lab)
    ax.axvspan(2, 40, color='0.92', zorder=0)
    ax.set_xlabel('downstream load (sinks supplied)'); ax.set_ylabel('P(load ≥ x)'); ax.legend(frameon=False, loc='lower left'); tag(ax, 'a')
    ax = axs[1]; bs = [0.5, 0.75, 1.0]
    for mode, c, mk in (('dense', CD, 'o'), ('staged', CS, 's')):
        g = np.array([js[f'indep_{mode}_b{b}_N800_ind.pkl']['gamma'] for b in bs]); h = np.array([js[f'indep_{mode}_b{b}_N800_ind.pkl']['hack'] for b in bs])
        ax.errorbar(bs, g[:, 0], g[:, 1], fmt=mk + '-', color=c, ms=3, lw=1, capsize=2)
        ax.errorbar(bs, h[:, 0], h[:, 1], fmt=mk + '--', color=c, ms=3, lw=1, capsize=2, mfc='white')
        ax.text(1.04, g[-1, 0], f'γ, {mode}', color=c, fontsize=7, va='center'); ax.text(1.04, h[-1, 0], f'h, {mode}', color=c, fontsize=7, va='center')
    ax.set_xticks(bs); ax.set_xticklabels(['1/2', '3/4', '1']); ax.set_xlim(0.42, 1.25); ax.set_ylim(0.55, 0.97)
    ax.set_xlabel('maintenance exponent b'); ax.set_ylabel('exponent'); ax.spines['bottom'].set_bounds(0.5, 1.0); tag(ax, 'b')
    ax = axs[2]; x = np.arange(2)
    ax.bar(x - 0.18, [js['overlap_dense']['shared'], js['overlap_staged']['shared']], 0.36, color='0.35', label='shared substrate')
    ax.bar(x + 0.18, [js['overlap_dense']['independent'], js['overlap_staged']['independent']], 0.36, color='0.75', label='independent substrates')
    ax.set_xticks(x); ax.set_xticklabels(['dense plexus', 'staged growth']); ax.set_ylabel('spatial overlap between replicas'); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=7); tag(ax, 'c')
    save(fig, out, 'Figure3')

def figure4(out):
    import retina_bilateral as RB
    db, ok = RB.load(f'{R}/eyes.pkl'); rows = L_('overlap.pkl'); sim = json.load(open(f'{R}/similarity.json'))
    same = np.array([r[2] for r in rows]); pid = np.array([r[0] for r in rows]); own = {r[0]: r[3] for r in rows if r[2]}
    vals = np.array([own[i] for i in ok]); lo_, hi_ = np.percentile(vals, [40, 60])
    mid = [i for i, v in zip(ok, vals) if lo_ <= v <= hi_]
    pick = max(mid, key=lambda i: len(RB.pts(db[i + 'OD'], False)[0]) + len(RB.pts(db[i + 'OS'], True)[0]))
    A, _ = RB.pts(db[pick + 'OD'], False); B, _ = RB.pts(db[pick + 'OS'], True)
    best = max(np.deg2rad(np.arange(-20, 21, 2)), key=lambda a: np.mean(cKDTree(RB.rot(B, a)).query(A)[0] < RB.TOL)); Br = RB.rot(B, best)
    fig = plt.figure(figsize=(7.0, 5.6)); gs = fig.add_gridspec(2, 2, wspace=0.35, hspace=0.45, width_ratios=[1, 1.15], height_ratios=[1, 0.95])
    axA = fig.add_subplot(gs[0, 0])
    axA.scatter(A[:, 0], -A[:, 1], s=0.15, color='k', lw=0, label='right eye'); axA.scatter(Br[:, 0], -Br[:, 1], s=0.15, color=CS, lw=0, label='left eye, mirrored')
    for rr in (1, RB.R1, RB.R2): axA.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.5, color='0.6', ls='-' if rr == 1 else ':'))
    axA.set_aspect('equal'); axA.set_xlim(-3.7, 3.7); axA.set_ylim(-3.7, 3.7); axA.set_xlabel('disc radii'); axA.set_yticks([]); axA.spines['left'].set_visible(False)
    axA.legend(frameon=False, markerscale=20, fontsize=6, loc='upper left', bbox_to_anchor=(0.06, 1.17), ncol=2)
    rob = json.load(open(f'{R}/robustness.json')); runs = [L_(f'sens_seed{k}.pkl') for k in (11, 12, 13)]
    L0 = np.array([db[k]['m']['len'] for k in db]); med = np.median(L0)
    okset = set(ok); ceil = rob['ceiling']
    axB = fig.add_subplot(gs[0, 1]); rng = np.random.default_rng(1)
    for c, cname in enumerate(('all', 'large', 'thin')):
        own, oth = {}, {}
        for rr in runs:
            for i, jj, same, res in rr['rows']:
                if i not in okset: continue
                v = res[0.06][c]
                if v != v: continue
                if same: own[i] = v
                elif jj in okset: oth.setdefault(i, []).append(v)
        ii = [i for i in own if len(oth.get(i, [])) >= 3]; o = np.array([own[i] for i in ii]); m = np.array([np.mean(oth[i]) for i in ii])
        xs = c + np.array([-0.17, 0.17])
        for a_, b_ in zip(m, o): axB.plot(xs, [a_, b_], color='0.85', lw=0.3)
        axB.boxplot([m, o], positions=xs, widths=0.25, showfliers=False, medianprops=dict(color='k'), patch_artist=True, boxprops=dict(facecolor='white'))
        axB.text(c, 0.47, f'+{np.mean(o - m):.3f}', ha='center', fontsize=6.5)
    axB.axhspan(ceil['lo'], ceil['hi'], color='0.9', zorder=0); axB.axhline(ceil['mean'], color='0.4', ls='--', lw=0.8)
    axB.text(2.45, ceil['mean'] + 0.015, 'same eye re-imaged', ha='right', fontsize=6, color='0.3')
    axB.text(-0.45, 0.53, 'mean excess:', fontsize=6)
    axB.set_xticks(range(3)); axB.set_xticklabels(['all', 'large', 'thin']); axB.set_xlim(-0.5, 2.5); axB.set_ylim(0, 1.0)
    axB.set_ylabel('vessel layout overlap')
    axC = fig.add_subplot(gs[1, :])
    idp = rob['identity_percentile']; stp = rob['statistics_percentile']
    stats = ['branch points per area', 'vessel length per area', 'mean calibre', 'vessels crossing 2.5 disc radii', 'vessel area fraction', 'Murray-type capacity']
    items = [('vessel layout, all', idp['all']), ('vessel layout, large', idp['large']), ('vessel layout, thin', idp['thin'])] + [(n, stp[n]) for n in stats]
    ys = np.arange(len(items))[::-1].astype(float); ys[:3] += 0.6
    for y, (lab, s_) in zip(ys, items):
        col = CS if lab.startswith('vessel layout') else CD
        axC.plot([s_['lo'], s_['hi']], [y, y], color=col, lw=1.2); axC.plot(s_['percentile'], y, 'o', ms=4.5, color=col, mfc=col if s_['lo'] > 0.5 else 'white')
    axC.axvline(0.5, color='k', lw=0.6); axC.axvline(1, color='k', lw=0.6, ls='--')
    axC.set_yticks(ys); axC.set_yticklabels([lab for lab, _ in items], fontsize=7); axC.set_xlim(0.4, 1.0); axC.set_ylim(ys[-1] - 0.7, ys[0] + 1.0)
    axC.set_xlabel("probability that a person's other eye is more similar than an unrelated eye\n(0.5 = no individual signal, 1 = always recognized)")
    axC.text(0.99, ys[1], 'vessel layout', ha='right', va='center', fontsize=7, color=CS, fontweight='bold')
    axC.text(0.99, ys[6], 'network statistics\n(adjusted)', ha='right', va='center', fontsize=7, color=CD, fontweight='bold')
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    left = inv.transform(axC.get_tightbbox(r))[0, 0]; right = axC.get_position().x1; pa, pb = axA.get_position(), axB.get_position()
    wa = pa.height * fig.get_figheight() / fig.get_figwidth(); axA.set_position([left, pa.y0, wa, pa.height])
    axB.set_position([left + wa + 0.12, pb.y0, right - (left + wa + 0.12) - 0.085, pb.height]); fig.canvas.draw()
    bl = inv.transform(axB.get_tightbbox(r))[0, 0]; pa, pc = axA.get_position(), axC.get_position()
    fig.text(left, pa.y1 + 0.035, 'a', fontsize=10, fontweight='bold'); fig.text(bl, pa.y1 + 0.035, 'b', fontsize=10, fontweight='bold'); fig.text(left, pc.y1 + 0.02, 'c', fontsize=10, fontweight='bold')
    save(fig, out, 'Figure4'); return pick

def figure_s1(out):
    rob = json.load(open(f'{R}/robustness.json')); T = rob['identity']
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1, 1, 0.6]))
    cols = {'all': 'k', 'large': CS, 'thin': CD}; qcs = [None, 0.3, 0.5, 0.7]; ql = ['none', '0.3', '0.5', '0.7']
    for k, tol in enumerate((0.03, 0.06, 0.12)):
        ax = axs[k]
        for cls, col in cols.items():
            rows = [next(t for t in T if t['qc'] == q and t['tol'] == tol and t['cls'] == cls and t['controls'] == 'pooled') for q in qcs]
            x = np.arange(4) + {'all': -0.12, 'large': 0, 'thin': 0.12}[cls]
            ax.errorbar(x, [r['excess'] for r in rows], [[r['excess'] - r['lo'] for r in rows], [r['hi'] - r['excess'] for r in rows]], fmt='o', color=col, ms=3, capsize=2, lw=0.8, label=cls)
        ax.axhline(0, color='0.5', lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels(ql); ax.set_xlabel('quality threshold')
        ax.set_title(f'tolerance {tol} disc radii', fontsize=7); ax.set_ylim(-0.01, 0.04)
        if k == 0: ax.set_ylabel('excess overlap, own eye − unrelated'); ax.legend(frameon=False, fontsize=6); tag(ax, 'a')
    d = [next(t for t in T if t['qc'] == 0.5 and t['tol'] == 0.06 and t['cls'] == 'all' and t['controls'] == f'draw{k}') for k in (1, 2, 3)]
    ins = axs[3]
    ins.errorbar([1, 2, 3], [x['excess'] for x in d], [[x['excess'] - x['lo'] for x in d], [x['hi'] - x['excess'] for x in d]], fmt='s', color='k', ms=3, capsize=2, lw=0.8)
    ins.axhline(0, color='0.5', lw=0.6); ins.set_xticks([1, 2, 3]); ins.set_xlim(0.5, 3.5); ins.set_ylim(-0.01, 0.04); ins.set_xlabel('control draw')
    ins.set_title('control draws', fontsize=7); tag(ins, 'b')
    save(fig, out, 'FigureS1')

def figure_s2(out):
    rob = json.load(open(f'{R}/robustness.json')); c = json.load(open(f'{R}/ceiling20.json'))['values']
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.3), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]; ax.hist(c, bins=np.linspace(0, 1, 21), color='0.6'); ax.axvline(np.mean(c), color='k', ls='--', lw=0.8)
    ax.set_xlabel('overlap of re-imaged eye with original'); ax.set_ylabel('eyes'); ax.set_title(f"ceiling {rob['ceiling']['mean']:.2f} [{rob['ceiling']['lo']:.2f}, {rob['ceiling']['hi']:.2f}]", fontsize=7); tag(ax, 'a')
    ax = axs[1]; nm = rob['normalized_identity']
    for k, cls in enumerate(('all', 'large', 'thin')):
        v = nm[cls]; ax.errorbar(k, v['mean'], [[v['mean'] - v['lo']], [v['hi'] - v['mean']]], fmt='o', color=CS, capsize=3, ms=4)
    ax.axhline(0, color='0.5', lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels(['all', 'large', 'thin']); ax.set_ylim(-0.01, 0.06)
    ax.set_ylabel('shared layout (0 = unrelated,\n1 = same eye re-imaged)'); tag(ax, 'b')
    save(fig, out, 'FigureS2')

def figure_s3(out):
    sc = json.load(open(f'{R}/scaling.json')); Ns = [200, 400, 800, 1600]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(wspace=0.45))
    for mode, col, mk in (('dense', CD, 'o'), ('staged', CS, 's')):
        g = []; 
        for N in Ns:
            vals = [load_exponent(v['load'], N) for v in L_(f'indep_{mode}_b0.75_N{N}_ind.pkl').values()]
            g.append((np.mean(vals), np.std(vals)))
        g = np.array(g); h = np.array([sc[f'{mode}_N{N}']['hack'] for N in Ns])
        axs[0].errorbar(Ns, g[:, 0], g[:, 1], fmt=mk + '-', color=col, ms=3, capsize=2, lw=1, label=mode)
        axs[1].errorbar(Ns, h[:, 0], h[:, 1], fmt=mk + '-', color=col, ms=3, capsize=2, lw=1, label=mode)
        axs[2].loglog(Ns, [100 * sc[f'{mode}_N{N}']['cv_hack'] for N in Ns], mk + '-', color=col, ms=3, lw=1, label=f'Hack, {mode}')
        axs[2].loglog(Ns, [100 * sc[f'{mode}_N{N}']['cv_D'] for N in Ns], mk + '--', color=col, ms=3, lw=1, mfc='white', label=f'D̃, {mode}')
    for ax in axs:
        ax.set_xscale('log'); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax in axs[:2]: ax.set_xlabel('network size N')
    axs[0].set_ylabel('γ (loads 2 to N/20)'); axs[0].legend(frameon=False, fontsize=6); tag(axs[0], 'a')
    axs[1].set_ylabel('Hack exponent h'); tag(axs[1], 'b')
    axs[2].set_xlabel('network size N'); axs[2].set_ylabel('coefficient of variation (%)'); axs[2].legend(frameon=False, fontsize=5.5); tag(axs[2], 'c')
    axs[2].plot(Ns, 6 * (np.array(Ns) / 200) ** -0.5, ':', color='0.5', lw=0.8)
    save(fig, out, 'FigureS3')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--summary-tsv', required=True); ap.add_argument('--out', default=f'{R}/figures')
    ap.add_argument('--only', default='1234S'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if '1' in a.only: print('Figure 1: dense/staged example D ratio %.2f, %d differing edges' % figure1(a.out, a.summary_tsv))
    if '2' in a.only: figure2(a.out); print('Figure 2 done')
    if '3' in a.only: figure3(a.out); print('Figure 3 done')
    if '4' in a.only: print('Figure 4: example individual', figure4(a.out))
    if 'S' in a.only: figure_s1(a.out); figure_s2(a.out); figure_s3(a.out); print('Supplementary figures done')
