"""Figure for the evaluation section: held-out prediction, and the gamma_D profile.

Panel A is a Cleveland dot plot rather than bars: log-loss has no meaningful
zero, so a zero-anchored bar would compress the differences that matter. Both
series are measured on the same trials and the same outcome base, so they belong
on one axis; the all-trials and conflict-only numbers do not, and are kept to the
tables.

Panel B plots the drop in log-likelihood from the profile maximum, which is the
quantity the 1.92 cut-off applies to.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = '#257de0', '#f47230'
INK, SUB, GRID = '#191919', '#666666', '#d8d8d8'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'font.size': 8.5,
    'axes.edgecolor': SUB,
    'axes.labelcolor': INK,
    'text.color': INK,
    'xtick.color': SUB,
    'ytick.color': SUB,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
})

# ---- panel A: held-out log-loss, all advised trials -------------------------
models = ['M0\nstatic SDT', 'M1\none-dimensional',
          'M2\nTRACE, $\\gamma_D{=}1$', 'M3\nTRACE']
plain = [0.5071, 0.5017, 0.4604, 0.4590]
plain_sd = [0.0225, 0.0179, 0.0154, 0.0160]
diff = [0.4745, 0.4676, 0.4243, 0.4229]
diff_sd = [0.0329, 0.0274, 0.0086, 0.0090]

# ---- panel B: profile likelihood for gamma_D -------------------------------
# the grid runs to 6.0; the plot stops at 2.5, where the curve is already
# far outside the interval. Table 7 carries every point.
g = np.array([0.001, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5])
drop = np.array([1.27, 0.95, 0.53, 0.05, 0.00, 1.61, 4.18, 8.82, 13.13,
                 20.33, 30.59])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.9),
                               gridspec_kw={'width_ratios': [1.15, 1]})
fig.patch.set_facecolor('white')

y = np.arange(len(models))[::-1]
ax1.set_axisbelow(True)
ax1.xaxis.grid(True, color=GRID, linewidth=0.5)
ax1.yaxis.grid(False)

for yi, v, s in zip(y, plain, plain_sd):
    ax1.errorbar(v, yi, xerr=s, fmt='none', ecolor=BLUE, elinewidth=0.9,
                 capsize=1.8, alpha=0.65, zorder=2)
for yi, v, s in zip(y, diff, diff_sd):
    ax1.errorbar(v, yi, xerr=s, fmt='none', ecolor=ORANGE, elinewidth=0.9,
                 capsize=1.8, alpha=0.65, zorder=2)

ax1.scatter(plain, y, s=34, color=BLUE, marker='o', zorder=4,
            edgecolor='white', linewidth=0.8, label='choice only')
ax1.scatter(diff, y, s=34, color=ORANGE, marker='s', zorder=4,
            edgecolor='white', linewidth=0.8, label='+ trial difficulty')

for yi, v in zip(y, plain):
    ax1.annotate(f'{v:.3f}', (v, yi), textcoords='offset points',
                 xytext=(0, 8.5), ha='center', fontsize=7, color=INK)
for yi, v in zip(y, diff):
    ax1.annotate(f'{v:.3f}', (v, yi), textcoords='offset points',
                 xytext=(0, -14), ha='center', fontsize=7, color=INK)

ax1.set_yticks(y)
ax1.set_yticklabels(models, fontsize=7.6, color=INK)
ax1.set_xlabel('held-out log-loss per trial  (lower is better)')
ax1.set_xlim(0.386, 0.545)
ax1.set_ylim(-0.6, len(models) - 0.4)
ax1.set_title('A   Predicting held-out participants', loc='left',
              fontsize=9, color=INK, pad=8)
for sp in ('top', 'right', 'left'):
    ax1.spines[sp].set_visible(False)
leg = ax1.legend(frameon=False, fontsize=7.4, loc='upper left',
                 handletextpad=0.3, borderpad=0.1, labelspacing=0.35)
for t in leg.get_texts():
    t.set_color(INK)

# panel B
ax2.set_axisbelow(True)
ax2.yaxis.grid(True, color=GRID, linewidth=0.5)
ax2.axhline(1.92, color=SUB, linewidth=0.8, linestyle=(0, (4, 2)), zorder=2)
inside = g[drop <= 1.92]
ax2.axvspan(inside.min(), inside.max(), color=BLUE, alpha=0.08, zorder=1)
ax2.plot(g, drop, color=BLUE, linewidth=1.6, zorder=3)
ax2.scatter(g, drop, s=13, color=BLUE, zorder=4, edgecolor='white',
            linewidth=0.6)

ax2.scatter([1.0], [13.13], s=46, facecolor='white', edgecolor=ORANGE,
            linewidth=1.6, zorder=5)
ax2.annotate('$\\gamma_D=1$, the value P1\nrequires: $p=3\\times10^{-7}$',
             (1.0, 13.13), textcoords='offset points', xytext=(9, -4),
             fontsize=7, color=INK, va='center')
ax2.annotate('95% interval', (inside.min(), 1.92),
             textcoords='offset points', xytext=(2, 3.5), fontsize=7,
             color=SUB)

ax2.set_xscale('log')
ax2.set_xlabel('$\\gamma_D$  (loss-aversion weight)')
ax2.set_ylabel('drop in log-likelihood')
ax2.set_ylim(-2.5, 33)
ax2.set_xlim(0.0007, 3.4)
ax2.set_xticks([0.001, 0.01, 0.1, 1, 2.5])
ax2.set_xticklabels(['0.001', '0.01', '0.1', '1', '2.5'])
ax2.set_title('B   Where the asymmetry parameter sits', loc='left',
              fontsize=9, color=INK, pad=8)
for sp in ('top', 'right'):
    ax2.spines[sp].set_visible(False)

fig.tight_layout(pad=0.6, w_pad=2.2)
fig.savefig('fig_fit.pdf', bbox_inches='tight')
fig.savefig('fig_fit_preview.png', dpi=200, bbox_inches='tight')
print('wrote fig_fit.pdf and fig_fit_preview.png')
