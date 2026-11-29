# Finite-temperature minimax grids

`fcdmft.gw.minimax.finite_temperature` provides the production IA1
imaginary-time, IA1 bosonic-frequency, and fermionic F-frequency grids from
Kaltak and Kresse, Phys. Rev. B 101, 205145 (2020).

Grid generation is pure Python and uses arbitrary-precision `mpmath`.  Loading
a generated JSON cache, converting it to `float64`, and building transforms
only require NumPy.

The nonlinear solve uses deterministic order and cutoff continuation.
Alternant locations are continued in `log1p(x)`, which preserves low-energy
lobes while resolving a cutoff spanning many decades.  A high-order time grid
is opened directly from the certified preceding order: an error-scaled node
split preserves the old quadrature, two new residual references start at
near-zero amplitude, and an arbitrary-precision stationary homotopy grows
only those two lobes to full equioscillation.  An intermediate stage may
retain its last admissible iterate after a measurable residual reduction,
or advance an iterate already below the public absolute tolerance when the
stricter branch-tracking equations are locally singular,
and its nonlinear tolerance defaults to one percent of the active residual
scale so that a sub-tolerance bifurcation is not over-solved before the next
homotopy step.  The internal multiplier is configurable and may exceed one
for recovery work, but the resulting stage tolerance remains capped by the
requested public solver tolerance.  The full-amplitude profile may reach Remez
only after an independent
extrema search finds every expected alternating lobe.  An incomplete first
jump to full amplitude is backtracked along the same homotopy coordinate
instead of being accepted merely because its stationary merit decreased.
For cluster recovery experiments,
`FCDMFT_MINIMAX_PROFILE_OVERSHOOT=1` additionally tests a bounded sequence of
temporary amplitudes above one when a unit-profile solve remains on an
embedded lower-order branch.  Ordinary Remez iteration is entered only if an
independent extrema search observes the complete topology; the target
objective and final certificate are unchanged.
For a derivative-balanced bosonic seed that already admits the cheaper
boundary-sign homotopy,
`FCDMFT_MINIMAX_EXHAUSTIVE_BOSONIC_BIFURCATION=1` also runs the deterministic
node/weight perturbation search before falling back to that homotopy.  This
diagnostic recovery path does not relax the final alternation or error audit.
Its one-dimensional continuation amplitudes can be extended for an unusually
flat bifurcation with the strictly increasing comma-separated
`FCDMFT_MINIMAX_BOSONIC_BIFURCATION_SCALES` setting.
Final equioscillation
and certification remain strict.  Whole-grid logit/log-weight
extrapolation remains a deterministic fallback, but is not relied on at the
short-cutoff, sub-double-precision order bifurcation.  Bosonic poles use
log-pole/log-weight order continuation.  When the derivative-balanced
Stieltjes seed is one lobe short, linearized node/weight perturbations open
the collapsed lobe.  A complementary zero-frequency-weight reflection opens
the branch on which the missing extremum is born at the origin; a
near-complete perturbation and its actual extrema are retained for joint
stationary recovery rather than discarded.  Because the residual is affine
in the zero-node weight, the two possible alternating orientations are also
screened by an exact one-dimensional inequality intersection.  If the seed
instead has the boundary pattern `--+-...`, a signed internal amplitude
profile first fits that topology and then moves only the origin scale through
zero to the ordinary all-positive alternation profile.  Signed scales are
strictly an internal continuation device: every final weight is positive and
the usual unsigned alternation certificate remains mandatory.  Intermediate
signed-profile stages use a tolerance relative to the residual scale so that
branch tracking does not spend final-certification effort on each waypoint;
positive poles and weights are stepped in logarithmic coordinates, and the
full positive profile still uses the requested solver tolerance.  The
nonconflicting-lobe growth factor and increment are configurable for
high-order continuation recovery; regardless of those waypoint sizes, the
terminal profile is exactly one at every reference.  Intermediate stages
may also use a separately bounded Newton-iteration count, while the terminal
profile retains the full stationary iteration allowance.  A failed first
jump to that unit profile is backtracked unless an extrema audit already sees
the complete alternant; a merely improving but topology-incomplete iterate
cannot discard the remaining continuation coordinate.  If a smaller
signed-profile step itself reduces the coupled profile merit while its
stationary solve is locally singular, that admissible step is retained instead
of being backtracked to zero progress.  Once the full profile owns every
alternating extremum, ordinary Remez may finish its amplitude balance even if
the stationary bootstrap itself has stalled; no incomplete topology is handed
off as a solution.  If a bounded set of full-profile stationary retries still
lacks one extremum, the ordinary exchange starts from the last admissible
signed-profile iterate rather than discarding the continuation and returning
to its pre-bifurcation seed; the independent full-alternant certificate is
still mandatory.  The same signed-profile continuation is applied at the opposite
boundary during cutoff contraction: if the shortened interval removes a pair
of final stationary extrema, the small set of sign-conflicting near-end
reference amplitudes is carried from its inherited negative scales through
zero to the positive equioscillation profile.  This keeps every certified
interior lobe on the active branch instead of forcing an increasingly small
sequence of pre-bifurcation cutoff steps.  Time-grid contraction uses the
same mechanism, but first leaves every inherited reference already inside the
new interval unchanged and compresses only the removed tail references into
the remaining endpoint lobe.  The accurately converged interior geometry is
therefore not distorted by a whole-interval rescaling.
F-frequency continuation recovers the rational interpolation geometry from
the zeros bracketed by a certified lower-order alternant.  It then balances
only the newly requested order, avoiding a repeated bootstrap from low order.
At the high-order frontier, a joint stationary-point bootstrap relaxes the
predicted extrema with the nodes and weights before the ordinary Remez
exchange.  The same system accelerates nearby cutoff continuations once a
complete time-grid alternant is available.  Order resampling and
extrapolation remain in `mpmath`; the predictions are still only seeds.
Every returned grid is subsequently converged and independently audited with
arbitrary-precision `mpmath`.

Generation starts at 80 decimal digits.  If a complete alternant or its final
certificate is limited by the current arithmetic, the exact in-progress
nodes, weights, and extrema are retained and restarted at 120, 160, then 240
digits.  Exhausting that ladder raises `MinimaxConvergenceError`; generation
never substitutes a double-precision fit.

Bosonic solves acquire their complete alternant with linear updates and then
solve the coupled residual-value and residual-derivative equations.  Time
solves use the analogous stationary system.  The solver uses log-positive
weights and ordered log-gap nodes where that parameterization is best
conditioned.  At high order, short time intervals retain log-positive
nodes/weights and ordered reference gaps; long intervals, where the outer
nodes crowd one half, switch to physical node/weight steps with an explicit
constraint-preserving line search.  Bosonic internal extrema and
short-interval, high-order time extrema use normalized log-gap coordinates to
preserve ordering; long-interval time extrema use physical coordinates.  A
signed internal equioscillation amplitude is normalized on return, while
scaled Jacobian columns and damped Newton/Schur steps keep the iteration inside
the positive, ordered domain.  Both coordinate paths retain analytic
Jacobians and an independent arbitrary-precision audit.

Once a complete high-order IA1 alternant is available, fixed-reference
subproblems use separable variable projection.  A full `mpmath` QR
factorization eliminates the linear quadrature weights and equioscillation
amplitude; Newton and damped trust-region steps then act only on transformed
grid nodes.  This avoids the nearly confluent weight/node columns that occur
when the quadrature error is far below double precision.  The solver also
distinguishes the requested bound on the grid error from the tighter
fixed-reference balance needed to continue the active minimax branch.  The
candidate search does not let a constraint-limited microscopic Newton step
preempt a useful damped step; if no material fixed-reference descent remains,
the iterate returns immediately to the Remez extrema exchange.
Two consecutive projected steps with less than one-percent objective descent
trigger the same handoff; both thresholds are configurable for diagnostics.
At high order, two consecutive low-improvement stationary-bootstrap steps are
likewise sufficient to hand a complete alternant to variable projection; the
threshold remains configurable for diagnostics.
Complete n>=24 time and n>=27 bosonic alternants with at most two-percent
relative spread are retained across a precision restart rather than discarded
for unrelated initial guesses.
When a complete same-order cutoff-secant alternant instead stagnates during a
large cutoff contraction, the enclosing continuation bridge bisects that
cutoff step immediately; it does not substitute an unrelated analytic start
or spend the public precision ladder on the wrong local step.
Cluster recovery drivers can opt in to a private certification callback that
persists each independently audited internal bridge waypoint.  Normal library
generation performs no implicit file writes, and the public API is unchanged.
The ordinary coupled Newton solve remains the low-order path and the
deterministic fallback if variable projection cannot take an admissible step.

```python
from fcdmft.gw.minimax import generate_grid_set, build_transforms

grids = generate_grid_set(
    n=16,
    beta=100.0,       # Hartree^-1
    e_max=10.0,       # Hartree
    cache_dir="/path/chosen/by/the/user",
)
transforms = build_transforms(grids)

tau, sigma = grids.tau, grids.sigma
nu, lambda_ = grids.nu, grids.lambda_
omega, gamma = grids.omega, grids.gamma
```

The transform matrices are dimensionless and act on the last array axis.
Multiply a forward time-to-frequency matrix by `beta`; multiply an inverse
frequency-to-time matrix by `1 / beta`.  The bosonic matrices connect the IA1
time and IA1 frequency bases.  The fermionic cosine and sine matrices connect
the positive-time IB1 and IA2 components, respectively, to the common F-grid.

The arbitrary-precision values in `MinimaxQuadrature.nodes` and
`MinimaxQuadrature.weights` are decimal strings.  Runtime consumers explicitly
opt in to their certified double-precision representations through
`nodes_float64` and `weights_float64`.

The dimensionless optimization interval is
`x_max = beta * e_max`.  Scaling is

- `tau = beta * tau_star`, `sigma = beta * sigma_star`;
- `nu = nu_star / beta`, `lambda = lambda_star / beta`;
- `omega = omega_star / beta`, `gamma = gamma_star / beta`.

The v1 certified request envelope is `1 <= n <= 30` and
`0 < x_max <= 1e6`.  Requests outside it fail instead of returning an
uncertified extrapolation.  The zero-temperature minimax modules and their
tables are independent of this API.

Generate one cache from the command line with

```bash
fcdmft-minimax-ft \
  --family f_frequency --order 16 --x-max 1e4 \
  --output /path/chosen/by/the/user/f16.json
```

or generate a complete physically scaled set with

```bash
fcdmft-minimax-ft \
  --family all --order 16 --beta 100 --e-max 10 \
  --output /path/chosen/by/the/user/cache
```

Every cache is versioned, stores all high-precision numbers as decimal
strings, and carries a SHA-256 digest.  Each quadrature also carries an
independent extrema audit, alternation/positivity/ordering checks, and a
float64 degradation check.

This module supplies grids and transforms, not a general partial-occupation
finite-temperature GW solver.  The cluster validation driver composes the
existing `gw_space_time.py` building blocks only in the exponentially
low-temperature limit.

## Auxiliary continuous-frequency RPA versus thermal RPA

The auxiliary F-frequency grid approximates the existing continuous-frequency
RPA integral with fixed mean-field occupations. Its numerical `beta_aux`
must be converged independently of the grid order; it is not `1 / mf.sigma`.
At finite `beta_aux`, these are not bosonic Matsubara weights.

Genuine thermal RPA instead requires a bosonic Matsubara sum and an
appropriate static response. The molecular `aux_minimax` selector does not
implement that thermal calculation. The periodic solvers select the same
grid wrapper directly, without patching the KRPA response functions.

### Experimental Cu auxiliary-beta sweeps

The Cu/def2-TZVP 4×4×4 KRPA benchmark retains a fixed physical energy window
of 500 Ha. Auxiliary beta values 8000, 16000, and 24000 Ha^-1 therefore need
dimensionless cutoffs 4e6, 8e6, and 1.2e7, respectively. These are numerical
quadrature parameters; the common SCF checkpoint and smeared occupations do
not change. Results at different beta values remain separate labeled series.

Individually audited F-frequency research caches may use order 1..100 and
cutoff at most 1.2e7 with the explicit `experimental=True` flag. This only
permits storing and consuming a cache after its full certificate passes; it
does not relax positivity, ordering, alternation, independent-error, or
float64 checks. The default public generator remains restricted to order
1..30 and cutoff at most 1e6. Expanding the research-cache limit is not a
claim that every grid in that range has been generated or validated.

### Molecular and periodic RPA: `aux_minimax`

The opt-in interface is separate from the existing
zero-temperature `grids_alg='minimax'` and default Legendre paths:

```python
from fcdmft.rpa.mol.rpa import RPA

rpa = RPA(mf)
rpa.grids_alg = 'aux_minimax'
rpa.beta_aux = 24000.0  # Ha^-1; a numerical parameter, NOT 1 / mf.sigma
e_corr = rpa.kernel(nw=30)
```

The RPA, URPA, KRPA, and KURPA drivers import only the common auxiliary-grid
wrapper for this feature:

```python
from fcdmft.gw.minimax.minimax_aux import get_frequency_aux_minimax_grid

freqs, wts = get_frequency_aux_minimax_grid(
    nw, mo_energy, mo_coeff, mo_occ, beta_aux=24000.0,
)
```

The last energy/occupation axis is MO and the last two coefficient axes are
AO/MO. Arbitrary matching leading spin/k-point dimensions, including ragged
lists of blocks, are handled inside the wrapper. There is no special-case
inference from an axis of length two. The cutoff bounds differences across
all active blocks, not merely within individual k-points. Exactly zero,
unoccupied MO columns are excluded; small nonzero coefficients are retained.
RPA, URPA, and KRPA pass consistently frozen-orbital-masked arrays. All four
drivers forward explicit MO coefficients supplied to their kernels.

By default `e_max` is the global active energy span. An optional `e_max`
override must cover that span; for example `e_max=500` reproduces the Cu
cutoff convention. The wrapper selects the smallest certified tabulated
cutoff covering `x_max=beta_aux*e_max`, requires
positive ordered nodes/weights and a passing float64-safe certificate, then
returns `freqs=omega_star/beta_aux`, `wts=pi*gamma_star/beta_aux`. No SCF
smearing, chemical potential, or occupations are changed. This is continuous
RPA integration, not a finite-temperature free-energy calculation. A passing
grid certificate is not a bound on the RPA energy error: converge both order
and `beta_aux`.

`nw=None` selects 30 points. The F-only auxiliary path admits orders 1..100
and `x_max <= 1.2e7`, **subject to available table coverage**, retaining
`experimental=True` outside the original v1 range. Missing orders/cutoffs
raise `MinimaxTableUnavailableError`; they never trigger a solve, change the
order, or substitute a smaller cutoff. Its explicit offline generator brings the Cu benchmark's arbitrary-precision
order/cutoff continuation and Newton correction into the package; it does
not import benchmark scripts. Every intermediate/final grid uses the
unchanged independent Remez certificate, and failure raises
`MinimaxConvergenceError`. The general finite-temperature APIs retain their
physical `beta` naming and original generation limits.

The default `mode='table'` needs only NumPy. It never imports a Remez solver
or `mpmath`, performs a fit, writes a file, or uses an MPI collective.
`cache_dir=...` or `FCDMFT_AUX_MINIMAX_CACHE` can supply a legacy exact-cutoff
JSON cache; a missing exact entry falls through to the table catalog.
Corrupt, uncertified, or mismatched exact entries fail rather than being
silently replaced. `table_path=...` or `FCDMFT_MINIMAX_TABLE` selects a custom
catalog instead of the bundled `data/minimax_tables_v1.json.gz`.

Dimensionless nodes/weights are **not** rescaled by the ratio of requested
and tabulated cutoffs. The thermal scale in `tanh(x/2)` is fixed. A grid's
original certificate on `[0, X_table]` also bounds its residual on the
subinterval `[0, X_requested]`, but the grid need not be minimax-optimal on
that smaller interval. Coarse cutoff coverage can require more points than
an exact-cutoff fit. The certificate bounds a kernel approximation, not the
final RPA correlation energy.

Use diagnostics to see the actual lookup and its provenance:

```python
freqs, wts, info = get_frequency_aux_minimax_grid(
    nw, mo_energy, mo_coeff, mo_occ, beta_aux=24000.0, return_info=True,
)
print(info['requested_x_max'], info['table_x_max'], info['source'])
```

For explicit offline exact-cutoff generation, use `mode='generate'` with
`cache_dir=...`; only this mode may write a cache. Generation still needs
optional `mpmath` and can be expensive or fail. The runtime table strategy
does not fix the separate nonlinear-generation convergence problem.

### Tabulated finite-temperature grid sets

The same catalog includes all three finite-temperature families. The
existing `generate_quadrature`/`generate_grid_set` APIs remain explicit
generation APIs with their original behavior and physical `beta` naming.
The new read-only APIs are:

```python
from fcdmft.gw.minimax import load_tabulated_quadrature, load_tabulated_grid_set

q = load_tabulated_quadrature('f_frequency', 20, beta * e_max)
grids, info = load_tabulated_grid_set(20, beta, e_max, return_info=True)
```

`q.x_max` retains the selected table cutoff. A three-family set uses the
smallest **common** covering cutoff; it never mixes family cutoffs. The
returned set's `e_max` is its actual coverage `X_table/beta`; the requested
energy bound is retained in `info['requested_e_max']`. Time nodes/weights
scale by physical `beta`, frequency nodes/weights by `1/beta`, without the
auxiliary RPA wrapper's extra pi factor. Existing transforms accept this
grid set unchanged. A missing common cutoff raises a clear error.

### Offline table publication and integrity

The bundled catalog preserves decimal-string quadratures, original error
certificates and experimental flags. It uses standard-library gzip and a
versioned SHA-256 envelope; loading is cached in memory and invalidated when
the catalog file changes. It requires no new package dependency.

Publish additional certified JSON grids (or complete sets) explicitly:

```bash
fcdmft-minimax-tables build grid1.json grid2.json --output my-tables.json.gz
fcdmft-minimax-tables audit my-tables.json.gz
```

The equivalent module command is `python -m fcdmft.gw.minimax.minimax_tables`.
The builder validates every input hash and certificate, rejects duplicate
identities, and independently audits float64 residuals on linear/log meshes
and the original alternants. It does not generate or refit grids. Catalog
replacement requires `--force`. Custom catalogs replace, rather than silently
merge with, the bundled catalog; include all required families/orders.
See `data/README.md` for the bundled coverage and publication provenance.

The same `grids_alg='aux_minimax'`, `beta_aux`, and `kernel(nw=...)` settings
are available in `rpa/mol/urpa.py`, `rpa/pbc/krpa.py`, and `rpa/pbc/kurpa.py`.
URPA inherits the default `beta_aux` from RPA, and KURPA inherits it from
KRPA. Molecular kernels return the correlation energy; periodic kernels
retain their `(e_tot, e_hf, e_corr)` return convention.

This adds grid selection, not new response capabilities. Existing solver
restrictions still apply: molecular URPA does not implement metallic
response, and KURPA does not support frozen orbitals. Periodic padding and
orbital-shape requirements in the underlying solver are unchanged, even
though the common grid wrapper accepts ragged orbital blocks.
