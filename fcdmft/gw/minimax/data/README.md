# Certified minimax runtime tables

`minimax_tables_v1.json.gz` contains 548 dimensionless quadratures (238 F,
168 IA1 bosonic-frequency, 142 IA1 time), occupying 4,207,796 bytes. It was
assembled from the existing high-precision finite-temperature sweeps and
Cu auxiliary-RPA benchmark caches on 2026-10-15. No grids were refitted,
interpolated, or stretched during publication.

Canonical catalog SHA-256:
`4a9c00aeb6adcc836d7d18af400c006c02027f706f2b1dadae767ab7361fa9e7`

Compressed file SHA-256:
`e085ed1a7869edd3a3256ce70d16b23a26f40456698a0f55fe8dd37cc5e66015`

Every entry retains its original decimal strings, certificate, solver version
and experimental flag. The catalog records the SHA-256 hashes of its source
JSON files. Each source passed format/hash validation, certificate/structure
checks, and a new float64 residual audit using 4,097 linear samples, 4,097
logarithmic samples, and every original alternant. This is reuse of the
original high-precision certificates, not a new arbitrary-precision solve.

## Actual coverage

Lookup always uses the requested order and the smallest stored cutoff not
below the request. Every positive cutoff below a listed maximum is covered,
although a much wider table may be less accurate than an exact-cutoff fit at
the same order. The initial table spacing is uneven: existing certified
cutoffs were selected at four geometric targets per decade, with additional
Cu benchmark anchors. In particular, the F order-20/30 tables jump from
10,000 to 1,000,000. Denser offline tables can improve this without changing
the runtime interface.

F-family coverage, with the higher-coverage rows taking precedence:

| Orders | Maximum dimensionless cutoff |
| --- | ---: |
| 10, 15, 20, ..., 100 | 12,000,000 |
| 38 through 100, excluding multiples of 5 above | 4,000,000 |
| 4 and 8 through 37, excluding multiples of 5 above | 1,000,000 |
| 1, 2, 5 | 100 |

F orders 3, 6 and 7 are not bundled. The higher-order/out-of-v1 F grids remain
explicitly experimental and individually certified; this distribution does
not establish universal RPA-energy accuracy throughout that range.

IA1 time and bosonic-frequency orders 4 through 30 cover up to 1,000,000.
Time orders 1 and 2 cover up to 10,000; bosonic orders 1 and 2 cover up to 100.
Neither IA1 family includes order 3. Complete three-family sets have common
covering cutoffs up to 1,000,000 for orders 4 and 8 through 30, and up to 100
for orders 1, 2 and 5. Orders 3, 6 and 7 have no complete bundled set.

For ordinary auxiliary RPA, use the default order 30. All 19 orders of the
Cu benchmark (10 through 100, step 5) cover beta_aux=24000 and E_max=500 Ha.
The certified *kernel* error is not a bound on the final RPA-energy error.

## Validation and extension

The native RPA/URPA/KRPA/KURPA small-system tests at beta_aux=24000 passed on
Duke mei3 using these tables: all order-20 energies differed from Legendre-100
by less than 2.25e-7 Ha and all order-30 energies by less than 6.3e-11 Ha.
SCF occupations/orbitals and the Hartree-Fock energies were unchanged. No
minimax generator was imported by the four native validation calculations.

Existing exact-cutoff JSON caches remain readable. To publish another
catalog, generate missing grids explicitly offline and use
`fcdmft-minimax-tables build ... --output custom.json.gz`, then select it with
`FCDMFT_MINIMAX_TABLE`. This builder audits and packs existing certified JSON;
it never generates a quadrature. See `../FINITE_TEMPERATURE.md` for the API,
scaling rules, metadata, and explicit generation option.
