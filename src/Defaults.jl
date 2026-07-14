module Defaults

using MatrixAlgebraKit: PolarViaSVD, DefaultAlgorithm
using MPSKit: DynamicTol

# Pulling-through

const pt_tol = 1.0e-8
const pt_maxiter = 100
const pt_miniter = 4
const pt_verbosity = 2

const dynamic_tols = true
const tol_min = 1.0e-14
const tol_max = 1.0e-4

const gauge_maxiter = 200
const tolgauge = 1.0e-14
const alg_orth = PolarViaSVD(DefaultAlgorithm())
const gauge_tolfactor = 1.0e-6

const eigs_tolfactor = 1.0e-3

const eig_fwd_alg = :qriteration
const eig_rrule_alg = :full

function pt_alg_gauge(;
        tol = tolgauge,
        maxiter = gauge_maxiter,
        verbosity = 1,
        alg_orth = alg_orth,
        dynamic_tols = dynamic_tols,
        tol_min = tol_min,
        tol_max = tol_max,
        tol_factor = gauge_tolfactor,
    )
    alg = (; tol, maxiter, verbosity, alg_orth)
    return dynamic_tols ? DynamicTol(alg, tol_min, tol_max, tol_factor) : alg
end

_finalize(iter, env, state) = env

end
