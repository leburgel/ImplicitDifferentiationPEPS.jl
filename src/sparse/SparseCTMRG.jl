"""
    SparseCTMRG

CTMRG whose projectors come from block-Krylov decompositions that never form the dense half-infinite
environment: `BlockKrylovSVD` for `HalfInfiniteProjector`
and `FullInfiniteProjector` (block GKL on the lazy product of two dense enlarged corners) and
`BlockKrylovEigh` for `C4vEighProjector` (block Davidson on the dense Hermitian enlarged corner). Both
carry warm starts between CTMRG steps. Use them as the forward algorithm of the projector's
decomposition, e.g.

    SimultaneousCTMRG(; decomposition_alg = SVDAdjoint(; fwd_alg = BlockKrylovSVD()))
    C4vCTMRG(; decomposition_alg = EighAdjoint(; fwd_alg = BlockKrylovEigh()))

(a full `SVDAdjoint`/`EighAdjoint`: `CTMRGAlgorithm` reads a `NamedTuple` as forward settings of
PEPSKit's own algorithms only).

PEPSKit's CTMRG loop has no hooks for decompositions that carry state, so this module adds more
specific methods of `leading_boundary`, `ctmrg_iteration` and `simultaneous_projectors` for these
projectors, with the hooks (`projector_initialize`, `projector_step!`,
`projector_contraction_metrics`, `_bind_decomposition`). The reverse rules are:

- `FixedPointGradient`: the differentiated step is warm-started from a copy of the forward pass's
  state and converged (`_fixedpoint_step_alg`), and the decompositions are differentiated by
  `LinsolveSVDPullback` (lazily, without forming the half-infinite environment) and
  `LinsolveEighPullback` (without forming the orthogonal complement), i.e. GMRES on the
  preconditioned Sylvester equation;
- `ExperimentalImplicitGradient`: see `_c4v_root_alg`, `_asymmetric_root_alg` and the lazy blocks of the
  half-infinite block inverse in the parent module.
"""
module SparseCTMRG

using LinearAlgebra, Random
using TensorKit, MatrixAlgebraKit, KrylovKit
using TensorOperations: TensorOperations, tensorfree!, allocator_checkpoint!, allocator_reset!, DefaultAllocator
using VectorInterface: One, zerovector, zerovector!
using MatrixAlgebraKit: truncate, project_hermitian, check_and_prepare_svd_cotangents,
    check_and_prepare_eigh_cotangents, iszerotangent
using MPSKit: MPSKit
using MPSKit.IterativeLoggers: with_verbosity
using PEPSKit
using PEPSKit: EnlargedCorner, ProjectorAlgorithm, CTMRGAlgorithm, FixedSpaceTruncation, truncation_strategy,
    sdiag_pow, _next_coordinate, NORTHWEST, SOUTHWEST, WEST, CTMRGEdgeTensor, AbstractCTMRGEnv,
    FixedPointGradient, _get_pullback_gauge_tol
import PEPSKit: c4v_projector!, c4v_renormalize_corner
using Accessors: @set, setproperties
using ChainRulesCore: ChainRulesCore, RuleConfig, HasReverseMode, rrule_via_ad, NoTangent, ZeroTangent,
    AbstractZero, Tangent, unthunk, ignore_derivatives
using ..ImplicitDifferentiationPEPS: LinsolveSVDPullback, LinsolveEighPullback, _iszero,
    svd_trunc_linsolve_pullback, eigh_trunc_linsolve_pullback
import ..ImplicitDifferentiationPEPS: _block_apply

export BlockKrylovSVD, BlockKrylovEigh, BlockSettings, block_decomposition, block_state, with_block_state, with_fresh_block_state

#
## Lazy half- and full-infinite environments
#

"""
    InfiniteEnv(left, right, allocator)

Lazy product `M = left ⊙ right` of two halves, contracted as `half_infinite_environment` contracts
them (`tensorcontract`, which for fermions twists the bond between the halves). The halves are dense
enlarged corners (`HalfInfiniteEnv`) or half-infinite environments (`FullInfiniteEnv`); `allocator`
provides the intermediates between the halves.
"""
struct InfiniteEnv{L, R, A}
    left::L
    right::R
    allocator::A
end
const HalfInfiniteEnv{Q <: AbstractTensorMap} = InfiniteEnv{Q, Q}
const FullInfiniteEnv{H <: HalfInfiniteEnv} = InfiniteEnv{H, H}
HalfInfiniteEnv(q1::AbstractTensorMap, q2::AbstractTensorMap, allocator = DefaultAllocator()) =
    InfiniteEnv(q1, q2, allocator)
FullInfiniteEnv(q1, q2, q3, q4, allocator = DefaultAllocator()) =
    InfiniteEnv(HalfInfiniteEnv(q1, q2, allocator), HalfInfiniteEnv(q3, q4, allocator), allocator)
infinite_env(quadrants::NTuple{2, AbstractTensorMap}, allocator = DefaultAllocator()) = HalfInfiniteEnv(quadrants..., allocator)
infinite_env(quadrants::NTuple{4, AbstractTensorMap}, allocator = DefaultAllocator()) = FullInfiniteEnv(quadrants..., allocator)

TensorKit.domain(m::InfiniteEnv) = domain(m.right)
TensorKit.codomain(m::InfiniteEnv) = codomain(m.left)
TensorKit.scalartype(m::InfiniteEnv) = scalartype(first_quadrant(m))
first_quadrant(m::InfiniteEnv) = first_quadrant(m.left)
first_quadrant(Q::AbstractTensorMap) = Q

"The dense environment (for checks)."
TensorKit.TensorMap(m::InfiniteEnv) = PEPSKit.half_infinite_environment(_half_tensor(m.left), _half_tensor(m.right))
_half_tensor(m::InfiniteEnv) = TensorMap(m)
_half_tensor(Q::AbstractTensorMap) = Q

#
## Projector hooks of the CTMRG loop (defaults; the block decompositions add methods)
#

"The projector algorithm of one `leading_boundary` run (the block decompositions take the run's tolerance)."
projector_initialize(projector_alg, alg) = projector_alg
"Called after every simultaneous or C₄ᵥ step, outside the AD trace: moves a carried state into the gauge of `env`."
projector_step!(projector_alg, env, envprev, allocator) = nothing
"The contraction metrics `leading_boundary` returns, from those of its last step."
projector_contraction_metrics(projector_alg, network, env, metrics, allocator) = metrics
"Bind the decomposition of `alg` to the bond it decomposes next: its truncation, and the bond's key and edge."
_bind_decomposition(alg::ProjectorAlgorithm, trunc, key, edge) = PEPSKit._set_decomposition_truncation(alg, trunc)

include("block_krylov.jl")

const BlockSimultaneousCTMRG = SimultaneousCTMRG{<:Union{BlockHalfProjector, BlockFullProjector}}
const BlockC4vCTMRG = C4vCTMRG{<:BlockC4vProjector}
const BlockCTMRG = Union{BlockSimultaneousCTMRG, BlockC4vCTMRG}

"""
    with_block_state(alg, source)

`alg` with a block decomposition whose carried state is a copy of the one of `source`'s (both CTMRG
algorithms); `alg` itself if either has no block decomposition. A `leading_boundary` run continues
from the state its decomposition carries, so that e.g. the gradient of an environment converged by
`source` starts its forward pass from the state that converged it.
"""
function with_block_state(alg::CTMRGAlgorithm, source::CTMRGAlgorithm)
    d, ds = block_decomposition(alg), block_decomposition(source)
    (d === nothing || ds === nothing) && return alg
    d′ = typeof(d).name.wrapper(d.settings, deepcopy(ds.state), nothing, nothing, nothing)
    return @set alg.projector_alg.decomposition_alg.fwd_alg = d′
end
with_block_state(alg, source) = alg

"""
    with_fresh_block_state(alg)

`alg` with its block decomposition (if any) on a fresh carried state, so that a run does not continue
from the warm starts of earlier runs with the same algorithm.
"""
function with_fresh_block_state(alg::CTMRGAlgorithm)
    d = block_decomposition(alg)
    d === nothing && return alg
    return @set alg.projector_alg.decomposition_alg.fwd_alg = fresh_state(d)
end
with_fresh_block_state(alg) = alg

#
## The CTMRG loop with the projector hooks (PEPSKit's, extended by the hooks)
#

function MPSKit.leading_boundary(
        env₀::AbstractCTMRGEnv, network::InfiniteSquareNetwork, alg₀::BlockCTMRG;
        allocator = PEPSKit.scheduler_allocator(network)
    )
    alg = ignore_derivatives(() -> @set alg₀.projector_alg = projector_initialize(alg₀.projector_alg, alg₀))
    PEPSKit.check_input(MPSKit.leading_boundary, network, env₀, alg)
    alg = PEPSKit.fix_spaces(alg, env₀) # a FixedSpaceTruncation keeps the spaces of env₀
    log = ignore_derivatives(() -> MPSKit.IterLog("CTMRG"))
    return with_verbosity(; alg.verbosity) do
        env = deepcopy(env₀)
        CS, TS = ignore_derivatives() do
            return PEPSKit.corner_spectra(first(PEPSKit.convergence_tensors(env₀, alg)), alg), nothing
        end
        η = one(real(scalartype(network)))
        PEPSKit.ctmrg_loginit!(log, η, network, env₀, allocator)
        local info_iter
        converged = false
        for iter in 1:(alg.maxiter)
            env_prev = env
            env, info_iter = PEPSKit.ctmrg_iteration(network, env, alg, allocator)
            η, CS, TS = PEPSKit.calc_convergence_lazy(env, env_prev, CS, TS, alg; exact = iter == alg.maxiter)
            if η ≤ alg.tol && iter ≥ alg.miniter
                PEPSKit.ctmrg_logfinish!(log, iter, η, network, env, allocator)
                converged = true
                break
            end
            if iter == alg.maxiter
                PEPSKit.ctmrg_logcancel!(log, iter, η, network, env, allocator)
            else
                PEPSKit.ctmrg_logiter!(log, iter, η, network, env, allocator, isnothing(TS))
            end
        end
        contraction_metrics = ignore_derivatives() do
            return projector_contraction_metrics(alg.projector_alg, network, env, info_iter.contraction_metrics, allocator)
        end
        return env, (; converged, convergence_error = η, contraction_metrics)
    end
end

function PEPSKit.ctmrg_iteration(network, env::CTMRGEnv, alg::BlockSimultaneousCTMRG, allocator)
    coordinates = PEPSKit.eachcoordinate(network, 1:4)
    T_corners = Base.promote_op(
        (n, e, idx, a) -> TensorMap(EnlargedCorner(n, e, idx), a),
        typeof(network), typeof(env), eltype(coordinates), typeof(allocator)
    )
    enlarged_corners′ = similar(coordinates, T_corners)
    enlarged_corners::typeof(enlarged_corners′) = PEPSKit.dtmap!!(enlarged_corners′, coordinates) do idx
        return TensorMap(EnlargedCorner(network, env, idx), allocator)
    end
    projectors, info = PEPSKit.simultaneous_projectors(enlarged_corners, env, alg.projector_alg, allocator)
    env′ = PEPSKit.renormalize_simultaneously(enlarged_corners, projectors, network, env, allocator)
    ignore_derivatives(() -> projector_step!(alg.projector_alg, env′, env, allocator))
    return env′, (; contraction_metrics = (; info.truncation_error), info.U, info.S, info.V)
end

function PEPSKit.simultaneous_projectors(
        coordinate, enlarged_corners::Array{E, 3}, env, alg::LazyHalfProjector, allocator
    ) where {E}
    coordinate′ = _next_coordinate(coordinate, size(env)[2:3]...)
    edge_coordinate = (coordinate[1], coordinate′[2:3]...)
    edge = env.edges[edge_coordinate...]
    alg′ = _bind_decomposition(alg, truncation_strategy(alg, edge_coordinate), coordinate, edge)
    ec = (enlarged_corners[coordinate...], enlarged_corners[coordinate′...])
    return PEPSKit.compute_projector(ec, alg′, allocator)
end
function PEPSKit.simultaneous_projectors(
        coordinate, enlarged_corners::Array{E, 3}, env, alg::LazyFullProjector, allocator
    ) where {E}
    rowsize, colsize = size(env)[2:3]
    coordinate2 = _next_coordinate(coordinate, rowsize, colsize)
    coordinate3 = _next_coordinate(coordinate2, rowsize, colsize)
    coordinate4 = _next_coordinate(coordinate3, rowsize, colsize)
    edge_coordinate = (coordinate[1], coordinate2[2:3]...)
    edge = env.edges[edge_coordinate...]
    alg′ = _bind_decomposition(alg, truncation_strategy(alg, edge_coordinate), coordinate, edge)
    ec = (
        enlarged_corners[coordinate4...], enlarged_corners[coordinate...],
        enlarged_corners[coordinate2...], enlarged_corners[coordinate3...],
    )
    return PEPSKit.compute_projector(ec, alg′, allocator)
end

function PEPSKit.ctmrg_iteration(network, env::C4vCTMRGEnv, alg::BlockC4vCTMRG, allocator)
    projector_alg = alg.projector_alg
    enlarged_corner = PEPSKit.c4v_enlarge(network, env, projector_alg, allocator)
    projector, info = c4v_projector!(enlarged_corner, projector_alg)
    edge′ = PEPSKit.c4v_renormalize_edge(network, env, projector, allocator)
    corner′ = c4v_renormalize_corner(edge′, projector, info, projector_alg, allocator)
    env′ = C4vCTMRGEnv(corner′, edge′)
    ignore_derivatives(() -> projector_step!(projector_alg, env′, env, allocator))
    return env′, info
end

#
## FixedPointGradient
#

# accuracy of the steps of the reverse rules: the differentiated step of the fixed-point gradient and
# the root of the implicit gradient
const SPARSE_ROOT_TOL = Ref(1.0e-13)
const SPARSE_ROOT_KRYLOVDEPTH = Ref(8)
const SPARSE_ROOT_MAXITER = Ref(3)

"""
    _converged_decomposition(d)

The block decomposition `d` converged (to `SPARSE_ROOT_TOL[]`), unaligned and warm-started from a copy
of its carried state, with the random columns drawn per bond, so that two copies give the same
decomposition in the same gauge.
"""
function _converged_decomposition(d::Union{BlockKrylovSVD, BlockKrylovEigh})
    b = d.state
    state = BlockState(
        copy(b.rng), copy(b.cache), Dict{Any, Any}(), Ref(false), copy(b.override), Ref(false), Ref(0),
        Dict(:calls => 0, :levels => 0, :width => 0, :ns => 0),
    )
    settings = setproperties(
        d.settings; rtol = 0.0, tol = SPARSE_ROOT_TOL[], krylovdepth = SPARSE_ROOT_KRYLOVDEPTH[],
        maxiter = SPARSE_ROOT_MAXITER[], align = false, bond_rng = true,
    )
    return typeof(d).name.wrapper(settings, state, nothing, nothing, nothing)
end

"`alg` with a converged copy of its block decomposition (`_converged_decomposition`)."
function _converged_step_alg(alg::BlockSimultaneousCTMRG)
    dalg = alg.projector_alg.decomposition_alg
    return @set alg.projector_alg.decomposition_alg = SVDAdjoint(_converged_decomposition(dalg.fwd_alg), dalg.rrule_alg)
end
function _converged_step_alg(alg::BlockC4vCTMRG)
    dalg = alg.projector_alg.decomposition_alg
    return @set alg.projector_alg.decomposition_alg = EighAdjoint(_converged_decomposition(dalg.fwd_alg), dalg.rrule_alg)
end

# PEPSKit's rule, with the step that is differentiated, and the one that fixes the gauge, each
# on its own converged copy of the decomposition (`_fixedpoint_step_alg`)
function PEPSKit._rrule(
        gradmode::FixedPointGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        envinit::AbstractCTMRGEnv,
        state,
        alg::BlockCTMRG;
        allocator = PEPSKit.scheduler_allocator(state)
    )
    PEPSKit._check_algorithm_combination(alg, gradmode)
    env, info = MPSKit.leading_boundary(envinit, state, alg; allocator)

    alg_fixed = PEPSKit._set_fixed_truncation(alg, env) # fix spaces during differentiation
    alg_gauge = PEPSKit._scrambling_env_gauge(alg)
    env_conv, = PEPSKit.ctmrg_iteration(InfiniteSquareNetwork(state), env, _converged_step_alg(alg_fixed), allocator)
    signs, = PEPSKit.compute_gauge_fix_gauge(env_conv, env, alg_gauge, allocator)
    alg_step = _converged_step_alg(alg_fixed)
    function gauge_fixed_iteration(p, x)
        return PEPSKit.fix_global_phases(
            PEPSKit.fix_relative_phases(
                PEPSKit.ctmrg_iteration(InfiniteSquareNetwork(p), x, alg_step, allocator)[1], signs, allocator
            ),
            env
        )
    end
    _, pullback = rrule_via_ad(config, gauge_fixed_iteration, state, env)
    ∂f(y)::Tuple{Any, typeof(state), typeof(env)} = pullback(y)

    function leading_boundary_fixed_pullback((Δenv′, Δinfo))
        Δenv = unthunk(Δenv′)
        ∂E∂env = PEPSKit.fixedpoint_gradient(Δenv, ∂f, Δenv, gradmode.solver_alg)
        return NoTangent(), ZeroTangent(), ∂E∂env, NoTangent()
    end
    return (env, info), leading_boundary_fixed_pullback
end

#
## Reverse rules of the block decompositions: GMRES on the preconditioned Sylvester equation, as
## `LinsolveSVDPullback` and `LinsolveEighPullback`, without forming the half-infinite environment
## (SVD) or a basis of the orthogonal complement (both)
#

function ChainRulesCore.rrule(
        ::typeof(svd_trunc!), m::InfiniteEnv, alg::SVDAdjoint{F, R}
    ) where {F, R <: LinsolveSVDPullback}
    U, S, Vᴴ, ϵ = svd_trunc!(m, alg)
    function svd_trunc!_lazy_pullback(Δ′)
        _iszero(Δ′) && return NoTangent(), ZeroTangent(), NoTangent()
        ΔUSVᴴ = map(unthunk, Tuple(unthunk(Δ′))[1:3])
        all(_iszero, ΔUSVᴴ) && return NoTangent(), ZeroTangent(), NoTangent()
        gauge_atol = _get_pullback_gauge_tol(map(x -> isnothing(x) ? ZeroTangent() : x, ΔUSVᴴ), alg.rrule_alg.verbosity)
        A, B = svd_trunc_linsolve_pullback(
            m, (U, S, Vᴴ), ΔUSVᴴ; alg.rrule_alg.degeneracy_atol, gauge_atol, alg.rrule_alg.solver_alg
        )
        return NoTangent(), lowrank_tangent(m, A, B), NoTangent()
    end
    return (U, S, Vᴴ, ϵ), svd_trunc!_lazy_pullback
end
# the other reverse rules would form or decompose the half-infinite environment
function ChainRulesCore.rrule(
        ::typeof(svd_trunc!), ::InfiniteEnv, ::SVDAdjoint{F, R}
    ) where {F, R <: Union{PEPSKit.TruncPullback, GMRES, BiCGStab, Arnoldi}}
    throw(ArgumentError("a block-Krylov SVD is differentiated with `rrule_alg = LinsolveSVDPullback()`"))
end

"""
    lowrank_tangent(m, A, B)

The cotangent of the lazy map `m` (of its enlarged corners) from `ΔM = A Bᴴ`. For `M = L T(R)`, with `T` the
junction twist on the codomain of `R`: `ΔL = A (T(R) B)ᴴ` and `ΔR = T⁻¹(Lᴴ A) Bᴴ`.
"""
lowrank_tangent(Q::AbstractTensorMap, A, B) = A * B'
function lowrank_tangent(m::InfiniteEnv, A, B)
    TRB = twist_codomain!(apply(m.right, B))
    LᴴA = twist_codomain!(apply_adjoint(m.left, A); inv = true)
    return Tangent{typeof(m)}(; left = lowrank_tangent(m.left, A, TRB), right = lowrank_tangent(m.right, LᴴA, B), allocator = NoTangent())
end

# the sector-`c` block of `M Z` (`adjoint`: `Mᴴ Z`) for the columns `Z` of that sector; `ref` sets space type and storage
function _block_apply(m::InfiniteEnv, c, Z::AbstractMatrix, adjoint::Bool, ref)
    W = space_from_dims(spacetype(ref), Dict(c => size(Z, 2)))
    X = zeros_like(ref, scalartype(ref), (adjoint ? codomain(m) : domain(m)) ← W)
    copyto!(block(X, c), Z)
    return block(adjoint ? apply_adjoint(m, X) : apply(m, X), c)
end

function ChainRulesCore.rrule(
        ::typeof(eigh_trunc!), Q::AbstractTensorMap, alg::EighAdjoint{F, R}
    ) where {F <: BlockKrylovEigh, R <: LinsolveEighPullback}
    D, V, ϵ = eigh_trunc!(Q, alg) # reads Q only
    function eigh_trunc!_lazy_pullback((ΔD, ΔV))
        ΔDV = map(unthunk, (ΔD, ΔV))
        all(_iszero, ΔDV) && return NoTangent(), ZeroTangent(), NoTangent()
        ΔQ = eigh_trunc_linsolve_pullback(
            Q, (D, V), ΔDV; alg.rrule_alg.degeneracy_atol,
            gauge_atol = _get_pullback_gauge_tol(ΔDV, alg.rrule_alg.verbosity), alg.rrule_alg.solver_alg,
        )
        return NoTangent(), ΔQ, NoTangent()
    end
    return (D, V, ϵ), eigh_trunc!_lazy_pullback
end

end # module
