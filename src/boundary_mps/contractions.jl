#
# The network as MPSKit's multiline MPO (the conversions between MPSKit's multiline objects and
# matrices of tensors are defined with `BoundaryMPSEnv`)
#

network_mpo(network::InfiniteSquareNetwork) =
    MultilineMPO(map(r -> InfiniteMPO(unitcell(network)[r, :]), 1:size(network, 1)))

# a boundary MPS on top of `network` with random tensors and the uniform bond space `chi`
function random_boundary_mps(::Type{T}, network::InfiniteSquareNetwork, chi::ElementarySpace) where {T}
    A = _cellmap(size(network)) do r, c
        return randn(T, chi ⊗ _elementwise_dual(north_virtualspace(network[r + 1, c])) ← chi)
    end
    return multiline_mps(A)
end

# 1×1 matrices of tensors from single tensors, and back (for the `SymmetricEnv` contractions)
_single_site(env) = map(only, env)
_cell(env) = map(x -> fill(x, 1, 1), env)

# the tensors `(AL, AR, C, GL, GR)` of a C4v environment as the 1×1 matrices that the contractions
# of a single boundary MPS work on, and back
_c4v_matrices(env::C4vBoundaryMPSEnv) = _cell(_unpack(env))
_c4v_env(AL, AR, C, GL, GR) = C4vBoundaryMPSEnv(_single_site((AL, AR, C, GL, GR))...)

#
# Cold starts
#

# A VUMPS run from a random MPS can converge to a fixed point that is not the dominant eigenvector
# of the transfer matrix, which the Galerkin error does not detect. A rough first approximation by
# VOMPS (`:vomps`) or from the edges of a SimultaneousCTMRG environment grown from a product state
# (`:ctmrg`) avoids this. Both are converged only to `cold_tol`.
#
# returns the cold-start boundary MPS of `networks`, `(network,)` or `(network, bottom_network(network))`
function cold_boundary_mps(
        ::Type{T}, network::InfiniteSquareNetwork, networks, chi::ElementarySpace;
        cold_start::Symbol = :ctmrg, cold_tol = 1.0e-4, cold_maxiter = 200,
    ) where {T}
    if cold_start === :vomps
        return map(networks) do n
            alg = VOMPS(; tol = cold_tol, maxiter = cold_maxiter, verbosity = 0)
            mps, = leading_boundary(random_boundary_mps(T, n, chi), network_mpo(n), alg)
            return mps
        end
    elseif cold_start === :ctmrg
        env, = leading_boundary(
            grown_ctmrg_environment(T, network, chi), network,
            SimultaneousCTMRG(; tol = cold_tol, maxiter = cold_maxiter, verbosity = 0)
        )
        top = env.edges[NORTH, :, :]
        bottom = rotate_sites(env.edges[SOUTH, :, :])
        return map(multiline_mps, (top, bottom)[1:length(networks)])
    else
        throw(ArgumentError("unknown cold start $cold_start, expected :vomps or :ctmrg"))
    end
end

# a CTMRG environment grown from a product state to `chi`, one truncated iteration at a time
function grown_ctmrg_environment(::Type{T}, network, chi::ElementarySpace; maxgrowth = 10) where {T}
    env = initialize_ctmrg_environment(T, network, ProductStateInitialization())
    grow = SimultaneousCTMRG(; trunc = (; alg = :truncspace, η = chi), verbosity = 0)
    reached(env) = all(t -> space(t, 1) == chi || space(t, 1) == chi', vcat(vec(env.corners), vec(env.edges)))
    n = 0
    while !reached(env)
        (n += 1) > maxgrowth && error("the CTMRG environment did not grow to $chi in $maxgrowth iterations")
        env, = PEPSKit.ctmrg_iteration(network, env, grow, PEPSKit.scheduler_allocator(network))
    end
    return env
end

"""
    schmidt_gap_dimension(spectra, χ; window, allow_smaller = false) -> (c, ratio_c, ratio_χ)

The bond dimension `c` within `χ:(χ + window)` (or `χ ± window` with `allow_smaller = true`) that
minimizes the largest ratio `s[c + 1] / s[c]` over the Schmidt spectra `spectra`, the rate at which
VUMPS converges.
"""
function schmidt_gap_dimension(spectra, χ::Integer; window::Integer, allow_smaller::Bool = false)
    cmax = minimum(length, spectra) - 1
    cs = (allow_smaller ? max(1, χ - window) : χ):min(cmax, χ + window)
    isempty(cs) && throw(ArgumentError("no bond dimension within $χ ± $window has a known Schmidt ratio"))
    ratio(c) = maximum(s -> s[c + 1] / s[c], spectra)
    c = cs[argmin(map(ratio, cs))]
    return c, ratio(c), χ ≤ cmax ? ratio(χ) : NaN
end

# truncate every bond `c` of `mps` to `ks[c]`, onto its dominant left Schmidt vectors
function truncate_bonds(mps::InfiniteMPS, ks)
    P = map(c -> first(svd_trunc(mps.C[c]; trunc = truncrank(ks[c]))), eachindex(ks))
    As = map(c -> absorb_left_right(mps.AL[c], P[mod1(c - 1, length(P))]', P[c]), eachindex(ks))
    return InfiniteMPS(As)
end

# cold-start boundary MPS of `networks`, with every bond moved to the largest gap of its Schmidt
# spectrum when `chi_window > 0`; chosen per bond, since VUMPS converges at the rate of the slowest
function initial_boundary_mps(
        ::Type{T}, network, networks, chi::ElementarySpace;
        chi_window = 0, allow_smaller = false,
        gap_alg = BoundaryMPS(; tol = 1.0e-8, maxiter = 500, verbosity = 0).alg,
        kwargs...
    ) where {T}
    chi_window == 0 && return cold_boundary_mps(T, network, networks, chi; kwargs...)
    chi isa ComplexSpace ||
        throw(ArgumentError("moving the bond dimension to a Schmidt gap is only implemented for spaces without symmetry"))
    χ = dim(chi)
    cold = cold_boundary_mps(T, network, networks, ℂ^(χ + chi_window + 1); kwargs...)
    return map(networks, cold, (:top, :bottom)[1:length(networks)]) do n, mps, side
        mps, = leading_boundary(mps, network_mpo(n), gap_alg)
        rows = map(1:size(mps, 1)) do r
            gaps = map(c -> schmidt_gap_dimension((sort(collect(svdvals(mps[r].C[c])); rev = true),), χ; window = chi_window, allow_smaller), 1:length(mps[r]))
            ks = map(first, gaps)
            @info "Boundary MPS bond dimensions ($side, row $r) $χ → $ks, the largest Schmidt gaps within $(allow_smaller ? "±" : "+")$chi_window (largest s_{c+1}/s_c $(round(maximum(g -> g[2], gaps); digits = 4)), against $(round(maximum(g -> g[3], gaps); digits = 4)) at $χ)"
            return truncate_bonds(mps[r], ks)
        end
        return MultilineMPS(rows)
    end
end

# `initial_boundary_mps_environment` and `initial_symmetric_boundary_mps_environment` take an
# optional scalar type and a state or network, which these methods fill in
for f in (:initial_boundary_mps_environment, :initial_symmetric_boundary_mps_environment)
    @eval begin
        function $f(state::Union{InfinitePartitionFunction, InfinitePEPS}, args...; kwargs...)
            return $f(InfiniteSquareNetwork(state), args...; kwargs...)
        end
        function $f(T::Type, state::Union{InfinitePartitionFunction, InfinitePEPS}, args...; kwargs...)
            return $f(T, InfiniteSquareNetwork(state), args...; kwargs...)
        end
        function $f(network::InfiniteSquareNetwork, chi::ElementarySpace; kwargs...)
            return $f(scalartype(network), network, chi; kwargs...)
        end
    end
end

"""
    initial_boundary_mps_environment([T], state, chi; cold_start = :ctmrg, cold_tol = 1e-4, cold_maxiter = 200, chi_window = 0, allow_smaller = false, gap_alg)

A boundary MPS environment for a contraction from scratch, for any unit cell. The top and bottom
MPS are converged to `cold_tol` in at most `cold_maxiter` iterations, from the north and south edges
of a `SimultaneousCTMRG` environment grown from a product state (`cold_start = :ctmrg`) or by VOMPS
from random MPS (`cold_start = :vomps`). With `chi_window > 0` every bond is moved to the largest
gap of its Schmidt spectrum (see [`schmidt_gap_dimension`](@ref); spaces without symmetry only), at
the cost of two VUMPS runs with `gap_alg` at `chi + chi_window + 1`.
"""
function initial_boundary_mps_environment(::Type{T}, network::InfiniteSquareNetwork, chi::ElementarySpace; kwargs...) where {T}
    mps_top, mps_bot = initial_boundary_mps(T, network, (network, bottom_network(network)), chi; kwargs...)
    return BoundaryMPSEnv(randn, T, mps_top, mps_bot, network)
end

"""
    initial_symmetric_boundary_mps_environment([T], state, chi; cold_start = :ctmrg, cold_tol = 1e-4, cold_maxiter = 200, chi_window = 0, allow_smaller = false, gap_alg)

The counterpart of [`initial_boundary_mps_environment`](@ref) for the single boundary MPS of a
[`C4vBoundaryMPSEnv`](@ref).
"""
function initial_symmetric_boundary_mps_environment(::Type{T}, network::InfiniteSquareNetwork, chi::ElementarySpace; kwargs...) where {T}
    size(network) == (1, 1) ||
        throw(ArgumentError("C4v boundary MPS environments require a single-site unit cell"))
    mps, = initial_boundary_mps(T, network, (network,), chi; kwargs...)
    return C4vBoundaryMPSEnv(randn, T, mps[1], network[1, 1])
end

#
# Algorithm definitions
#

struct BoundaryMPS{TB, TE}
    alg::TB
    alg_env::TE # convenience extra eigsolver algorithm for mixed environments
end
function BoundaryMPS(;
        tol_env = 1.0e-2 * MPSKit.Defaults.tol,
        tol = MPSKit.Defaults.tol,
        maxiter = MPSKit.Defaults.maxiter,
        verbosity = MPSKit.Defaults.verbosity,
        alg_gauge = MPSKit.Defaults.alg_gauge(),
        alg_eigsolve = MPSKit.Defaults.alg_eigsolve(;
            ishermitian = false,
            tol = 1.0e-14,
            tol_factor = Defaults.eigs_tolfactor,
            Defaults.dynamic_tols
        ), # IMPORTANT: really need to set ishermitian = false here...
        alg_environments = MPSKit.Defaults.alg_environments(),
        finalize = MPSKit.Defaults._finalize
    )
    # TODO: add convenient boundary algorithm selection, this is very manual now
    alg = VUMPS(;
        tol, maxiter, verbosity, alg_gauge, alg_eigsolve, alg_environments, finalize
    )
    alg_env = Arnoldi(; tol = tol_env, eager = true, krylovdim = MPSKit.Defaults.krylovdim, verbosity = 0)

    return BoundaryMPS(alg, alg_env)
end

_tol(alg::BoundaryMPS) = alg.alg.tol

# PEPSKit's optimization reads the tolerance of the boundary algorithm as `alg.tol`
Base.getproperty(alg::BoundaryMPS, s::Symbol) = s === :tol ? _tol(alg) : getfield(alg, s)

_alg_or_nt(::Type{CTMRGAlgorithm}, alg::A) where {A <: BoundaryMPS} = alg
_alg_or_nt(::Type{CTMRGAlgorithm}, alg::MPSKit.DynamicTol{<:BoundaryMPS}) = alg

# PEPSKit's dynamic tolerances set the tolerance of the VUMPS algorithm
function MPSKit.DynamicTols._updatetol(alg::BoundaryMPS, tol::Real)
    return BoundaryMPS(MPSKit.DynamicTols._updatetol(alg.alg, tol), alg.alg_env)
end

const BoundaryMPSAlgorithm = Union{BoundaryMPS, SymmetricBoundaryMPS}

#
# Contraction algorithms
#

# one boundary MPS on top of `network`, with diagonalized bonds; returns `(AL, AR, C), (GL, GR), ϵ`
function top_leading_boundary(
        mps0::Tuple{Matrix{TE}, Matrix{TC}},
        network::InfiniteSquareNetwork,
        alg::BoundaryMPSAlgorithm;
        env0::Tuple{Matrix, Matrix} = initialize_mps_environments(
            randn, scalartype(first(mps0)), first(mps0), first(mps0), network; mixed = false
        ),
    ) where {TE <: EdgeTensor, TC <: CornerTensor}
    AL0, C0 = mps0
    mps, envs, info = leading_boundary(
        multiline_mps(AL0, C0), network_mpo(network), alg.alg, multiline_environments(env0...)
    )
    ϵ = convergence_measure(info)
    AL, AR, C = mps_tensors(mps)
    GL, GR = environment_tensors(envs)
    # diagonalize C for convenience
    AL, AR, C, GL, GR = diagonalize_center(AL, AR, C, GL, GR)
    # but still pretend C is non-diagonal, and complex for a complex network (required to make
    # the derivatives work)
    C = map(TensorMap, C)
    if real(scalartype(network)) != scalartype(network)
        C = map(complex, C)
    end
    return (AL, AR, C), (GL, GR), ϵ
end

# asymmetric boundary MPS contraction: a top and a bottom boundary MPS, and their mixed environments
function MPSKit.leading_boundary(env0::BoundaryMPSEnv, network::InfiniteSquareNetwork, alg::BoundaryMPS)
    alg.alg_env isa Arnoldi ||
        throw(ArgumentError("BoundaryMPS requires an eigensolver that can handle non-hermitian transfer operators, e.g., Arnoldi."))

    ALb0′, _, Cb0′, GLb0′, GRb0′ = _bottom(env0)

    # the top boundary MPS, and the bottom one as the top boundary MPS of the rotated network
    (ALt, ARt, Ct), (GLt, GRt), ϵt = top_leading_boundary((env0.ALt, env0.Ct), network, alg; env0 = (env0.GLt, env0.GRt))
    (ALb′, ARb′, Cb′), (GLb′, GRb′), ϵb = top_leading_boundary((ALb0′, Cb0′), bottom_network(network), alg; env0 = (GLb0′, GRb0′))
    ALb, ARb, Cb, GLb, GRb = rotate_bottom((ALb′, ARb′, Cb′, GLb′, GRb′))

    # the mixed environments
    GLm, GRm = mixed_mps_environments(ALt, ARt, Ct, ALb, ARb, Cb, network, alg.alg_env, Arnoldi(), env0.GLm, env0.GRm)

    env = BoundaryMPSEnv(ALt, ARt, Ct, GLt, GRt, ALb, ARb, Cb, GLb, GRb, GLm, GRm)
    ϵ = max(ϵt, ϵb)
    info = (; converged = ϵ < _tol(alg), convergence_error = ϵ, contraction_metrics = (;), N = network_value(network, env))
    return env, info
end

# symmetric boundary MPS contraction: a single boundary MPS of a single-site unit cell
function MPSKit.leading_boundary(env0::C4vBoundaryMPSEnv, network::InfiniteSquareNetwork, alg::SymmetricBoundaryMPS)
    @assert length(network) == 1 "No symmetric boundary MPS for larger unit cells"
    AL0, _, C0, GL0, GR0 = _c4v_matrices(env0)
    (AL, AR, C), (GL, GR), ϵ = top_leading_boundary((AL0, C0), network, alg; env0 = (GL0, GR0))
    env = _c4v_env(AL, AR, C, GL, GR)
    info = (; converged = ϵ < _tol(alg), convergence_error = ϵ, contraction_metrics = (;), N = network_value(network, env))
    return env, info
end

# (separate methods, since `symmetric/contractions.jl` has a generic one for `SymmetricBoundaryMPS`)
leading_boundary(env0::BoundaryMPSEnv, state, alg::BoundaryMPS) = leading_boundary(env0, InfiniteSquareNetwork(state), alg)
function leading_boundary(env0::C4vBoundaryMPSEnv, state, alg::SymmetricBoundaryMPS)
    return leading_boundary(env0, InfiniteSquareNetwork(state), alg)
end
