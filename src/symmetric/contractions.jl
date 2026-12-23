#
# Initialize a symmetric environment
#

# allow constructing environments for implicitly defined contractible networks
function symmetric_environment(state::Union{InfinitePartitionFunction, InfinitePEPS}, args...)
    return symmetric_environment(InfiniteSquareNetwork(state), args...)
end
function symmetric_environment(
        f, T, state::Union{InfinitePartitionFunction, InfinitePEPS}, args...
    )
    return symmetric_environment(f, T, InfiniteSquareNetwork(state), args...)
end

# fill in default eltype and data initializer
function symmetric_environment(network::InfiniteSquareNetwork, chi::ElementarySpace)
    return symmetric_environment(randn, scalartype(network), network, chi)
end

# actual constructor
function symmetric_environment(
        f, ::Type{T}, network::InfiniteSquareNetwork, chi::ElementarySpace
    ) where {T}
    @assert size(network) == (1, 1) "Currently only single-site unit cells are supported."
    P = network[1, 1] # hardcoded to single-site unit cell for now
    # initialize tensors
    C = f(T, chi ← chi)
    E = f(T, chi ⊗ _elementwise_dual(north_virtualspace(P)) ← chi)
    # and make sure they're Hermitian
    C = project_hermitian(C)
    E = project_hermitian(E)

    return C, E
end

function PEPSKit.update!(
        (C, E)::SymmetricEnv{TC, TE}, (C´, E´)::SymmetricEnv{TC, TE}
    ) where {TC, TE}
    copy!(C, C´)
    copy!(E, E´)
    return (C, E)
end

#
# Algorithm definitions
#

abstract type SymmetricContractionAlgorithm{TB} end

struct SymmetricPullingThrough{TP <: PullingThrough} <: SymmetricContractionAlgorithm{TP}
    alg::TP
end
SymmetricPullingThrough(; kwargs...) = SymmetricPullingThrough(PullingThrough(; kwargs...))
# TODO: make this a bit lighter...
struct SymmetricBoundaryMPS{TB} <: SymmetricContractionAlgorithm{TB}
    alg::TB
end
function SymmetricBoundaryMPS(;
        tol = MPSKit.Defaults.tol,
        maxiter = MPSKit.Defaults.maxiter,
        verbosity = MPSKit.Defaults.verbosity,
        alg_gauge = MPSKit.Defaults.alg_gauge(),
        alg_eigsolve = MPSKit.Defaults.alg_eigsolve(;
            ishermitian = false, tol = 1.0e-2 * tol, tol_factor = Defaults.eigs_tolfactor, Defaults.dynamic_tols
        ), # TODO: decide whether we want hermitian or not here...
        alg_environments = MPSKit.Defaults.alg_environments(),
        finalize = MPSKit.Defaults._finalize
    )
    # TODO: add convenient boundary algorithm selection
    alg = VUMPS(;
        tol, maxiter, verbosity, alg_gauge, alg_eigsolve, alg_environments, finalize
    )
    return SymmetricBoundaryMPS(alg)
end

struct SymmetricCTMRG{TC <: C4vCTMRG} <: SymmetricContractionAlgorithm{TC}
    alg::TC
end
SymmetricCTMRG(; kwargs...) = SymmetricCTMRG(C4vCTMRG(; kwargs...))

_tol(alg::SymmetricContractionAlgorithm) = alg.alg.tol
_tol(alg::SymmetricContractionAlgorithm{<:MPSKit.GradientGrassmann}) = alg.alg.method.gradtol

# PEPSKit's optimization reads the tolerance of the boundary algorithm as `alg.tol`
function Base.getproperty(alg::SymmetricContractionAlgorithm, s::Symbol)
    return s === :tol ? _tol(alg) : getfield(alg, s)
end

_alg_or_nt(::Type{CTMRGAlgorithm}, alg::A) where {A <: SymmetricContractionAlgorithm} = alg

#
# Contraction algorithms
#

function MPSKit.leading_boundary(
        env0::SymmetricEnv,
        network::InfiniteSquareNetwork,
        alg::SymmetricPullingThrough,
    )

    C0, E0 = env0

    @assert size(network) == (1, 1) "Currently only single-site unit cells are supported..."

    # run the iterative algorithm
    pt_env0 = PullingThroughEnv(E0, physical_flip(E0); LN = C0, RW = C0)
    pt_env, info = leading_boundary(pt_env0, network, alg.alg)

    # gauge-fix and symmetrize
    C, E, U = symmetrize_pulling_through_environment(pt_env)

    abs(imag(info.N)) > _tol(alg) && @warn "Eigenvalue is not real: $(imag(info.N))"
    N = real(info.N)

    # pretend C is non-diagonal
    C = TensorMap(C)
    if real(scalartype(network)) != scalartype(network)
        # complex network, complex things, required to make the derivatives work...
        C = complex(C)
        N = complex(N)
    end

    info = (;
        converged = info.converged,
        convergence_error = info.convergence_error,
        contraction_metrics = info.contraction_metrics,
        U,
        N,
    )

    return (C, E), info
end
function leading_boundary(env0::SymmetricEnv, state, alg::SymmetricPullingThrough)
    return leading_boundary(env0, InfiniteSquareNetwork(state), alg)
end

function MPSKit.leading_boundary(
        env0::SymmetricEnv, network::InfiniteSquareNetwork, alg::SymmetricBoundaryMPS
    )
    @assert length(network) == 1 "No symmetric boundary MPS contraction for larger unit cells"

    C0, E0 = env0

    # convert to MPSKit.jl language
    psi0 = InfiniteMPS([E0])
    env0 = MPSKit.InfiniteEnvironments(
        MPSKit.PeriodicArray([physical_flip(E0)]), MPSKit.PeriodicArray([E0])
    )
    O = InfiniteMPO(unitcell(network)[1, :])

    # use the pre-defined leading boundary
    psi, env, info = leading_boundary(psi0, O, alg.alg, env0)
    ϵ = convergence_measure(info)

    # check the eigenvalue
    N = expectation_value(psi, O, env)
    abs(imag(N)) > _tol(alg) && @warn "Eigenvalue is not real: $(imag(N))"
    N = real(N)

    # convert to custom environment language
    AL = only(psi.AL)
    AR = only(psi.AR)
    C = only(psi.C)
    GL = only(env.GLs)
    GR = only(env.GRs)

    # double check to see if the environment makes sense
    check_top_boundary_mps_environment(network, (AL, AR, C, GL, GR), N; tol = _tol(alg))

    # convert to symmetric contraction environment
    C, E, U = symmetrize_boundary_mps_environment(AL, AR, C, GL, GR)

    # pretend C is non-diagonal
    C = TensorMap(C)
    if real(scalartype(network)) != scalartype(network)
        # complex network, complex things, required to make the derivatives work...
        C = complex(C)
        N = complex(N)
    end

    converged = ϵ < _tol(alg)
    info = (;
        converged,
        convergence_error = ϵ,
        contraction_metrics = (;),
        U,
        N,
    )

    return (C, E), info
end
function leading_boundary(env, state, alg::SymmetricBoundaryMPS)
    return leading_boundary(env, InfiniteSquareNetwork(state), alg)
end

# handle possibly diagonal and real corners
_maybe_tensormap(x) = x
_maybe_tensormap(x::DiagonalTensorMap) = TensorMap(x)
_maybe_complex(x) = x
_maybe_complex(x::AbstractTensorMap{<:Real}) = complex(x)

function MPSKit.leading_boundary(
        env0::SymmetricEnv,
        network::InfiniteSquareNetwork,
        alg::SymmetricCTMRG,
    )
    @assert size(network) == (1, 1) "Currently only single-site unit cells are supported..."

    C0, E0 = env0

    # just the normal forward CTMRG algorithm
    ctm_env0 = C4vCTMRGEnv(C0, E0)
    ctm_env, info = leading_boundary(ctm_env0, network, alg.alg)

    # extract corners and edges
    C = ctm_env.corners[1, 1, 1]
    E = ctm_env.edges[1, 1, 1]

    # get the eigenvalue
    N = network_value(network, ctm_env)
    abs(imag(N)) > _tol(alg) && @warn "Eigenvalue is not real: $(imag(N))"
    N = real(N)

    # gauge fix projector
    allocator = PEPSKit.scheduler_allocator(network)
    ctm_env´, iter_info = ctmrg_iteration(network, ctm_env, PEPSKit.fix_spaces(alg.alg, ctm_env), allocator)
    signs, = compute_gauge_fix_gauge(ctm_env´, ctm_env, ScramblingEnvGauge(), allocator)
    U = iter_info.V * signs[1]'
    # also fix the global phase to satisfy gauging relations between C, E and U
    λ = dot(C, MPSKit.transfer_left(C, E, U))
    ϕ = angle(λ)
    U *= exp(im * ϕ)

    # HACK: pretend C is non-diagonal and (possibly) complex
    C = _maybe_tensormap(C)
    if real(scalartype(network)) != scalartype(network)
        # complex network, complex things, required to make the derivatives work...
        C = _maybe_complex(C)
        N = complex(N)
    end

    info = (;
        converged = info.converged,
        contraction_metrics = info.contraction_metrics,
        convergence_error = info.convergence_error,
        U,
        N,
    )

    return (C, E), info
end
function leading_boundary(env, state, alg::SymmetricCTMRG)
    return leading_boundary(env, InfiniteSquareNetwork(state), alg)
end
