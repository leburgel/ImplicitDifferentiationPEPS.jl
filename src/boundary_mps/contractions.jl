#
# Initialize a boundary MPS environment
#

## Asymmetric

# allow constructing environments for implicitly defined contractible networks
function boundary_mps_environment(state::Union{InfinitePartitionFunction, InfinitePEPS}, args...)
    return boundary_mps_environment(InfiniteSquareNetwork(state), args...)
end
function boundary_mps_environment(
        T, state::Union{InfinitePartitionFunction, InfinitePEPS}, args...
    )
    return boundary_mps_environment(T, InfiniteSquareNetwork(state), args...)
end

# fill in default eltype and data initializer
function boundary_mps_environment(network::InfiniteSquareNetwork, chi::ElementarySpace)
    return boundary_mps_environment(scalartype(network), network, chi)
end

# actual constructor
function boundary_mps_environment(
        ::Type{T}, network::InfiniteSquareNetwork, chi::ElementarySpace
    ) where {T}
    @assert size(network) == (1, 1) "Currently only single-site unit cells are supported."
    P = network[1, 1] # hardcoded to single-site unit cell for now
    Pr = _rot180_localsandwich(P)
    # initialize tensors by initializing actual MPS, improves stability
    At = randn(T, chi ⊗ _elementwise_dual(north_virtualspace(P)) ← chi)
    mps_top = InfiniteMPS([At])
    ALt = only(mps_top.AL)
    ARt = only(mps_top.AR)
    Ct = only(mps_top.C)
    Ab = randn(T, chi ⊗ _elementwise_dual(south_virtualspace(P)) ← chi)
    mps_bot = InfiniteMPS([Ab])
    ALb = only(mps_bot.AL)
    ARb = only(mps_bot.AR)
    Cb = only(mps_bot.C)
    GL = initialize_left_environment(ALt, ARb, P; conj_bot = false)
    GR = initialize_right_environment(ARt, ALb, P; conj_bot = false)
    GLt = initialize_left_environment(ALt, ALt, P; conj_bot = true)
    GRt = initialize_right_environment(ARt, ARt, P; conj_bot = true)
    GLb = initialize_left_environment(ALb, ALb, Pr; conj_bot = true)
    GRb = initialize_right_environment(ARb, ARb, Pr; conj_bot = true)

    return (ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, GLt, GRt, GLb, GRb)
end

function PEPSKit.update!(
        env::BoundaryMPSEnv{TC, TE},
        env´::BoundaryMPSEnv{TC, TE}
    ) where {TC, TE}
    copy!.(env, env´)
    return env
end

## Symmetric

# allow constructing environments for implicitly defined contractible networks
function symmetric_boundary_mps_environment(state::Union{InfinitePartitionFunction, InfinitePEPS}, args...)
    return symmetric_boundary_mps_environment(InfiniteSquareNetwork(state), args...)
end
function symmetric_boundary_mps_environment(
        T, state::Union{InfinitePartitionFunction, InfinitePEPS}, args...
    )
    return symmetric_boundary_mps_environment(f, T, InfiniteSquareNetwork(state), args...)
end

# fill in default eltype and data initializer
function symmetric_boundary_mps_environment(network::InfiniteSquareNetwork, chi::ElementarySpace)
    return symmetric_boundary_mps_environment(scalartype(network), network, chi)
end

# actual constructor
function symmetric_boundary_mps_environment(
        ::Type{T}, network::InfiniteSquareNetwork, chi::ElementarySpace
    ) where {T}
    @assert size(network) == (1, 1) "Currently only single-site unit cells are supported."
    P = network[1, 1] # hardcoded to single-site unit cell for now
    # initialize tensors by initializing actual MPS, improves stability
    A = randn(T, chi ⊗ _elementwise_dual(north_virtualspace(P)) ← chi)
    mps = InfiniteMPS([A])
    AL = only(mps.AL)
    AR = only(mps.AR)
    C = only(mps.C)
    GL = initialize_left_environment(AL, AL, P; conj_bot = true)
    GR = initialize_right_environment(AR, AR, P; conj_bot = true)

    return (AL, AR, C, GL, GR)
end

function PEPSKit.update!(
        env::SymmetricBoundaryMPSEnv{TC, TE},
        env´::SymmetricBoundaryMPSEnv{TC, TE}
    ) where {TC, TE}
    copy!.(env, env´)
    return env
end

function initialize_mps_environments(
        AL0::EdgeTensor, network::InfiniteSquareNetwork
    )
    O = network[1, 1] # hardcoded to single-site unit cell for now
    GL0 = initialize_left_environment(AL0, AL0, O; conj_bot = true)
    GR0 = initialize_right_environment(AL0, AL0, O; conj_bot = true)
    return (GL0, GR0)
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

_alg_or_nt(::Type{CTMRGAlgorithm}, alg::A) where {A <: BoundaryMPS} = alg

const BoundaryMPSAlgorithm = Union{BoundaryMPS, SymmetricBoundaryMPS}

#
# Contraction algorithms
#

function top_leading_boundary(
        ALC0::Tuple{TE, TC},
        network::InfiniteSquareNetwork,
        alg::BoundaryMPSAlgorithm;
        env0::Tuple{TE, TE} = initialize_mps_environments(ALC0[1], network),
    ) where {TE <: EdgeTensor, TC <: CornerTensor}
    AL0, C0 = ALC0
    mps0 = InfiniteMPS([AL0], C0)
    env0 = MPSKit.InfiniteEnvironments(PeriodicVector([env0[1]]), PeriodicVector([env0[2]]))
    mpo = InfiniteMPO(unitcell(network)[1, :])
    mps, env, ϵ = leading_boundary(mps0, mpo, alg.alg, env0)
    AL = only(mps.AL)
    AR = only(mps.AR)
    C = only(mps.C)
    GL = only(env.GLs)
    GR = only(env.GRs)
    # diagonalize C for convenience
    AL, AR, C, GL, GR = diagonalize_center(AL, AR, C, GL, GR)
    # but still pretend C is non-diagonal
    C = TensorMap(C)

    if real(scalartype(network)) != scalartype(network)
        # complex network, complex things, required to make the derivatives work...
        C = complex(C)
    end

    return (AL, AR, C), (GL, GR), ϵ
end

function bottom_leading_boundary(
        ALC0::Tuple{TE, TC},
        network::InfiniteSquareNetwork,
        alg::BoundaryMPSAlgorithm;
        env0::Tuple{TE, TE} = initialize_mps_environments(ALC0[1], rot180(network)),
    ) where {TE <: EdgeTensor, TC <: CornerTensor}
    AL0, C0 = ALC0
    # TODO: would have to reverse the inputs for multisite unit cells
    (AL, AR, C), (GL, GR), ϵ = top_leading_boundary((AL0, C0), rot180(network), alg; env0)
    # TODO: would have to reverse all of the outputs for multisite unit cells
    return (AL, AR, C), (GL, GR), ϵ
end

function top_and_bottom_leading_boundary(
        ALtCtALbCb0::Tuple{TE, TC, TE, TC},
        network::InfiniteSquareNetwork,
        alg::BoundaryMPSAlgorithm;
        env_top0::Tuple{TE, TE} = initialize_mps_environments(ALtCtALbCb0[1], network),
        env_bot0::Tuple{TE, TE} = initialize_mps_environments(ALtCtALbCb0[3], rot180(network)),
    ) where {TE <: EdgeTensor, TC <: CornerTensor}
    ALt0, Ct0, ALb0, Cb0 = ALtCtALbCb0
    (ALt, ARt, Ct), env_top, ϵt = top_leading_boundary((ALt0, Ct0), network, alg; env0 = env_top0)
    (ALb, ARb, Cb), env_bot, ϵb = bottom_leading_boundary((ALb0, Cb0), network, alg; env0 = env_bot0)
    return (ALt, ARt, Ct, ALb, ARb, Cb), env_top, env_bot, max(ϵt, ϵb)
end

function get_mixed_environments(
        (ALt, ARt, Ct, ALb, ARb, Cb)::Tuple{TE, TE, TC, TE, TE, TC},
        (GL0, GR0)::Tuple{TE, TE},
        network::InfiniteSquareNetwork,
        alg::BoundaryMPSAlgorithm;
        alg_rrule = Arnoldi() # TODO: set this up properly
    ) where {TE <: EdgeTensor, TC <: CornerTensor}
    GL, GR = mixed_mps_environments(
        ALt, ARt, Ct,
        ALb, ARb, Cb,
        network,
        alg.alg_env, alg_rrule,
        GL0, GR0,
    )
    return GL, GR
end

# asymmetric boundary MPS contraction: double MPO leading boundary
function MPSKit.leading_boundary(
        env0::BoundaryMPSEnv,
        network::InfiniteSquareNetwork,
        alg::BoundaryMPS,
    )

    @assert size(network) == (1, 1) "Currently only single-site unit cells are supported..."

    alg.alg_env isa Arnoldi ||
        throw(ArgumentError("BoundaryMPS requires an eigensolver that can handle non-hermitian transfer operators, e.g., Arnoldi."))

    # step 0: unpack the initial environment
    ALt0, ARt0, Ct0, ALb0, ARb0, Cb0, GL0, GR0, GLt0, GRt0, GLb0, GRb0 = env0

    # step 1 & 2: compute the top and bottom boundary MPS
    (ALt, ARt, Ct, ALb, ARb, Cb), (GLt, GRt), (GLb, GRb), ϵ = top_and_bottom_leading_boundary(
        (ALt0, Ct0, ARb0, Cb0), network, alg; env_top0 = (GLt0, GRt0), env_bot0 = (GLb0, GRb0)
    )

    # step 3: compute the left and right environments
    GL, GR = get_mixed_environments((ALt, ARt, Ct, ALb, ARb, Cb), (GL0, GR0), network, alg)

    # step 4: pack into boundary MPS environment form
    env = (ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, GLt, GRt, GLb, GRb)

    # step 5: get the network value
    N = network_value(network, env)

    # collect info
    converged = ϵ < _tol(alg)
    info = (;
        converged,
        convergence_error = ϵ,
        contraction_metrics = (;),
        N,
    )

    return env, info
end
function leading_boundary(env0::BoundaryMPSEnv, state, alg::BoundaryMPS)
    return leading_boundary(env0, InfiniteSquareNetwork(state), alg)
end

function MPSKit.leading_boundary(
        env0::SymmetricBoundaryMPSEnv, network::InfiniteSquareNetwork, alg::SymmetricBoundaryMPS
    )
    @assert length(network) == 1 "No symmetric boundary MPS for larger unit cells"

    # step 0: unpack the initial environment
    AL0, AR0, C0, GL0, GR0 = env0

    # step 1: compute the top boundary MPS
    (AL, AR, C), (GL, GR), ϵt = top_leading_boundary((AL0, C0), network, alg; env0 = (GL0, GR0))
    env = (AL, AR, C, GL, GR)

    # step 2: get the network value
    N = network_value(network, env)

    # collect info
    converged = ϵt < _tol(alg)
    info = (;
        converged,
        convergence_error = ϵt,
        contraction_metrics = (;),
        N,
    )

    return env, info
end
function leading_boundary(env::SymmetricBoundaryMPSEnv, state, alg::SymmetricBoundaryMPS)
    return leading_boundary(env::SymmetricBoundaryMPSEnv, InfiniteSquareNetwork(state), alg)
end
