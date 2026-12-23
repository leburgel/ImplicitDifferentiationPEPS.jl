"""
    PullingThrough

Pulling-through contraction algorithm.
"""
@kwdef struct PullingThrough{F}
    tol::Float64 = Defaults.pt_tol
    maxiter::Int = Defaults.pt_maxiter
    miniter::Int = Defaults.pt_miniter
    verbosity::Int = Defaults.pt_verbosity
    finalize::F = Defaults._finalize

    dynamic_tols::Bool = Defaults.dynamic_tols
    alg_gauge = Defaults.pt_alg_gauge(; dynamic_tols)
    alg_eigsolve = MPSKit.Defaults.alg_eigsolve(;
        ishermitian = false, tol = 1.0e-14, tol_factor = Defaults.eigs_tolfactor, dynamic_tols
    )
end

#
# Iterative contraction routine
#

"""
    pulling_through_update(state, env, alg::PullingThrough) -> env′, info

Perform a single pulling through iteration.
"""
function pulling_through_update(
        network::InfiniteSquareNetwork, env::PullingThroughEnv, alg_eigsolve, alg_gauge
    )
    # update west
    env = gauge_north(env, alg_gauge)
    _, W_next = MPSKit.fixedpoint(env.W, :LM, alg_eigsolve) do x
        return transfer_west(x, env.NL, network[1, 1])
    end
    @reset env.W = W_next
    # @reset env.W = normalize_mps(W_next)

    # update north
    env = gauge_west(env, alg_gauge)
    λ, N_next = MPSKit.fixedpoint(env.N, :LM, alg_eigsolve) do x
        return transfer_north(x, env.WR, network[1, 1])
    end
    @reset env.N = N_next
    # @reset env.N = normalize_mps(N_next)

    return env, λ
end

"""
    leading_boundary(env, state, alg::PullingThrough)

Converge a northwest pulling through corner for a given state.
"""
function leading_boundary(
        envinit::PullingThroughEnv, network::InfiniteSquareNetwork, alg::PullingThrough
    )
    ϵ::Float64 = calc_convergence(envinit)
    N = 0.0
    env = deepcopy(envinit)
    log = ignore_derivatives(() -> MPSKit.IterLog("PT"))

    return with_verbosity(; alg.verbosity) do
        pt_loginit!(log, ϵ, N)
        converged = false
        for iter in 1:(alg.maxiter)
            alg_eigsolve = adapt_solver(alg.alg_eigsolve; iter, g_global = ϵ)
            alg_gauge = adapt_solver(alg.alg_gauge; iter, g_global = ϵ)

            env, N = pulling_through_update(network, env, alg_eigsolve, alg_gauge)

            ϵ = calc_convergence(env)

            env = alg.finalize(iter, env, network)

            if ϵ <= alg.tol
                pt_logfinish!(log, iter, ϵ, N)
                converged = true
                break
            end
            if iter == alg.maxiter
                pt_logcancel!(log, iter, ϵ, N)
            else
                pt_logiter!(log, iter, ϵ, N)
            end
        end

        # normalize one more time at the end
        @reset env.N = normalize_mps(env.N)
        @reset env.W = normalize_mps(env.W)

        # prepare output
        info = (;
            converged,
            convergence_error = ϵ,
            contraction_metrics = (;),
            N,
        )

        return env, info
    end
end
function leading_boundary(env₀, state, alg::PullingThrough)
    return leading_boundary(env₀, InfiniteSquareNetwork(state), alg)
end

# custom pulling through logging
pt_loginit!(log, ϵ, N) = @log_initialization loginit!(log, ϵ, N)
pt_logiter!(log, iter, ϵ, N) = @log_iteration logiter!(log, iter, ϵ, N)
pt_logfinish!(log, iter, ϵ, N) = @log_convergence logfinish!(log, iter, ϵ, N)
pt_logcancel!(log, iter, ϵ, N) = @log_nonconvergence logcancel!(log, iter, ϵ, N)

@non_differentiable pt_loginit!(args...)
@non_differentiable pt_logiter!(args...)
@non_differentiable pt_logfinish!(args...)
@non_differentiable pt_logcancel!(args...)

"""
    calc_convergence(envs::PullingThroughEnv)

Evaluate convergence measure for the pulling through algorithm as the elementwise difference
of the north and west lef- and right-gauging bond tensors.
"""
function calc_convergence(env::PullingThroughEnv)
    if isnothing(env.LN) || isnothing(env.RW)
        return one(scalartype(env.N))
    else
        return norm(env.LN - env.RW)
    end
end
