#
# Optimization for symmetric contraction methods
#

function _rrule(
        gradmode::LinSolver{:implicit},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::SymmetricEnv,
        state,
        alg::SymmetricContractionAlgorithm,
    )

    env, info = leading_boundary(env0, state, alg)
    C, E = env
    U = info.U

    # verify that this is a proper environment
    n = InfiniteSquareNetwork(state)
    check_symmetric_environment(n, env, U; tol = 1.0e2 * _tol(alg))

    # get the projector nullspace
    UL = left_null(U)

    # instantiate the dummy variables
    u = zeros(scalartype(U), MPSKit._lastspace(UL)' ← MPSKit._lastspace(U)')

    # initialize the partial pullbacks of the characteristic equations
    F = generate_symmetric_characteristic_equation(C, E, U, UL)

    # check if characteristic equations are actually satisfied
    FS = F(state, C, E, u)
    F_nrms = norm.(FS) # maybe the last two are not good?
    any(F_nrms .> 1.0e2 * _tol(alg))  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the characteristic equations

    # start from the full automatic pullback
    _, F_vjp = rrule_via_ad(config, F, state, C, E, u)

    # restrict to the pure environment pullback, with pre- and post-projections
    vjp_env(x) = F_vjp(x)[3:end]

    # restrict to state pullback
    vjp_state(x) = F_vjp(x)[2]

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        Δenv, Δinfo = unthunk.(Δx_)
        ΔC, ΔE = unthunk.(Δenv)
        ΔU = isa(Δinfo.U, AbstractZero) ? zerovector(U) : unthunk(Δinfo.U)

        # apply Hermitian projectors to edge and corner cotangents
        ΔE = project_hermitian(ΔE)
        ΔC = project_hermitian(ΔC)

        # get (unused) cotangents
        Δu = UL' * ΔU
        norm(Δu) < 1.0e4 * _tol(alg) || @warn "Nonzero Δu cotangent: norm(Δu)=$(norm(Δu))"

        # solve linear problem to invert environment pullback
        Δb = (ΔC, ΔE, Δu)
        Δa, info = reallinsolve(vjp_env, Δb, Δb, gradmode.solver_alg)
        if gradmode.solver_alg.verbosity > 0 && info.converged != 1
            @warn(
                "implicit gradient computation reached maximal number of iterations:", info
            )
        end
        # check if the linear problem actually converged
        linres = add(Δb, vjp_env(Δa), -1)
        if norm(linres) > 1.0e2 * gradmode.solver_alg.tol
            msg = "implicit gradient computation did not actually converge:"
            msg *= "\n  ‖ b - A x ‖ = $(norm(linres))"
            @warn msg
        end

        # then plug it into the state pullback to get the state cotangent
        Δstate = (-1) * vjp_state(Δa)

        # TODO: enforce symmetries on the resuting state cotangent?
        Δstate = project_symmetric!(Δstate)

        return Δself, Δenv₀, Δstate, Δalg
    end

    return ((C, E), info), leading_boundary_pullback
end

function _rrule(
        gradmode::LinSolver{:implicit_expanded},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::SymmetricEnv,
        state,
        alg::SymmetricContractionAlgorithm,
    )

    env, info = leading_boundary(env0, state, alg)
    C, E = env
    U = info.U

    # verify that this is a proper environment
    n = InfiniteSquareNetwork(state)
    check_symmetric_environment(n, env, U; tol = 1.0e2 * _tol(alg))

    # get the projector nullspace
    UL = left_null(U)

    # instantiate the dummy variables
    u = zeros(scalartype(U), MPSKit._lastspace(UL)' ← MPSKit._lastspace(U)')
    v = zeros(scalartype(U), MPSKit._firstspace(U) ← MPSKit._lastspace(UL)')

    # initialize the partial pullbacks of the characteristic equations
    F = generate_expanded_symmetric_characteristic_equation(C, E, U, UL)

    # check if characteristic equations are actually satisfied
    FS = F(state, C, E, u, v)
    F_nrms = norm.(FS) # maybe the last two are not good?
    any(F_nrms .> 1.0e2 * _tol(alg))  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the characteristic equations

    # start from the full automatic pullback
    _, F_vjp = rrule_via_ad(config, F, state, C, E, u, v)

    # restrict to the pure environment pullback, with pre- and post-projections
    vjp_env(x) = F_vjp(x)[3:end]

    # restrict to state pullback
    vjp_state(x) = F_vjp(x)[2]

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        Δenv, Δinfo = unthunk.(Δx_)
        ΔC, ΔE = unthunk.(Δenv)
        ΔU = isa(Δinfo.U, AbstractZero) ? zerovector(U) : unthunk(Δinfo.U)

        # apply Hermitian projectors to edge and corner cotangents
        ΔE = project_hermitian(ΔE)
        ΔC = project_hermitian(ΔC)

        # get (unused) cotangents
        Δu = UL' * ΔU
        norm(Δu) < 1.0e4 * _tol(alg) || @warn "Nonzero Δu cotangent: norm(Δu)=$(norm(Δu))"
        Δv = Δu'

        # solve linear problem to invert environment pullback
        Δb = (ΔC, ΔE, Δu, Δv)
        Δa, info = reallinsolve(vjp_env, Δb, Δb, gradmode.solver_alg)
        if gradmode.solver_alg.verbosity > 0 && info.converged != 1
            @warn(
                "implicit gradient computation reached maximal number of iterations:", info
            )
        end
        # check if the linear problem actually converged
        linres = add(Δb, vjp_env(Δa), -1)
        if norm(linres) > 1.0e2 * gradmode.solver_alg.tol
            msg = "implicit gradient computation did not actually converge:"
            msg *= "\n  ‖ b - A x ‖ = $(norm(linres))"
            @warn msg
        end

        # then plug it into the state pullback to get the state cotangent
        Δstate = (-1) * vjp_state(Δa)

        # TODO: enforce symmetries on the resuting state cotangent?
        Δstate = project_symmetric!(Δstate)

        return Δself, Δenv₀, Δstate, Δalg
    end

    return ((C, E), info), leading_boundary_pullback
end
