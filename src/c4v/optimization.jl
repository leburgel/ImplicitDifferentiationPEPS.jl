function _gauge_fix_c4v_projector(::C4vCTMRG{<:C4vEighProjector}, signs, info)
    return info.V * signs[1]'
end
function _gauge_fix_c4v_projector(::C4vCTMRG{<:C4vQRProjector}, signs, info)
    return info.Q * signs[1]'
end

# C4v implicit gradient using characteristic equations
function PEPSKit._rrule(
        gradmode::LinSolver{:implicit},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env₀::CTMRGEnv,
        state,
        alg::C4vCTMRG,
    )
    # run forward computation
    env, = leading_boundary(env₀, state, alg)

    # gauge-fix environment
    alg_fixed = _set_fixed_truncation(alg) # fix spaces during differentiation
    env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(state), env, alg_fixed)
    signs, corner_phases, edge_phases = compute_gauge_fix_gauge(env_conv, env, ScramblingEnvGaugeC4v())
    env_fixed = fix_phases(env_conv, signs, corner_phases, edge_phases)

    # HACK: explicitly keep corner non-diagonal and (possibly) complex
    C, E = env_fixed.corners[1], env_fixed.edges[1]

    # gauge-fix projector accordingly
    U = _gauge_fix_c4v_projector(alg, signs, info)

    # verify that this is a proper fixed-point environment
    check_symmetric_environment(
        state, (C, E), U;
        tol = 5.0e1 * alg.tol, check_gauging_relations = false
    )

    # get the projector nullspace
    UL = left_null(U)

    # instantiate the dummy variables
    u = zeros(scalartype(U), MPSKit._lastspace(UL)' ← MPSKit._lastspace(U)')

    # initialize the partial pullbacks of the characteristic equations
    F = generate_symmetric_characteristic_equation(C, E, U, UL)

    # check if characteristic equations are actually satisfied
    FS = F(state, C, E, u)
    F_nrms = norm.(FS) # left and right gauging equations fail here
    any(F_nrms .> 1.0e2 * alg.tol)  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    _, c4v_env_vjp = rrule_via_ad(config, CTMRGEnv, C, E)

    # get the partial gradients of the characteristic equations
    _, F_vjp = rrule_via_ad(config, F, state, C, E, u)
    vjp_env(x) = F_vjp(x)[3:end] # environment and isometry pullback
    vjp_state(x) = F_vjp(x)[2] # state pullback

    function leading_boundary_characteristic_pullback((_Δenv, _Δinfo))
        Δenv, Δinfo = unthunk(_Δenv), unthunk(_Δinfo)

        # accumulate adjoints from all corners & edges through _c4v_env constructor
        _, ΔC, ΔE = c4v_env_vjp(Δenv)

        # apply Hermitian projectors to edge and corner cotangents
        ΔE = project_hermitian(ΔE)
        ΔC = project_hermitian(ΔC)

        # U and V should have zero cotangents
        ΔU = isa(Δinfo.U, AbstractZero) ? zerovector(U) : unthunk(Δinfo.U)
        Δu = UL' * ΔU
        norm(Δu) < 1.0e4 * alg.tol || @warn "Nonzero Δu cotangent: norm(Δu)=$(norm(Δu))"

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

        Δself, Δenv₀, Δalg = NoTangent(), ZeroTangent(), NoTangent()

        return Δself, Δenv₀, Δstate, Δalg
    end

    # HACK: return gauge-fixed environment with potentially non-diagonal and complex corners
    # this ensures that backpropagation through any subsequent observable evaluations will
    # give non-diagonal and complex corner adjoints, which is required for root
    # differentiation to work here
    # NOTE: this very bad practice, since the return type here is manifestly different from
    # what you would get from a regular forward run without differentiation
    return (env_fixed, info), leading_boundary_characteristic_pullback
end

function PEPSKit._rrule(
        gradmode::LinSolver{:implicit_expanded},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env₀::CTMRGEnv,
        state,
        alg::C4vCTMRG,
    )
    # run forward computation
    env, = leading_boundary(env₀, state, alg)

    # gauge-fix environment
    alg_fixed = _set_fixed_truncation(alg) # fix spaces during differentiation
    env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(state), env, alg_fixed)
    signs, corner_phases, edge_phases = compute_gauge_fix_gauge(env_conv, env, ScramblingEnvGaugeC4v())
    env_fixed = fix_phases(env_conv, signs, corner_phases, edge_phases)

    # HACK: explicitly keep corner non-diagonal and (possibly) complex
    C, E = env_fixed.corners[1], env_fixed.edges[1]

    # gauge-fix projector accordingly
    U = _gauge_fix_c4v_projector(alg, signs, info)

    # verify that this is a proper fixed-point environment
    check_symmetric_environment(
        state, (C, E), U;
        tol = 5.0e1 * alg.tol, check_gauging_relations = false
    )

    # get the projector nullspace
    UL = left_null(U)

    # instantiate the dummy variables
    u = zeros(scalartype(U), MPSKit._lastspace(UL)' ← MPSKit._lastspace(U)')
    v = zeros(scalartype(U), MPSKit._firstspace(U) ← MPSKit._lastspace(UL)')

    # initialize the partial pullbacks of the characteristic equations
    F = generate_expanded_symmetric_characteristic_equation(C, E, U, UL)

    # check if characteristic equations are actually satisfied
    FS = F(state, C, E, u, v)
    F_nrms = norm.(FS) # left and right gauging equations fail here
    any(F_nrms .> 1.0e2 * alg.tol)  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    _, c4v_env_vjp = rrule_via_ad(config, CTMRGEnv, C, E)

    # get the partial gradients of the characteristic equations
    _, F_vjp = rrule_via_ad(config, F, state, C, E, u, v)
    vjp_env(x) = F_vjp(x)[3:end] # environment and isometry pullback
    vjp_state(x) = F_vjp(x)[2] # state pullback

    function leading_boundary_characteristic_pullback((_Δenv, _Δinfo))
        Δenv, Δinfo = unthunk(_Δenv), unthunk(_Δinfo)

        # accumulate adjoints from all corners & edges through _c4v_env constructor
        _, ΔC, ΔE = c4v_env_vjp(Δenv)

        # apply Hermitian projectors to edge and corner cotangents
        ΔE = project_hermitian(ΔE)
        ΔC = project_hermitian(ΔC)

        # U and V should have zero cotangents
        ΔU = isa(Δinfo.U, AbstractZero) ? zerovector(U) : unthunk(Δinfo.U)
        Δu = UL' * ΔU
        norm(Δu) < 1.0e4 * alg.tol || @warn "Nonzero Δu cotangent: norm(Δu)=$(norm(Δu))"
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

        Δself, Δenv₀, Δalg = NoTangent(), ZeroTangent(), NoTangent()

        return Δself, Δenv₀, Δstate, Δalg
    end

    # HACK: return gauge-fixed environment with potentially non-diagonal and complex corners
    # this ensures that backpropagation through any subsequent observable evaluations will
    # give non-diagonal and complex corner adjoints, which is required for root
    # differentiation to work here
    # NOTE: this very bad practice, since the return type here is manifestly different from
    # what you would get from a regular forward run without differentiation
    return (env_fixed, info), leading_boundary_characteristic_pullback
end
