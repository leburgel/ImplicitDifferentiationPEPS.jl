#
# Root differentiation for boundary MPS contraction methods
#

"""
    _rrule(
        gradmode::LinSolver{:implicit},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::SymmetricBoundaryMPSEnv,
        state,
        alg::SymmetricBoundaryMPS,
    )

Reverse rule for a boundary MPS contraction of a network with a single-site unit cell and
Hermitian reflection and rotation symmetry.
Uses an implicit differentiation approach based on a single characteristic algebraic
equation which characterizes the convergence of the contraction
algorithm.

See [`generate_boundary_mps_characteristic_equation`](@ref).
"""
function _rrule(
        gradmode::LinSolver{:implicit},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::SymmetricBoundaryMPSEnv,
        state,
        alg::SymmetricBoundaryMPS,
    )

    # just use forward computation as is
    env, info = leading_boundary(env0, state, alg)
    AL, AR, C, GL, GR = env
    N = info.N

    # verify that this is a proper environment
    n = InfiniteSquareNetwork(state)
    check_top_boundary_mps_environment(n, env, N; tol = 1.0e2 * _tol(alg))

    # get the null spaces
    VL = left_null(AL)
    VR = right_null(repartition_right(AR))

    # instantiate the properly parametrized variables
    l = zeros(scalartype(AL), MPSKit._lastspace(VL)' ← MPSKit._lastspace(AL)')
    r = zeros(scalartype(AR), MPSKit._firstspace(AR) ← MPSKit._firstspace(VR))
    c = C
    gl = GL
    gr = GR

    # initialize the partial pullbacks of the characteristic equations
    F = generate_boundary_mps_characteristic_equation(env, (VL, VR))

    # check if characteristic equations are actually satisfied
    FS = F(state, l, r, c, gl, gr)
    F_nrms = norm.(FS)
    any(F_nrms .> 1.0e2 * _tol(alg))  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the characteristic equations

    # start from the full automatic pullback
    _, F_vjp = rrule_via_ad(
        config,
        F,
        state,
        l, r, c, gl, gr,
    )

    # restrict to the pure environment pullback, with pre- and post-projections
    vjp_env(x) = F_vjp(x)[3:end]

    # restrict to state pullback
    vjp_state(x) = F_vjp(x)[2]

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        Δenv, _ = unthunk.(Δx_)
        ΔAL, ΔAR, Δc, Δgl, Δgr = unthunk.(Δenv)

        # get the correct parametrizations
        Δl = VL' * ΔAL
        Δr = repartition_right(ΔAR) * VR'

        # solve linear problem to invert environment pullback
        Δb = (Δl, Δr, Δc, Δgl, Δgr)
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

        # and finally, project to the symmetric subspace
        Δstate = project_symmetric!(Δstate)

        return Δself, Δenv₀, Δstate, Δalg
    end

    return (env, info), leading_boundary_pullback
end

# asymmetric case, pullback of a double top-bottom MPS leading_boundary run
# this one add the mixed environment characteristic equations to the system,
# so uses a system of 12 characteristic equations
"""
    _rrule(
        gradmode::LinSolver{:implicit},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS,
    )

Reverse rule for a boundary MPS contraction of a network with a single-site unit cell and
without spatial symmetries.
Uses an implicit differentiation approach based on a single characteristic algebraic
equation which characterizes the convergence of the contraction
algorithm.

See [`generate_full_boundary_mps_characteristic_equation`](@ref).
"""
function _rrule(
        gradmode::LinSolver{:implicit},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS,
    )

    # just use forward computation as is
    env, info = leading_boundary(env0, state, alg)
    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, GLt, GRt, GLb, GRb = env
    N = info.N

    # verify that this is a proper environment
    n = InfiniteSquareNetwork(state)
    check_boundary_mps_environment(n, env, N; tol = 1.0e2 * _tol(alg))

    # get the null spaces
    VLt = left_null(ALt)
    VRt = right_null(repartition_right(ARt))
    VLb = left_null(ALb)
    VRb = right_null(repartition_right(ARb))

    # instantiate the properly parametrized variables
    lt = zeros(scalartype(ALt), MPSKit._lastspace(VLt)' ← MPSKit._lastspace(ALt)')
    rt = zeros(scalartype(ARt), MPSKit._firstspace(ARt) ← MPSKit._firstspace(VRt))
    lb = zeros(scalartype(ALb), MPSKit._lastspace(VLb)' ← MPSKit._lastspace(ALb)')
    rb = zeros(scalartype(ARb), MPSKit._firstspace(ARb) ← MPSKit._firstspace(VRb))
    ct = Ct
    cb = Cb
    glt = GLt
    grt = GRt
    glb = GLb
    grb = GRb
    gl = GL
    gr = GR

    # initialize the partial pullbacks of the characteristic equations
    F = generate_full_boundary_mps_characteristic_equation(env, (VLt, VRt), (VLb, VRb))

    # check if characteristic equations are actually satisfied
    FS = F(
        state,
        lt, rt, ct, glt, grt,
        lb, rb, cb, glb, grb,
        gl, gr,
    ) # TODO: also add the mixed environments here?
    F_nrms = norm.(FS) # maybe the last two are not good?
    any(F_nrms .> 1.0e2 * _tol(alg))  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the characteristic equations

    # start from the full automatic pullback
    _, F_vjp = rrule_via_ad(
        config,
        F,
        state,
        lt, rt, ct, glt, grt,
        lb, rb, cb, glb, grb,
        gl, gr,
    )

    # restrict to the pure environment pullback
    vjp_env(x) = F_vjp(x)[3:end]

    # restrict to state pullback
    vjp_state(x) = F_vjp(x)[2]

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        Δenv, _ = unthunk.(Δx_)
        ΔALt, ΔARt, Δct, ΔALb, ΔARb, Δcb, Δgl, Δgr, Δglt, Δgrt, Δglb, Δgrb = unthunk.(Δenv)

        # handle cotangents of potentially unused variables
        Δglt = isa(Δglt, AbstractZero) ? zerovector(GLt) : Δglt
        Δgrt = isa(Δgrt, AbstractZero) ? zerovector(GRt) : Δgrt
        Δglb = isa(Δglb, AbstractZero) ? zerovector(GLb) : Δglb
        Δgrb = isa(Δgrb, AbstractZero) ? zerovector(GRb) : Δgrb

        # get the correct parametrizations
        Δlt = VLt' * ΔALt
        Δrt = repartition_right(ΔARt) * VRt'
        Δlb = VLb' * ΔALb
        Δrb = repartition_right(ΔARb) * VRb'

        # solve linear problem to invert environment pullback
        Δb = (Δlt, Δrt, Δct, Δglt, Δgrt, Δlb, Δrb, Δcb, Δglb, Δgrb, Δgl, Δgr)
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

        return Δself, Δenv₀, Δstate, Δalg
    end

    return (env, info), leading_boundary_pullback
end

function _rrule(
        gradmode::LinSolver{:implicit_split},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS,
    )

    # just use forward computation as is
    env, info = MPSKit.leading_boundary(env0, state, alg)
    # unpack
    ALt, ARt, Ct, ALb, ARb, Cb, GLm, GRm, GLt, GRt, GLb, GRb = env
    N = info.N

    # verify that this is a proper environment
    n = InfiniteSquareNetwork(state)
    check_boundary_mps_environment(n, env, N; tol = 1.0e2 * _tol(alg))

    # get the null spaces
    VLt = left_null(ALt)
    VRt = right_null(repartition_right(ARt))
    VLb = left_null(ALb)
    VRb = right_null(repartition_right(ARb))

    # get the mixed environment pullback
    alg_eigsolve = MPSKit.updatetol(_alg_eigsolve(alg), 1, _tol(alg))

    # get eigsolve rrule algorithm from the contraction rrule algorithm
    alg_eigsolve_rrule = gradmode.solver_alg
    # finetune the tolerance a bit
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.tol = max(Defaults.eigs_tolfactor * gradmode.solver_alg.tol, alg_eigsolve.tol)
    # reduce the verbosity for the subroutine solvers
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.verbosity = alg_eigsolve_rrule.verbosity - 2
    # IMPORTANT: use EXACTLY the same routine as in the forward pass
    function _env_mixed_f(sv, altv, artv, ctv, albv, arbv, cbv)
        nv = InfiniteSquareNetwork(sv)
        return get_mixed_environments(
            (altv, artv, ctv, albv, arbv, cbv),
            (GLm, GRm),
            nv,
            alg;
            alg_rrule = alg_eigsolve_rrule,
        )
    end
    _, env_mixed_vjp = rrule_via_ad(config, _env_mixed_f, state, ALt, ARt, Ct, ALb, ARb, Cb)

    # instantiate the properly parametrized variables
    lt = zeros(scalartype(ALt), MPSKit._lastspace(VLt)' ← MPSKit._lastspace(ALt)')
    rt = zeros(scalartype(ARt), MPSKit._firstspace(ARt) ← MPSKit._firstspace(VRt))
    lb = zeros(scalartype(ALb), MPSKit._lastspace(VLb)' ← MPSKit._lastspace(ALb)')
    rb = zeros(scalartype(ARb), MPSKit._firstspace(ARb) ← MPSKit._firstspace(VRb))
    ct = Ct
    cb = Cb
    glt = GLt
    grt = GRt
    glb = GLb
    grb = GRb
    glm = GLm
    grm = GRm

    # initialize the partial pullbacks of the characteristic equations
    F_top = generate_boundary_mps_characteristic_equation(
        (ALt, ARt, Ct, GLt, GRt),
        (VLt, VRt),
    )
    F_bot = generate_boundary_mps_characteristic_equation(
        (ALb, ARb, Cb, GLb, GRb),
        (VLb, VRb),
    )
    function F_bot_with_rot(sv, lbv, rbv, cbv, glbv, grbv)
        return F_bot(rot180(sv), lbv, rbv, cbv, glbv, grbv)
    end
    F_mixed = generate_mixed_environment_characteristic_equation(
        (ALt, ARt, Ct, ALb, ARb, Cb, GLm, GRm, GLt, GRt, GLb, GRb),
        (VLt, VRt),
        (VLb, VRb),
    )

    # check if characteristic equations are actually satisfied
    FS_top = F_top(state, lt, rt, ct, glt, grt)
    FS_bot = F_bot_with_rot(state, lb, rb, cb, glb, grb)
    FS_mixed = F_mixed(state, lt, rt, ct, lb, rb, cb, glm, grm)
    F_nrms = (norm.(FS_top)..., norm.(FS_bot)..., norm.(FS_mixed)...)
    any(F_nrms .> 1.0e2 * _tol(alg))  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the characteristic equations

    # start from the full automatic pullback
    _, top_eq_vjp = rrule_via_ad(config, F_top, state, lt, rt, ct, glt, grt)
    _, bot_eq_vjp = rrule_via_ad(config, F_bot_with_rot, state, lb, rb, cb, glb, grb)

    # restrict to the pure environment and state pullbacks
    vjp_top_env(x) = top_eq_vjp(x)[3:end]
    vjp_top_state(x) = top_eq_vjp(x)[2]
    vjp_bot_env(x) = bot_eq_vjp(x)[3:end]
    vjp_bot_state(x) = bot_eq_vjp(x)[2]

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        Δenv_, _ = unthunk.(Δx_)
        Δenv = unthunk.(Δenv_)
        ΔALt, ΔARt, Δct, ΔALb, ΔARb, Δcb, Δglm, Δgrm, Δglt, Δgrt, Δglb, Δgrb = Δenv

        # handle cotangents of potentially unused variables
        Δglt = isa(Δglt, AbstractZero) ? zerovector(GLt) : Δglt
        Δgrt = isa(Δgrt, AbstractZero) ? zerovector(GRt) : Δgrt
        Δglb = isa(Δglb, AbstractZero) ? zerovector(GLb) : Δglb
        Δgrb = isa(Δgrb, AbstractZero) ? zerovector(GRb) : Δgrb

        # backpropagate through mixed environment computation first
        _, Δstate_p_env, ΔALt_p, ΔARt_p, Δct_p, ΔALb_p, ΔARb_p, Δcb_p =
            env_mixed_vjp((Δglm, Δgrm))
        # accumulate
        ΔALt += ΔALt_p
        ΔARt += ΔARt_p
        Δct += Δct_p
        ΔALb += ΔALb_p
        ΔARb += ΔARb_p
        Δcb += Δcb_p

        # get the correct parametrizations
        Δlt = VLt' * ΔALt
        Δrt = repartition_right(ΔARt) * VRt'
        Δlb = VLb' * ΔALb
        Δrb = repartition_right(ΔARb) * VRb'

        # solve linear problem to invert top environment pullback
        Δbt = (Δlt, Δrt, Δct, Δglt, Δgrt)
        Δa, info = reallinsolve(vjp_top_env, Δbt, Δbt, gradmode.solver_alg)
        if gradmode.solver_alg.verbosity > 0 && info.converged != 1
            @warn(
                "implicit gradient computation reached maximal number of iterations:", info
            )
        end
        # check if the linear problem actually converged
        linres = add(Δbt, vjp_top_env(Δa), -1)
        if norm(linres) > 1.0e2 * gradmode.solver_alg.tol
            msg = "implicit gradient computation did not actually converge:"
            msg *= "\n  ‖ b - A x ‖ = $(norm(linres))"
            @warn msg
        end
        # then plug it into the state pullback to get the state cotangent
        Δstate_p_top = (-1) * vjp_top_state(Δa)

        # solve linear problem to invert bottom environment pullback
        Δbb = (Δlb, Δrb, Δcb, Δglb, Δgrb)
        Δa, info = reallinsolve(vjp_bot_env, Δbb, Δbb, gradmode.solver_alg)
        if gradmode.solver_alg.verbosity > 0 && info.converged != 1
            @warn(
                "implicit gradient computation reached maximal number of iterations:", info
            )
        end
        # check if the linear problem actually converged
        linres = add(Δbb, vjp_bot_env(Δa), -1)
        if norm(linres) > 1.0e2 * gradmode.solver_alg.tol
            msg = "implicit gradient computation did not actually converge:"
            msg *= "\n  ‖ b - A x ‖ = $(norm(linres))"
            @warn msg
        end
        # then plug it into the state pullback to get the state cotangent
        Δstate_p_bot = (-1) * vjp_bot_state(Δa)

        # add everything up
        Δstate = Δstate_p_env + Δstate_p_top + Δstate_p_bot

        return Δself, Δenv₀, Δstate, Δalg
    end

    return (env, info), leading_boundary_pullback
end

# nested gradient computation, treating environment computation as a subroutine
function _rrule(
        gradmode::LinSolver{:nested},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS,
    )

    # just use forward computation as is
    env, info = MPSKit.leading_boundary(env0, state, alg)
    # unpack
    ALt, ARt, Ct, ALb, ARb, Cb, GLm, GRm, GLt, GRt, GLb, GRb = env
    N = info.N

    # verify that this is a proper environment
    n = InfiniteSquareNetwork(state)
    check_boundary_mps_environment(n, env, N; tol = 1.0e2 * _tol(alg))

    # get eigsolve algorithms for VUMPS subroutines
    alg_eigsolve = MPSKit.updatetol(_alg_eigsolve(alg), 1, _tol(alg))

    # get eigsolve rrule algorithm from the contraction rrule algorithm
    alg_eigsolve_rrule = gradmode.solver_alg
    # finetune the tolerance a bit
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.tol = max(Defaults.eigs_tolfactor * gradmode.solver_alg.tol, alg_eigsolve.tol)
    # reduce the verbosity for the subroutine solvers
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.verbosity = alg_eigsolve_rrule.verbosity - 2

    # get the null spaces
    VLt = left_null(ALt)
    VRt = right_null(repartition_right(ARt))
    VLb = left_null(ALb)
    VRb = right_null(repartition_right(ARb))

    # pre-backpropagate through environment computations
    function _env_top_f(sv, altv, artv, ctv)
        return mps_environments(
            altv, artv, ctv,
            InfiniteSquareNetwork(sv),
            alg_eigsolve, alg_eigsolve_rrule,
            GLt, GRt,
        )
    end
    _, env_top_vjp = rrule_via_ad(config, _env_top_f, state, ALt, ARt, Ct)
    function _env_bot_f(sv, albv, arbv, cbv)
        return mps_environments(
            albv, arbv, cbv,
            rot180(InfiniteSquareNetwork(sv)),
            alg_eigsolve, alg_eigsolve_rrule,
            GLb, GRb,
        )
    end
    _, env_bot_vjp = rrule_via_ad(config, _env_bot_f, state, ALb, ARb, Cb)
    # IMPORTANT: use EXACTLY the same routine as in the forward pass
    function _env_mixed_f(sv, altv, artv, ctv, albv, arbv, cbv)
        nv = InfiniteSquareNetwork(sv)
        return get_mixed_environments(
            (altv, artv, ctv, albv, arbv, cbv),
            (GLm, GRm),
            nv,
            alg;
            alg_rrule = alg_eigsolve_rrule,
        )
    end
    _, env_mixed_vjp = rrule_via_ad(config, _env_mixed_f, state, ALt, ARt, Ct, ALb, ARb, Cb)

    # instantiate the properly parametrized variables
    lt = zeros(scalartype(ALt), MPSKit._lastspace(VLt)' ← MPSKit._lastspace(ALt)')
    rt = zeros(scalartype(ARt), MPSKit._firstspace(ARt) ← MPSKit._firstspace(VRt))
    lb = zeros(scalartype(ALb), MPSKit._lastspace(VLb)' ← MPSKit._lastspace(ALb)')
    rb = zeros(scalartype(ARb), MPSKit._firstspace(ARb) ← MPSKit._firstspace(VRb))
    ct = Ct
    cb = Cb

    # initialize the partial pullbacks of the characteristic equations
    F_top = generate_nested_boundary_mps_characteristic_equation(
        (ALt, ARt, Ct, GLt, GRt),
        (VLt, VRt),
        alg_eigsolve,
        alg_eigsolve_rrule,
    )
    F_bot = generate_nested_boundary_mps_characteristic_equation(
        (ALb, ARb, Cb, GLb, GRb),
        (VLb, VRb),
        alg_eigsolve,
        alg_eigsolve_rrule,
    )
    function F_bot_with_rot(sv, lbv, rbv, cbv)
        return F_bot(rot180(sv), lbv, rbv, cbv)
    end

    # check if characteristic equations are actually satisfied
    FS_top = F_top(state, lt, rt, ct)
    FS_bot = F_bot_with_rot(state, lb, rb, cb)
    F_nrms = (norm.(FS_top)..., norm.(FS_bot)...)
    any(F_nrms .> 1.0e2 * _tol(alg))  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the characteristic equations

    # start from the full automatic pullback
    _, top_eq_vjp = rrule_via_ad(config, F_top, state, lt, rt, ct)
    _, bot_eq_vjp = rrule_via_ad(config, F_bot_with_rot, state, lb, rb, cb)

    # restrict to the pure environment and state pullbacks
    vjp_top_env(x) = top_eq_vjp(x)[3:end]
    vjp_top_state(x) = top_eq_vjp(x)[2]
    vjp_bot_env(x) = bot_eq_vjp(x)[3:end]
    vjp_bot_state(x) = bot_eq_vjp(x)[2]

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        Δenv_, _ = unthunk.(Δx_)
        Δenv = unthunk.(Δenv_)
        ΔALt, ΔARt, Δct, ΔALb, ΔARb, Δcb, Δglm, Δgrm, Δglt, Δgrt, Δglb, Δgrb = Δenv

        # handle cotangents of potentially unused variables
        Δglt = isa(Δglt, AbstractZero) ? zerovector(GLt) : Δglt
        Δgrt = isa(Δgrt, AbstractZero) ? zerovector(GRt) : Δgrt
        Δglb = isa(Δglb, AbstractZero) ? zerovector(GLb) : Δglb
        Δgrb = isa(Δgrb, AbstractZero) ? zerovector(GRb) : Δgrb

        # backpropagate through the mixed environment computation
        _, Δstatep_mixed, ΔALtp, ΔARtp, ΔCtp, ΔALbp, ΔARbp, ΔCbp = env_mixed_vjp((Δglm, Δgrm))
        # and accumulate
        ΔALt += ΔALtp
        ΔARt += ΔARtp
        Δct += ΔCtp
        ΔALb += ΔALbp
        ΔARb += ΔARbp
        Δcb += ΔCbp

        # backpropagate through top and bottom environment computations
        _, Δstatep_top, ΔALtp, ΔARtp, ΔCtp = env_top_vjp((Δglt, Δgrt))
        _, Δstatep_bot, ΔALbp, ΔARbp, ΔCbp = env_bot_vjp((Δglb, Δgrb))
        # and accumulate
        ΔALt += ΔALtp
        ΔARt += ΔARtp
        Δct += ΔCtp
        ΔALb += ΔALbp
        ΔARb += ΔARbp
        Δcb += ΔCbp

        # get the correct parametrizations
        Δlt = VLt' * ΔALt
        Δrt = repartition_right(ΔARt) * VRt'
        Δlb = VLb' * ΔALb
        Δrb = repartition_right(ΔARb) * VRb'

        # solve linear problem to invert top environment pullback
        Δbt = (Δlt, Δrt, Δct)
        Δa, info = reallinsolve(vjp_top_env, Δbt, Δbt, gradmode.solver_alg)
        if gradmode.solver_alg.verbosity > 0 && info.converged != 1
            @warn(
                "implicit gradient computation reached maximal number of iterations:", info
            )
        end
        # check if the linear problem actually converged
        linres = add(Δbt, vjp_top_env(Δa), -1)
        if norm(linres) > 1.0e2 * gradmode.solver_alg.tol
            msg = "implicit gradient computation did not actually converge:"
            msg *= "\n  ‖ b - A x ‖ = $(norm(linres))"
            @warn msg
        end
        # then plug it into the state pullback to get the state cotangent
        Δstate_top = (-1) * vjp_top_state(Δa)

        # solve linear problem to invert bottom environment pullback
        Δbb = (Δlb, Δrb, Δcb)
        Δa, info = reallinsolve(vjp_bot_env, Δbb, Δbb, gradmode.solver_alg)
        if gradmode.solver_alg.verbosity > 0 && info.converged != 1
            @warn(
                "implicit gradient computation reached maximal number of iterations:", info
            )
        end
        # check if the linear problem actually converged
        linres = add(Δbb, vjp_bot_env(Δa), -1)
        if norm(linres) > 1.0e2 * gradmode.solver_alg.tol
            msg = "implicit gradient computation did not actually converge:"
            msg *= "\n  ‖ b - A x ‖ = $(norm(linres))"
            @warn msg
        end
        # then plug it into the state pullback to get the state cotangent
        Δstate_bot = (-1) * vjp_bot_state(Δa)

        # add everything up
        Δstate = Δstate_top + Δstate_bot + Δstatep_mixed + Δstatep_top + Δstatep_bot

        return Δself, Δenv₀, Δstate, Δalg
    end

    return (env, info), leading_boundary_pullback
end

#
# Fixed-point differentiation using iterating function
#

# auxiliary: tangent space projections for tangents of left and right isometries
function project_dAL(dAL::E, AL::E) where {E <: EdgeTensor}
    dALp = TensorKitManifolds.Stiefel.project!(copy(dAL), AL)
    dAL = dALp[]
    return dAL
end

function project_dAR(dAR::E, AR::E) where {E <: EdgeTensor}
    ARd = repartition_right(AR)'
    dARd = repartition_right(copy(dAR))' # just to be safe
    dARdp = TensorKitManifolds.Stiefel.project!(dARd, ARd)
    dARd = dARdp[]
    dAR = copy(repartition_left(dARd'))
    return dAR
end

# always pretend we're doing VUMPS, even when we're not
_alg_eigsolve(alg::SymmetricBoundaryMPS{<:VUMPS}) = alg.alg.alg_eigsolve
_alg_eigsolve(alg::BoundaryMPS{<:VUMPS}) = alg.alg.alg_eigsolve
_alg_eigsolve(alg) = MPSKit.Defaults.alg_eigsolve(;
    ishermitian = false,
    tol = Defaults.tol_min,
    tol_factor = Defaults.eigs_tolfactor,
    Defaults.dynamic_tols
)

# symmetric case, pullback of a single top MPS leading_boundary run
function _rrule(
        gradmode::GradMode{:fixed},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::SymmetricBoundaryMPSEnv,
        state,
        alg::SymmetricBoundaryMPS,
    )

    # just use forward computation as is
    env, info = leading_boundary(env0, state, alg)
    AL, AR, C, GL, GR = env
    N = info.N

    # verify that this is a proper environment
    n = InfiniteSquareNetwork(state)
    check_top_boundary_mps_environment(n, env, N; tol = 1.0e2 * _tol(alg))

    # get eigsolve algorithms for subroutines
    alg_eigsolve = MPSKit.updatetol(_alg_eigsolve(alg), 1, _tol(alg))
    # get eigsolve rrule algorithm from the contraction rrule algorithm
    alg_eigsolve_rrule = gradmode.solver_alg
    # finetune the tolerance a bit
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.tol = max(Defaults.eigs_tolfactor * gradmode.solver_alg.tol, alg_eigsolve.tol)
    # reduce the verbosity for the subroutine solvers
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.verbosity = alg_eigsolve_rrule.verbosity - 2

    # pre-backpropagate through environment computation
    function _env_f(s, al, ar, c)
        return mps_environments(
            al, ar, c,
            InfiniteSquareNetwork(s),
            alg_eigsolve,
            alg_eigsolve_rrule,
            GL, GR,
        )
    end
    _, env_vjp = rrule_via_ad(config, _env_f, state, AL, AR, C)

    # define differentiable iterating function
    AL´, AR´, C´ = vumps_iteration(
        AL, AR, C, InfiniteSquareNetwork(state),
        alg_eigsolve, alg_eigsolve_rrule,
        (GL, GR)
    )
    _, _, _, signs, phases = mps_gauge_fix(
        AL´, AR´, C´, AL, AR, C, alg_eigsolve, alg_eigsolve_rrule,
    )
    function _iter_f(s, al, ar, c)
        al´, ar´, c´ = vumps_iteration(
            al, ar, c, InfiniteSquareNetwork(s),
            alg_eigsolve, alg_eigsolve_rrule,
            (GL, GR)
        )
        al´g, ar´g, c´g = apply_mps_gauge_fix(
            al´, ar´, c´, signs, phases
        )
        return al´g, ar´g, c´g
    end

    # check if characteristic equations are actually satisfied
    FS = add((AL, AR, C), _iter_f(state, AL, AR, C), -1)
    F_nrms = norm.(FS)
    any(F_nrms .> 1.0e2 * _tol(alg)) &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the iterating function

    # start from the full automatic pullback
    _, iter_vjp = rrule_via_ad(config, _iter_f, state, AL, AR, C)

    # restrict to the pure environment pullback, with Stiefel tangent space projections
    function vjp_env(x)
        ΔAL_in = project_dAL(x[1], AL)
        ΔAR_in = project_dAR(x[2], AR)
        ΔAL, ΔAR, ΔC = iter_vjp((ΔAL_in, ΔAR_in, x[3]))[3:5]
        ΔAL_out = project_dAL(ΔAL, AL)
        ΔAR_out = project_dAR(ΔAR, AR)
        return (ΔAL_out, ΔAR_out, ΔC)
    end

    # restrict to state pullback
    vjp_state(x) = iter_vjp(x)[2]

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        Δenv, _ = unthunk.(Δx_)
        ΔAL, ΔAR, ΔC, ΔGL, ΔGR = unthunk.(Δenv)

        # backpropagate through environment computation
        _, Δstatep, ΔALp, ΔARp, ΔCp = env_vjp((ΔGL, ΔGR))
        # and accumulate
        ΔAL += ΔALp
        ΔAR += ΔARp
        ΔC += ΔCp

        # solve linear problem to invert environment pullback
        Δb = (ΔAL, ΔAR, ΔC)
        Δstate = fpgrad(Δb, vjp_env, vjp_state, Δb, gradmode)

        # don't forget to accumulate the part we already got
        Δstate += Δstatep
        # and finally, project to the symmetric subspace
        Δstate = project_symmetric!(Δstate)

        return Δself, Δenv₀, Δstate, Δalg
    end

    return (env, info), leading_boundary_pullback
end

# asymmetric case, pullback of a double top-bottom MPS leading_boundary run
# splits the gradient linear problem out into two parts
function _rrule(
        gradmode::GradMode{:fixed},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS,
    )

    # just use forward computation as is
    env, info = MPSKit.leading_boundary(env0, state, alg)
    # unpack
    ALt, ARt, Ct, ALb, ARb, Cb, GLm, GRm, GLt, GRt, GLb, GRb = env
    N = info.N

    # verify that this is a proper environment
    n = InfiniteSquareNetwork(state)
    check_boundary_mps_environment(n, env, N; tol = 1.0e2 * _tol(alg))

    # get eigsolve algorithms for subroutines
    alg_eigsolve = MPSKit.updatetol(_alg_eigsolve(alg), 1, _tol(alg))

    # get eigsolve rrule algorithm from the contraction rrule algorithm
    alg_eigsolve_rrule = gradmode.solver_alg
    # finetune the tolerance a bit
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.tol = max(Defaults.eigs_tolfactor * gradmode.solver_alg.tol, alg_eigsolve.tol)
    # reduce the verbosity for the subroutine solvers
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.verbosity = alg_eigsolve_rrule.verbosity - 2

    # pre-backpropagate through environment computations
    function _env_top_f(s, alt, art, ct)
        return mps_environments(
            alt, art, ct,
            InfiniteSquareNetwork(s),
            alg_eigsolve, alg_eigsolve_rrule,
            GLt, GRt,
        )
    end
    _, env_top_vjp = rrule_via_ad(config, _env_top_f, state, ALt, ARt, Ct)
    function _env_bot_f(s, alb, arb, cb)
        return mps_environments(
            alb, arb, cb,
            rot180(InfiniteSquareNetwork(s)),
            alg_eigsolve, alg_eigsolve_rrule,
            GLb, GRb,
        )
    end
    _, env_bot_vjp = rrule_via_ad(config, _env_bot_f, state, ALb, ARb, Cb)
    # IMPORTANT: use EXACTLY the same routine as in the forward pass
    function _env_mixed_f(sv, altv, artv, ctv, albv, arbv, cbv)
        nv = InfiniteSquareNetwork(sv)
        return get_mixed_environments(
            (altv, artv, ctv, albv, arbv, cbv),
            (GLm, GRm),
            nv,
            alg;
            alg_rrule = alg_eigsolve_rrule,
        )
    end
    _, env_mixed_vjp = rrule_via_ad(config, _env_mixed_f, state, ALt, ARt, Ct, ALb, ARb, Cb)

    # define differentiable iterating function
    ALt´, ARt´, Ct´ = vumps_iteration(
        ALt, ARt, Ct, InfiniteSquareNetwork(state),
        alg_eigsolve, alg_eigsolve_rrule,
        (GLt, GRt)
    )
    _, _, _, signs_t, phases_t = mps_gauge_fix(
        ALt´, ARt´, Ct´, ALt, ARt, Ct, alg_eigsolve, alg_eigsolve_rrule,
    )
    function f_top(s, alt, art, ct)
        alt´, art´, ct´ = vumps_iteration(
            alt, art, ct, InfiniteSquareNetwork(s),
            alg_eigsolve, alg_eigsolve_rrule,
            (GLt, GRt)
        )
        alt´g, art´g, ct´g = apply_mps_gauge_fix(
            alt´, art´, ct´, signs_t, phases_t
        )
        return alt´g, art´g, ct´g
    end
    ALb´, ARb´, Cb´ = vumps_iteration(
        ALb, ARb, Cb, rot180(InfiniteSquareNetwork(state)),
        alg_eigsolve, alg_eigsolve_rrule,
        (GLb, GRb)
    )
    _, _, _, signs_b, phases_b = mps_gauge_fix(
        ALb´, ARb´, Cb´, ALb, ARb, Cb, alg_eigsolve, alg_eigsolve_rrule,
    )
    function f_bot(s, alb, arb, cb)
        alb´, arb´, cb´ = vumps_iteration(
            alb, arb, cb, rot180(InfiniteSquareNetwork(s)),
            alg_eigsolve, alg_eigsolve_rrule,
            (GLb, GRb)
        )
        alb´g, arb´g, cb´g = apply_mps_gauge_fix(
            alb´, arb´, cb´, signs_b, phases_b
        )
        return alb´g, arb´g, cb´g
    end

    # check if characteristic equations are actually satisfied
    FS_top = add((ALt, ARt, Ct), f_top(state, ALt, ARt, Ct), -1)
    FS_bot = add((ALb, ARb, Cb), f_bot(state, ALb, ARb, Cb), -1)
    FS = (FS_top..., FS_bot...)
    F_nrms = norm.(FS)
    any(F_nrms .> 1.0e1 * _tol(alg)) &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the iterating function

    # start from the full automatic pullback
    _, iter_top_vjp = rrule_via_ad(config, f_top, state, ALt, ARt, Ct)
    _, iter_bot_vjp = rrule_via_ad(config, f_bot, state, ALb, ARb, Cb)

    # restrict to the pure environment pullback, with Stiefel tangent space projections
    function vjp_top_env(x)
        ΔALt_in = project_dAL(x[1], ALt)
        ΔARt_in = project_dAR(x[2], ARt)
        ΔALt, ΔARt, ΔCt = iter_top_vjp((ΔALt_in, ΔARt_in, x[3]))[3:5]
        ΔALt_out = project_dAL(ΔALt, ALt)
        ΔARt_out = project_dAR(ΔARt, ARt)
        return (ΔALt_out, ΔARt_out, ΔCt)
    end
    function vjp_bot_env(x)
        ΔALb_in = project_dAL(x[1], ALb)
        ΔARb_in = project_dAR(x[2], ARb)
        ΔALb, ΔARb, ΔCb = iter_bot_vjp((ΔALb_in, ΔARb_in, x[3]))[3:5]
        ΔALb_out = project_dAL(ΔALb, ALb)
        ΔARb_out = project_dAR(ΔARb, ARb)
        return (ΔALb_out, ΔARb_out, ΔCb)
    end

    # restrict to state pullback
    vjp_top_state(x) = iter_top_vjp(x)[2]
    vjp_bot_state(x) = iter_bot_vjp(x)[2]

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        # unpack incoming cotangents
        Δenv_, _ = unthunk.(Δx_)
        Δenv = unthunk.(Δenv_)
        ΔALt, ΔARt, Δct, ΔALb, ΔARb, Δcb, Δglm, Δgrm, Δglt, Δgrt, Δglb, Δgrb = Δenv

        # handle cotangents of potentially unused variables
        Δglt = isa(Δglt, AbstractZero) ? zerovector(GLt) : Δglt
        Δgrt = isa(Δgrt, AbstractZero) ? zerovector(GRt) : Δgrt
        Δglb = isa(Δglb, AbstractZero) ? zerovector(GLb) : Δglb
        Δgrb = isa(Δgrb, AbstractZero) ? zerovector(GRb) : Δgrb

        # backpropagate through the mixed environment computation
        _, Δstatep_mixed, ΔALtp, ΔARtp, ΔCtp, ΔALbp, ΔARbp, ΔCbp = env_mixed_vjp((Δglm, Δgrm))
        # and accumulate
        ΔALt += ΔALtp
        ΔARt += ΔARtp
        Δct += ΔCtp
        ΔALb += ΔALbp
        ΔARb += ΔARbp
        Δcb += ΔCbp

        # backpropagate through top and bottom environment computations
        _, Δstatep_top, ΔALtp, ΔARtp, ΔCtp = env_top_vjp((Δglt, Δgrt))
        _, Δstatep_bot, ΔALbp, ΔARbp, ΔCbp = env_bot_vjp((Δglb, Δgrb))
        # and accumulate
        ΔALt += ΔALtp
        ΔARt += ΔARtp
        Δct += ΔCtp
        ΔALb += ΔALbp
        ΔARb += ΔARbp
        Δcb += ΔCbp

        # solve linear problems to invert environment pullback
        # start with top boundary MPS
        ΔALt = project_dAL(ΔALt, ALt)
        ΔARt = project_dAR(ΔARt, ARt)
        Δbt = (ΔALt, ΔARt, Δct)
        Δstate_top = fpgrad(Δbt, vjp_top_env, vjp_top_state, Δbt, gradmode)
        # then bottom boundary MPS
        ΔALb = project_dAL(ΔALb, ALb)
        ΔARb = project_dAR(ΔARb, ARb)
        Δbb = (ΔALb, ΔARb, Δcb)
        Δstate_bot = fpgrad(Δbb, vjp_bot_env, vjp_bot_state, Δbb, gradmode)

        # add everything up
        Δstate = Δstate_top + Δstate_bot + Δstatep_mixed + Δstatep_top + Δstatep_bot

        return Δself, Δenv₀, Δstate, Δalg
    end

    return (env, info), leading_boundary_pullback
end
