#
# Pullback of regular CTMRG with unit cells using implicit-differentiation gradient
#

# pullback of a regular `CTMRGAlgorithm`, which uses the normal corners and edges in the
# cost function evaluation
# this means that there are only incoming adjoints for the regular corners and edges, and
# we have to transform these into adjoint of the modified corners and edges and inverse
# singular values used in the characteristic equations
# we can do this using the pullback of a dummy absorption of the inverse singular values

# removing inverse roots of singular values from corners and edges
# i.e. what we actually do to get the modified corners and edges
function remove_inverse_roots(
        C::CornerTensors, E::EdgeTensors, S::CornerTensors
    )
    sqS = sdiag_pow.(S, 0.5)
    coordinates = eachcoordinate(C)
    nrows, ncols = size(C)[2:3]
    C′ = map(coordinates) do co
        co′ = _prev_coordinate(co, nrows, ncols)
        return sqS[co′...] * C[co...] * sqS[co...]
    end
    E′ = map(coordinates) do co
        co′ = _edge_sinv_indices(co, nrows, ncols)
        return absorb_left_right(
            E[co...], sqS[co′...], sqS[co...]
        )
    end
    return C′ ./ norm.(C′), E′ ./ norm.(E′)
end

# absorbing inverse roots of singular values into modified corners and edges to obtain
# regular corners and edges
# i.e. the thing we pretend we did right before the cost function evaluation
function absorb_inverse_roots(
        C::CornerTensors, E::EdgeTensors, S::CornerTensors
    )
    # absorb inverse roots
    is = map(inv, S)
    isqS = map(squareroot, is) # do this instead of sdiag_pow(S, -0.5) since dS may be non-diagonal
    coordinates = eachcoordinate(C)
    nrows, ncols = size(C)[2:3]
    C′ = map(coordinates) do co
        co′ = _prev_coordinate(co, nrows, ncols)
        return isqS[co′...] * C[co...] * isqS[co...]
    end
    E′ = map(coordinates) do co
        co′ = _edge_sinv_indices(co, nrows, ncols)
        return absorb_left_right(E[co...], isqS[co′...], isqS[co...])
    end
    return C′ ./ norm.(C′), E′ ./ norm.(E′)
end

# unit cell indices for absorbing square roots of S or S⁻¹ into corners and edges
function _edge_sinv_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r, c = if dir == NORTH
        r, _prev(c, ncols)
    elseif dir == EAST
        _prev(r, nrows), c
    elseif dir == SOUTH
        r, _next(c, ncols)
    elseif dir == WEST
        _next(r, nrows), c
    end
    return (dir, r, c)
end

# characteristic equation for asymmetric simultaneous CTMRG with generic unit cells and sparse SVD,
# i.e. where computation of the pullback requires solving a Sylvester equation for dU and dV
function PEPSKit._rrule(
        gradmode::Union{LinSolver{:implicit}, LinSolver{:implicit_sparse}},
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env₀::CTMRGEnv,
        state,
        alg::SimultaneousCTMRG,
    )
    env, = leading_boundary(env₀, state, alg)

    # gauge-fix SVD isometries
    env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(state), env, alg)
    signs, = compute_gauge_fix_gauge(env_conv, env, ScramblingEnvGauge())
    S = normalize.(info.S)
    U, V = fix_relative_phases(info.U, info.V, signs)

    # verify that this is a proper fixed-point environment
    check_asymmetric_environment(state, env, U, S, V; tol = 1.0e2 * alg.tol)

    # pretend the singular values matrices are just arbitrary complex tensors
    s = TensorMap.(S)
    if real(scalartype(state)) != scalartype(state)
        # complex network, complex things, required to make the derivatives work...
        s = complex.(s)
    end

    # remove the inverse square roots here to obtain modified corners and edges
    C̃, Ẽ = remove_inverse_roots(env.corners, env.edges, S)
    # which is fine as long as we pretend we did the absorption as the last step in the
    # forward pass, and then explicitly backpropagate through that in the pullback here
    _, absorb_inverse_roots_vjp = rrule_via_ad(config, absorb_inverse_roots, C̃, Ẽ, s)

    # get the projector nullspaces
    UL = left_null.(U)
    VR = right_null.(V)

    # instantiate the variables used in the characteristic equations
    u = map(zip(U, UL)) do (Uc, ULc)
        return zeros(scalartype(Uc), MPSKit._lastspace(ULc)' ← MPSKit._lastspace(Uc)')
    end
    v = map(zip(V, VR)) do (Vc, VRc)
        return zeros(scalartype(Vc), MPSKit._firstspace(Vc) ← MPSKit._firstspace(VRc))
    end
    is = sdiag_pow.(s, -1) # also treat them as general complex tensors

    # generate the characteristic equations
    F = generate_asymmetric_characteristic_equation(is, U, V, UL, VR, Val(iterscheme(gradmode)))

    # check if characteristic equations are actually satisfied
    FS = F(state, C̃, Ẽ, u, s, v)
    F_nrms = norm.(FS)
    any(F_nrms .> 1.0e2 * alg.tol) &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # get the partial gradients of the characteristic equations
    _, F_vjp = rrule_via_ad(config, F, state, C̃, Ẽ, u, s, v) # full automatic pullback
    vjp_env(x) = F_vjp(x)[3:end] # environment and SVD pullback
    vjp_state(x) = F_vjp(x)[2] # state pullback

    function leading_boundary_characteristic_pullback((_Δenv, _Δinfo))
        # unpack incoming cotangents
        Δenv = unthunk(_Δenv)

        # apply pullback of the dummy inverse root absorption to get adjoints of modified
        # corners and edges and singular values
        _, ΔC̃, ΔẼ, Δs = absorb_inverse_roots_vjp((Δenv.corners, Δenv.edges))

        # U and V should have zero cotangents
        Δu = zerovector.(u)
        Δv = zerovector.(v)

        # solve linear problem to invert environment pullback
        Δb = (ΔC̃, ΔẼ, Δu, Δs, Δv)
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
        Δself, Δenv₀, Δalg = NoTangent(), ZeroTangent(), NoTangent()

        return Δself, Δenv₀, Δstate, Δalg
    end

    return (env, info), leading_boundary_characteristic_pullback
end
