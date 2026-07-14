# characterize boundary-MPS fixed points

#
# Check an environment
#

# check a double-sided boundary-MPS environment
function check_boundary_mps_environment(
        network,
        (ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, GLt, GRt, GLb, GRb)::BoundaryMPSEnv,
        N;
        tol = 1.0e-10
    )
    O = network[1, 1]

    ## Check top
    check_top_boundary_mps_environment(
        network,
        (ALt, ARt, Ct, GLt, GRt),
        N;
        tol = tol,
    )

    ## Check bottom
    check_top_boundary_mps_environment(
        rot180(network),
        (ALb, ARb, Cb, GLb, GRb),
        N;
        tol = tol,
    )

    ## Mixed environment characteristic equations
    GL´ = edge_transfer_left(GL, O, ALt, ARb)
    norm(GL´ / dot(GL, GL´) * norm(GL)^2 - GL) < tol ||
        @warn "Left mixed environment not an eigenvector: norm(GL´ / λL - GL)=$(norm(GL´ / dot(GL, GL´) * norm(GL)^2 - GL))"
    GR´ = edge_transfer_right(GR, O, ARt, ALb)
    norm(GR´ / dot(GR, GR´) * norm(GR)^2 - GR) < tol ||
        @warn "Right mixed environment not an eigenvector: norm(GR´ / λR - GR)=$(norm(GR´ / dot(GR, GR´) * norm(GR)^2 - GR))"

    return nothing
end

# effective Hamiltonian contractions, but without going through custom structs or planar contractions

# add twist first
function ∂C(C::CornerTensor{S}, GL::EdgeTensor{S}, GR::EdgeTensor{S}) where {S}
    GR = twistdual(GR, numind(GR))
    return _∂C(C, GL, GR)
end
# then do the contraction
@generated function _∂C(C::CornerTensor{S}, GL::EdgeTensor{S, N}, GR::EdgeTensor{S, N}) where {S, N}
    C´_e = tensorexpr(:C´, -1, -2)
    C_e = tensorexpr(:C, 1, 2)
    GL_e = tensorexpr(:GL, (-1, (3:(N + 1))...), 1)
    GR_e = tensorexpr(:GR, (2:(N + 1)...,), -2)
    return macroexpand(@__MODULE__, :(return @tensor $C´_e := $GL_e * $C_e * $GR_e))
end

# add a twist first
function ∂AC(AC::E, GL::E, O, GR::E) where {E <: EdgeTensor}
    GR = twistdual(GR, numind(GR))
    return _∂AC(AC, GL, O, GR)
end
# then do the contraction
function _∂AC(AC::EdgeTensor{S, 3}, GL::EdgeTensor{S, 3}, O::PEPSSandwich, GR::EdgeTensor{S, 3}) where {S}
    return @autoopt @tensor AC′[χ_SW D_S_above D_S_below; χ_SE] :=
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        AC[χ_NW D_N_above D_N_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below])
end
function _∂AC(AC::EdgeTensor{S, 2}, GL::EdgeTensor{S, 2}, O::PartitionFunctionTensor, GR::EdgeTensor{S, 2}) where {S}
    return @autoopt @tensor AC′[χ_SW D_S; χ_SE] :=
        GL[χ_SW D_W; χ_NW] *
        AC[χ_NW D_N; χ_NE] *
        GR[χ_NE D_E; χ_SE] *
        O[D_W D_S; D_N D_E]
end

function generate_boundary_mps_characteristic_equation(
        (ALfp, ARfp, Cfp, GLfp, GRfp)::SymmetricBoundaryMPSEnv{TC, TE},
        (VLfp, VRfp)::Tuple{TE, TP},
    ) where {TE <: EdgeTensor, TC <: CornerTensor, TP <: RightProjector}

    # constant preconditioner
    # NOTE: this assumes C was diagonalized, which is not generically the case!
    iCfp = sdiag_pow(real(DiagonalTensorMap(Cfp)), -1)

    function boundary_mps_characteristic_equation(state, l, r, c, gl, gr)
        # pack and unpack
        network = InfiniteSquareNetwork(state)
        O = network[1, 1]
        # prepare appropriate parametrization of isometries
        AL = ALfp + VLfp * l
        AR = ARfp + repartition_left(r * VRfp)
        ARR = repartition_right(AR) # 'right isometry' form
        # construct center tensor in a 'symmetric' way
        AC = (absorb_right(AL, c) + absorb_left(AR, c)) / 2
        # main partial contractions to reuse
        AC´L = ∂AC(AC, gl, O, gr) # 'left isometry' form
        AC´R = repartition_right(AC´L) # 'right isometry' form
        λ = dot(AC, AC´L)

        F1 = VLfp' * AC´L * iCfp / λ - l
        F2 = iCfp * AC´R * VRfp' / λ - r
        tmp = (AL' * AC´L + AC´R * ARR') / 2
        F3 = tmp / λ - c
        F4 = MPSKit.transfer_left(gl, O, AL, AL) / λ - gl
        F5 = MPSKit.transfer_right(gr, O, AR, AR) / λ - gr

        return F1, F2, F3, F4, F5
    end

    return boundary_mps_characteristic_equation
end

function generate_mixed_environment_characteristic_equation(
        (ALtfp, ARtfp, Ctfp, ALbfp, ARbfp, Cbfp, GLfp, GRfp, GLtfp, GRtfp, GLbfp, GRbfp)::BoundaryMPSEnv{TC, TE},
        (VLtfp, VRtfp)::Tuple{TE, TP},
        (VLbfp, VRbfp)::Tuple{TE, TP},
    ) where {TE <: EdgeTensor, TC <: CornerTensor, TP <: RightProjector}

    function mixed_environment_characteristic_equation(state, lt, rt, ct, lb, rb, cb, gl, gr)
        # pack and unpack
        network = InfiniteSquareNetwork(state)
        O = network[1, 1]
        # prepare appropriate parametrization of isometries
        ALt = ALtfp + VLtfp * lt
        ARt = ARtfp + repartition_left(rt * VRtfp)
        ALb = ALbfp + VLbfp * lb
        ARb = ARbfp + repartition_left(rb * VRbfp)

        gl´ = edge_transfer_left(gl, O, ALt, ARb)
        λ = tr(cb * ∂C(ct, gl´, gr))
        gr´ = edge_transfer_right(gr, O, ARt, ALb)

        F1 = gl´ / λ - gl
        F2 = gr´ / λ - gr

        return F1, F2
    end

    return mixed_environment_characteristic_equation
end

function generate_full_boundary_mps_characteristic_equation(
        (ALtfp, ARtfp, Ctfp, ALbfp, ARbfp, Cbfp, GLfp, GRfp, GLtfp, GRtfp, GLbfp, GRbfp)::BoundaryMPSEnv{TC, TE},
        (VLtfp, VRtfp)::Tuple{TE, TP},
        (VLbfp, VRbfp)::Tuple{TE, TP},
    ) where {TE <: EdgeTensor, TC <: CornerTensor, TP <: RightProjector}

    F_top = generate_boundary_mps_characteristic_equation(
        (ALtfp, ARtfp, Ctfp, GLtfp, GRtfp),
        (VLtfp, VRtfp),
    )
    F_bot = generate_boundary_mps_characteristic_equation(
        (ALbfp, ARbfp, Cbfp, GLbfp, GRbfp),
        (VLbfp, VRbfp),
    )
    F_mixed_env = generate_mixed_environment_characteristic_equation(
        (ALtfp, ARtfp, Ctfp, ALbfp, ARbfp, Cbfp, GLfp, GRfp, GLtfp, GRtfp, GLbfp, GRbfp),
        (VLtfp, VRtfp),
        (VLbfp, VRbfp),
    )

    function full_boundary_mps_characteristic_equation(
            state,
            lt, rt, ct, glt, grt,
            lb, rb, cb, glb, grb,
            gl, gr,
        )

        F1, F2, F3, F4, F5 = F_top(state, lt, rt, ct, glt, grt)
        F6, F7, F8, F9, F10 = F_bot(rot180(state), lb, rb, cb, glb, grb)
        F11, F12 = F_mixed_env(
            state,
            lt, rt, ct,
            lb, rb, cb,
            gl, gr,
        )
        return F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12
    end

    return full_boundary_mps_characteristic_equation
end

# nested boundary MPS gradient
function generate_nested_boundary_mps_characteristic_equation(
        (ALfp, ARfp, Cfp, GLfp, GRfp)::SymmetricBoundaryMPSEnv{TC, TE},
        (VLfp, VRfp)::Tuple{TE, TP},
        eigsolve_alg,
        rrule_alg,
    ) where {TE <: EdgeTensor, TC <: CornerTensor, TP <: RightProjector}

    iCfp = sdiag_pow(real(DiagonalTensorMap(Cfp)), -1)

    function nested_boundary_mps_characteristic_equation(state, l, r, c)
        # pack and unpack
        network = InfiniteSquareNetwork(state)
        O = network[1, 1]
        # prepare appropriate parametrization of isometries
        AL = ALfp + VLfp * l
        AR = ARfp + repartition_left(r * VRfp)
        ARR = repartition_right(AR) # 'right isometry' form

        # compute environments
        GL, GR = mps_environments(
            AL, AR, c, network, eigsolve_alg, rrule_alg, GLfp, GRfp
        )

        # construct center tensor in a 'symmetric' way
        AC = (absorb_right(AL, c) + absorb_left(AR, c)) / 2

        # main partial contractions to reuse
        AC´L = ∂AC(AC, GL, O, GR) # 'left isometry' form
        AC´R = repartition_right(AC´L) # 'right isometry' form
        λ = dot(AC, AC´L)

        F1 = VLfp' * AC´L * iCfp / λ - l
        F2 = iCfp * AC´R * VRfp' / λ - r
        tmp = (AL' * AC´L + AC´R * ARR') / 2
        F3 = tmp / λ - c

        return F1, F2, F3
    end

    return nested_boundary_mps_characteristic_equation
end
