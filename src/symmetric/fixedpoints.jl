#
# Mapping different symmetric fixed points to each other
#

function symmetrize_pulling_through_environment(env::PullingThroughEnv; tol = 1.0e-10)
    # the most part is already done
    X, A, = symmetric_pulling_through_environment(env)

    # get the projector
    U, X´ = left_orth(absorb_left(A, X); positive = true)
    # make diagonal
    X´´ = real(DiagonalTensorMap(X´))
    norm(X´ - X´´) / norm(X) < tol || @warn "Corner not diagonal and real: norm(X´ - X´´)=$(norm(X´ - X´´))"
    # get rid of the signs
    s = zerovector(X)
    for (c, b) in blocks(s)
        b .= sign.(block(X, c))
    end
    norm(X - s * X´´) / norm(X) < tol || @warn "Failed to reconstruct corner signs: residual=$(norm(X - s * X´´))"
    U = absorb_right(U, s) # that should do it
    # U = absorb_left_right(A, X, sdiag_pow(X, -1)) # TODO: maybe this isn't too bad after all...

    # tensor normalize the corner and edge, just like we do in CTMRG
    normalize!(A)
    normalize!(X)

    # make sure U is a proper isometry
    UdU = U' * U
    norm(UdU - DiagonalTensorMap(UdU)) < tol ||
        @warn "Isometry not isometric: ||U' * U - diag(U' * U)|| = $(norm(UdU - DiagonalTensorMap(UdU)))"
    α = tr(UdU) / dim(space(U, numind(U)))
    scale!(U, 1 / sqrt(α))
    norm(UdU - id(space(U, numind(U))')) < tol ||
        @warn "Isometry not isometric: ||U' * U - I|| = $(norm(UdU - id(space(U, numind(U))')))"

    return X, A, U
end

function hermiticize_mps_environment(
        AL::EdgeTensor{S, N},
        AR::EdgeTensor{S, N},
        C::CornerTensor{S},
        GL::EdgeTensor{S, N},
        GR::EdgeTensor{S, N};
        tol = 1.0e-10,
        tol_eigs = 1.0e-14,
    ) where {S, N}

    # match AL and AR
    ARbis = physical_flip(_dag(AL)) # just throw away the original one
    # but check if this was okay to do
    if norm(AR - ARbis) > tol
        init = MPSKit.randomize!(similar(AR, space(AR, 1), space(AR, 1)))
        fid, = MPSKit.fixedpoint(
            flip(MPSKit.TransferMatrix(AR, ARbis)), init, :LM; tol = tol_eigs
        )
        abs(fid) > 1 - tol ||
            @warn "Left and right gauged MPS tensors are not each others adjoint: fid=$(fid)"
        scale!(AL, sqrt(fid')) # absorb the phase to match AL and AR
        ARbis = physical_flip(_dag(AL))
        ALC = absorb_right(AL, C)
        CAR = absorb_left(ARbis, C)
        norm(ALC - CAR) < tol ||
            @warn "Left and right gauged MPS tensors are not each others adjoint: norm(ALC - CAR)=$(norm(ALC - CAR))"
    end

    # make GL Hermitian
    ḠL = physical_flip(_dag(GL))
    if norm(GL - ḠL) > tol
        phase = angle(dot(GL, ḠL))
        scale!(GL, exp(im * phase / 2))
        ḠL = physical_flip(_dag(GL))
        norm(GL - ḠL) < tol ||
            @warn "Left environment is not hermitian enough: norm(GL - ḠL)=$(norm(GL - ḠL))"
    end

    # make GR equal to GR
    GR = physical_flip(GL)

    # symmetrically normalize environments
    nrm = dot(C, PEPSKit.PEPS_C_Hamiltonian(GL, GR) * C)
    scale!(GL, 1 / sqrt(nrm))
    scale!(GR, 1 / sqrt(nrm))

    return AL, AR, C, GL, GR
end

function diagonalize_center(
        AL::TE, AR::TE, C::TC, GL::TE, GR::TE
    ) where {TE <: EdgeTensor, TC <: CornerTensor}
    U, C´, V = svd_compact(C)
    AL´ = absorb_left_right(AL, U', U)
    AR´ = absorb_left_right(AR, V, V')
    GL´ = absorb_left_right(GL, U', U)
    GR´ = absorb_left_right(GR, V, V')
    return AL´, AR´, C´, GL´, GR´
end

function symmetrize_boundary_mps_environment(AL, AR, C, GL, GR; tol = 1.0e-10, tol_eigs = 1.0e-14)

    # STEP 0: diagonalize C, use SVD since by default it's not Hermitian at all
    AL, AR, C, GL, GR = diagonalize_center(AL, AR, C, GL, GR)
    normalize!(C)

    ## STEP 1: make it actually spatially symmetric
    AL, AR, C, GL, GR = hermiticize_mps_environment(AL, AR, C, GL, GR; tol, tol_eigs)

    ## STEP 2: relate the MPS tensors and the environments

    # make sure that GL and AL encode the same MPS
    λ, X = MPSKit.fixedpoint(sqrt(C), :LM; tol = 1.0e-4 * tol) do v
        return edge_transfer_left(v, AL, GL)
    end
    abs(abs(abs(λ) - 1)) < tol || @warn "Nope, not the same: |λ|=$(abs(λ))"
    # absorb global phase into projector
    ϕ = angle(λ)
    AL *= exp(-im * ϕ)
    # fix the corner phase
    ϕ = angle(first(diag(X)[one(sectortype(X))]))
    X *= exp(-im * ϕ)
    # check if it's real and diagonal
    X´ = real(DiagonalTensorMap(X))
    norm(X - X´) < tol || @warn "Failed to make X real: norm(X - X´)=$(norm(X - X´))"
    X = X´
    normalize!(X)
    # check if it actually turns out to be the root of C
    norm(X^2 / norm(X^2) - C) < tol || @warn "Failed to get X from GL and AL: norm(X^2 - C)=$(norm(X^2 - C))"

    # get the normalized symmetric north edge
    A = physical_flip(GL)
    normalize!(A)

    return X, A, AL
end


#
# Characterizing the fixed points
#

# contractions using left-and right projectors
function _contract_northwest(
        C::CornerTensor{S},
        E::EdgeTensor{S, N},
        PL::LeftProjector{S, N},
        PR::RightProjector{S, N},
        O,
    ) where {S, N}
    Ep = physical_flip(E) # have to flip the west edge
    PRP = physical_flip(PR) # have to flip the south edge
    # then we can reuse the renormalization contraction
    return renormalize_northwest_corner(Ep, C, E, PL, PRP, O)
end
function _contract_north(
        E::EdgeTensor{S, N},
        PL::LeftProjector{S, N},
        PR::RightProjector{S, N},
        O,
    ) where {S, N}
    PRp = physical_flip(PR) # have to flip the west edge
    return renormalize_north_edge(E, PL, PRp, O)
end

# then can use this to check if the environment is correct
function check_symmetric_environment(
        network, (C, E), U;
        tol = 1.0e-10, check_gauging_relations = true
    )
    network = InfiniteSquareNetwork(network)

    @assert size(network) == (1, 1) "Non-trivial unit cells not supported yet"

    O = network[1, 1]
    # the right projector is the adjoint of the left projector
    V = physical_flip(U') # TODO: decide whether to flip here or later...

    # check corner and edge normalization
    abs(norm(C) - 1) < tol || @warn "Corner not normalized: nrm=$(abs(norm(C) - 1))"
    abs(norm(E) - 1) < tol || @warn "Edge not normalized: nrm=$(abs(norm(E) - 1))"

    # check isometry conditions
    maybe_iso = U' * U - id(space(U, numind(U))')
    norm(maybe_iso) < tol ||
        @warn "Left projector is not isometric: ||U' * U - id||=$(norm(maybe_iso))"

    maybe_iso = V * V' - id(space(V, 1))
    norm(maybe_iso) < tol ||
        @warn "Right projector is not isometric: ||V * V' - id||=$(norm(maybe_iso))"

    # check gauging relations
    if check_gauging_relations
        tmp_nrm = dot(C^2, C^2 * MPSKit.TransferMatrix(E, E)) / tr(C^4) # compensate for tensor normalization; TODO: handle this better...
        CE = absorb_left(E / sqrt(tmp_nrm), C)
        CEbis = U * C # TODO: fix the normalization on this
        norm(CE - CEbis) < tol ||
            @warn "Left gauging relation not satisfied: norm(CE - CEbis)=$(norm(CE - CEbis))"
        EC = absorb_right(E / sqrt(tmp_nrm), C)
        ECbis = repartition_left(C * V) # TODO: fix the normalization on this
        norm(EC - ECbis) < tol ||
            @warn "Right gauging relation not satisfied: norm(EC - ECbis)=$(norm(EC - ECbis))"
    end

    # check corner characteristic equation
    C´ = _contract_northwest(C, E, U, V, O)
    λC = dot(C, C´)
    norm(C´ / λC - C) < tol ||
        @warn "Corner characteristic equation not satisfied: norm(C´ / λC - C)=$(norm(C´ / λC - C))"

    # check edge characteristic equation
    E´ = _contract_north(E, U, V, O)
    λE = dot(E, E´)
    norm(E´ / λE - E) < tol ||
        @warn "Edge characteristic equation not satisfied: norm(E´ / λE - E)=$(norm(E´ / λE - E))"

    return nothing
end

# check a boundary-MPS environment
function check_top_boundary_mps_environment(
        network,
        (AL, AR, C, GL, GR)::SymmetricBoundaryMPSEnv,
        N;
        tol = 1.0e-10,
    )
    O = network[1, 1]

    ## Check isometry conditions
    maybe_iso = AL' * AL - id(space(AL, numind(AL))')
    norm(maybe_iso) < tol ||
        @warn "Left gauged MPS tensor is not isometric: norm(AL' * AL - id)=$(norm(maybe_iso))"
    maybe_iso = repartition_right(AR) * repartition_right(AR)' - id(space(AR, 1))
    norm(maybe_iso) < tol ||
        @warn "Right gauged MPS tensor is not isometric: norm(AR * AR' - id)=$(norm(maybe_iso))"

    ## Normalization
    abs(norm(C) - 1) < tol || @warn "MPS not normalized: nrm=$(norm(C))"

    ## Gauging conditions
    AC = absorb_right(AL, C)
    AC´ = absorb_left(AR, C)
    norm(AC - AC´) < tol ||
        @warn "Left and right AC tensors are not equal: norm(AC - AC´)=$(norm(AC - AC´))"

    ## Environment characteristic equations
    GL´ = MPSKit.transfer_left(GL, O, AL, AL)
    norm(GL´ / dot(GL, GL´) * norm(GL)^2 - GL) < tol ||
        @warn "Left environment not an eigenvector: norm(GL´ / λL - GL)=$(norm(GL´ / dot(GL, GL´) * norm(GL)^2 - GL))"
    GR´ = MPSKit.transfer_right(GR, O, AR, AR)
    norm(GR´ / dot(GR, GR´) * norm(GR)^2 - GR) < tol ||
        @warn "Right environment not an eigenvector: norm(GR´ / λR - GR)=$(norm(GR´ / dot(GR, GR´) * norm(GR)^2 - GR))"

    ## Center tensor characteristic equations
    AC´ = PEPSKit.PEPS_AC_Hamiltonian(GL, O, GR) * AC
    norm(AC´ / dot(AC, AC´) * norm(AC)^2 - AC) < tol ||
        @warn "AC not an eigenvector: norm(AC´ / λAC - AC)=$(norm(AC´ / dot(AC, AC´) * norm(AC)^2 - AC))"
    C´ = PEPSKit.PEPS_C_Hamiltonian(GL, GR) * C
    norm(C´ / dot(C, C´) - C) < tol ||
        @warn "C not an eigenvector: norm(C´ / λC - C)=$(norm(C´ / dot(C, C´) - C))"

    return nothing
end

#
# Fixed-point equations to be used for optimization
#

# partial contractions for different networks

# west edge and its right projector, including the corner
function contract_UdEwC(
        C::CornerTensor{S}, Ew::EdgeTensor{S, 3}, Ud::RightProjector{S, 3}, O::PEPSSandwich
    ) where {S}
    @tensor UdEwC[χ_S; χ_NNW D_N_a D_N_b D_E_a D_E_b] :=
        Ud[χ_S; χ_WSW D_S_a D_S_b] *
        Ew[χ_WSW D_W_a D_W_b; χ_WNW] *
        C[χ_WNW; χ_NNW] * # already include the corner
        ket(O)[4; D_N_a D_E_a D_S_a D_W_a] *
        conj(bra(O)[4; D_N_b D_E_b D_S_b D_W_b])
    return UdEwC
end
function contract_UdEwC(
        C::CornerTensor{S}, Ew::EdgeTensor{S, 2}, Ud::RightProjector{S, 2}, O::PartitionFunctionTensor
    ) where {S}
    @tensor UdEwC[χ_S; χ_NNW D_N D_E] :=
        Ud[χ_S; χ_WSW D_S] *
        Ew[χ_WSW D_W; χ_WNW] *
        C[χ_WNW; χ_NNW] * # already include the corner
        O[D_W D_S; D_N D_E]
    return UdEwC
end

# north edge and its left projector
function contract_EnVd(
        En::EdgeTensor{S, 3}, Vd::LeftProjector{S, 3}, O::PEPSSandwich
    ) where {S}
    @autoopt @tensor EnVd[χ_NNW D_W_a D_W_b D_S_a D_S_b; χ_E] :=
        Vd[χ_NNE D_E_a D_E_b; χ_E] *
        En[χ_NNW D_N_a D_N_b; χ_NNE] *
        ket(O)[d; D_N_a D_E_a D_S_a D_W_a] *
        conj(bra(O)[d; D_N_b D_E_b D_S_b D_W_b])
    return EnVd
end
function contract_EnVd(
        En::EdgeTensor{S, 2}, Vd::LeftProjector{S, 2}, O::PartitionFunctionTensor
    ) where {S}
    @autoopt @tensor EnVd[χ_NNW D_W D_S; χ_E] :=
        Vd[χ_NNE D_E; χ_E] *
        En[χ_NNW D_N; χ_NNE] *
        O[D_W D_S; D_N D_E]
    return EnVd
end

# northwest enlarged corner with its right projector
function contract_UdEwCEn(UdEwC::RightProjector{S, 5}, En::EdgeTensor{S, 3}) where {S}
    @tensor UdEwCEn[-1; -2 -3 -4] := UdEwC[-1; 1 2 3 -3 -4] * En[1 2 3; -2]
    return UdEwCEn
end
function contract_UdEwCEn(UdEwC::RightProjector{S, 3}, En::EdgeTensor{S, 2}) where {S}
    @tensor UdEwCEn[-1; -2 -3] := UdEwC[-1; 1 2 -3] * En[1 2; -2]
    return UdEwCEn
end

# northwest enlarged corner with its left projector
function contract_EwCEnVd(Ew::EdgeTensor{S, 3}, C::CornerTensor{S}, EnVd::LeftProjector{S, 5}) where {S}
    @autoopt @tensor EwCEnVd[χ_WSW D_S_a D_S_b; χ_E] :=
        Ew[χ_WSW D_W_a D_W_b; χ_WNW] *
        C[χ_WNW; χ_NNW] *
        EnVd[χ_NNW D_W_a D_W_b D_S_a D_S_b; χ_E]
    return EwCEnVd
end
function contract_EwCEnVd(Ew::EdgeTensor{S, 2}, C::CornerTensor{S}, EnVd::LeftProjector{S, 3}) where {S}
    @autoopt @tensor EwCEnVd[χ_WSW D_S; χ_E] :=
        Ew[χ_WSW D_W; χ_WNW] *
        C[χ_WNW; χ_NNW] *
        EnVd[χ_NNW D_W D_S; χ_E]
    return EwCEnVd
end

# north edge renormalization
function contract_E´(Ud::RightProjector{S, 3}, EnVd::LeftProjector{S, 5}) where {S}
    @tensor E´[-1 -2 -3; -4] := Ud[-1; 1 2 3] * EnVd[1 2 3 -2 -3; -4]
    return E´
end
function contract_E´(Ud::RightProjector{S, 2}, EnVd::LeftProjector{S, 3}) where {S}
    @tensor E´[-1 -2; -3] := Ud[-1; 1 2] * EnVd[1 2 -2; -3]
    return E´
end

# north edge and its left projector, contracted with the rest of the northwest enlarged
# corner and the nullspace of the right projector
function contract_ULdEwCEnVd(
        Ew::EdgeTensor{S, 3},
        C::CornerTensor{S},
        EnVd::LeftProjector{S, 5},
        ULd::RightProjector{S, 3},
    ) where {S}
    @autoopt @tensor ULdEwCEnVd[χ_S; χ_E] :=
        EnVd[χ_NNW D_W_a D_W_b D_S_a D_S_b; χ_E] *
        C[χ_WNW; χ_NNW] *
        Ew[χ_WSW D_W_a D_W_b; χ_WNW] *
        ULd[χ_S; χ_WSW D_S_a D_S_b]
    return ULdEwCEnVd
end
function contract_ULdEwCEnVd(
        Ew::EdgeTensor{S, 2},
        C::CornerTensor{S},
        EnVd::LeftProjector{S, 3},
        ULd::RightProjector{S, 2},
    ) where {S}
    @autoopt @tensor ULdEwCEnVd[χ_S; χ_E] :=
        EnVd[χ_NNW D_W D_S; χ_E] *
        C[χ_WNW; χ_NNW] *
        Ew[χ_WSW D_W; χ_WNW] *
        ULd[χ_S; χ_WSW D_S]
    return ULdEwCEnVd
end

function generate_symmetric_characteristic_equation(
        Cfp::CornerTensor,
        Efp::EdgeTensor, # unused
        Ufp::LeftProjector,
        ULfp::LeftProjector,
    )

    iC = sdiag_pow(real(DiagonalTensorMap(Cfp)), -1)
    ULd = ULfp'

    function symmetric_characteristic_equation(state, C, E, u)
        network = InfiniteSquareNetwork(state)
        O = network[1, 1]

        # project input
        C = project_hermitian(C)
        E = project_hermitian(E)

        # assuming 'eigenvalue decomposition' of enlarged corner as ECE = U * S * V
        # where now sectretly V = U†
        U = Ufp + ULfp * u # left isometry
        Ep = physical_flip(E) # edge (west or south)

        # then the 'right projector' (which goes on the left side) is U†
        Ud = U'

        # evaluate partial contractions to reuse
        # north edge and its left projector
        EnVd = contract_EnVd(E, U, O)
        EwCEnVd = contract_EwCEnVd(Ep, C, EnVd)

        # F1: corner
        C´ = Ud * EwCEnVd
        C´ = project_hermitian(C´) # project output
        λ_C = dot(C, C´)
        F1 = C´ / λ_C - C

        # F2: edge
        E´ = contract_E´(Ud, EnVd)
        E´ = project_hermitian(E´) # project output
        λ_E = dot(E, E´)
        F2 = E´ / λ_E - E

        # F3: u
        ULdEwCEnVd = ULd * EwCEnVd
        F3 = (ULdEwCEnVd * iC) / λ_C - u

        return F1, F2, F3
    end

    return symmetric_characteristic_equation
end

# generator for the characteristic equations, legacy expanded version
function generate_expanded_symmetric_characteristic_equation(
        Cfp::CornerTensor,
        Efp::EdgeTensor, # unused
        Ufp::LeftProjector,
        ULfp::LeftProjector,
    )

    iC = sdiag_pow(real(DiagonalTensorMap(Cfp)), -1)
    Vfp = Ufp'
    VRfp = ULfp'

    ULd = ULfp'
    VRd = ULfp

    function expanded_symmetric_characteristic_equation(state, C, E, u, v)
        network = InfiniteSquareNetwork(state)
        O = network[1, 1]

        # project input
        C = project_hermitian(C)
        E = project_hermitian(E)

        # assuming 'eigenvalue decomposition' of enlarged corner as ECE = U * S * V
        # where now sectretly V = U†
        U = Ufp + ULfp * u # left isometry
        V = Vfp + v * VRfp # right isometry
        Ep = physical_flip(E) # edge (west or south)

        # then the 'left projector' (which goes on the right side) is V†
        # and the 'right projector' (which goes on the left side) is U†
        Ud = U'
        Vd = V'

        # evaluate partial contractions to reuse
        # west edge and its right projector, including the corner
        UdEwC = contract_UdEwC(C, Ep, Ud, O)
        # north edge and its left projector
        EnVd = contract_EnVd(E, Vd, O)

        # F1: corner
        UdEwCEn = contract_UdEwCEn(UdEwC, E)
        C´ = UdEwCEn * Vd
        C´ = project_hermitian(C´) # project output
        λ_C = dot(C, C´)
        F1 = C´ / λ_C - C

        # F2: edge
        E´ = contract_E´(Ud, EnVd)
        E´ = project_hermitian(E´) # project output
        λ_E = dot(E, E´)
        F2 = E´ / λ_E - E

        # F3: u
        ULdEwCEnVd = contract_ULdEwCEnVd(Ep, C, EnVd, ULd)
        F3 = (ULdEwCEnVd * iC) / λ_C - u

        # F4: v
        UdEwCEnVRd = UdEwCEn * VRd
        F4 = (iC * UdEwCEnVRd) / λ_C - v

        return F1, F2, F3, F4
    end

    return expanded_symmetric_characteristic_equation
end
