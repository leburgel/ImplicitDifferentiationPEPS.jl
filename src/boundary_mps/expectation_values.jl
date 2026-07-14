#
# Expectation values and contractions for boundary MPS environments
#


## Asymmetric case

# network value

function PEPSKit.network_value(n::InfiniteSquareNetwork, env::BoundaryMPSEnv)
    @assert size(n) == (1, 1) "Currently only single-site unit cells are supported..."
    O = n[1, 1]
    ALt, _, _, _, ARb, = env
    Gnum0 = randn(
        scalartype(ALt),
        space(ARb, numind(ARb))' ⊗ _elementwise_dual(west_virtualspace(O)) ← space(ALt, 1)
    )
    gdenom0 = randn(
        scalartype(ALt),
        space(ARb, numind(ARb))' ← space(ALt, 1),
    )
    λnum, = MPSKit.fixedpoint(Gnum0, :LM; tol = 1.0e-12) do G
        return edge_transfer_left(G, O, ALt, ARb)
    end
    λdenom, = MPSKit.fixedpoint(gdenom0, :LM; tol = 1.0e-12) do g
        return edge_transfer_left(g, ALt, ARb)
    end

    return λnum / λdenom
end

# onsite

function contract_onsite_operator(
        O::SquareTensorMap{S, 1},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::BoundaryMPSEnv,
    ) where {S}

    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, = env
    # TODO: only do this once
    ACt = (absorb_right(ALt, Ct) + absorb_left(ARt, Ct)) / 2
    ACb = (absorb_right(ALb, Cb) + absorb_left(ARb, Cb)) / 2
    t = ket[1, 1]
    b = bra[1, 1]

    @autoopt @tensor o =
        ACt[χ_NW D_N_above D_N_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        ACb[χ_SE D_S_above D_S_below; χ_SW] *
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        t[d_ket; D_N_above D_E_above D_S_above D_W_above] *
        conj(b[d_bra; D_N_below D_E_below D_S_below D_W_below]) *
        O[d_bra; d_ket]

    return o
end

function contract_onsite_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::BoundaryMPSEnv,
    )

    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, = env
    # TODO: only do this once
    ACt = (absorb_right(ALt, Ct) + absorb_left(ARt, Ct)) / 2
    ACb = (absorb_right(ALb, Cb) + absorb_left(ARb, Cb)) / 2
    t = ket[1, 1]
    b = bra[1, 1]

    @autoopt @tensor o =
        ACt[χ_NW D_N_above D_N_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        ACb[χ_SE D_S_above D_S_below; χ_SW] *
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        t[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(b[d; D_N_below D_E_below D_S_below D_W_below])

    return o
end

# horizontal nearest neighbor

function contract_horizontal_nn_operator(
        O::SquareTensorMap{S, 2},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::BoundaryMPSEnv,
    ) where {S}

    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, = env
    A1t = absorb_right(ALt, Ct)
    A2t = ARt
    A1b = ARb
    A2b = absorb_right(ALb, Cb)
    t1 = ket[1, 1]
    t2 = ket[1, 1]
    b1 = bra[1, 1]
    b2 = bra[1, 1]

    @autoopt @tensor o =
        A1t[χ_NW D_N1_above D_N1_below; χ_N] *
        A2t[χ_N D_N2_above D_N2_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        A2b[χ_SE D_S2_above D_S2_below; χ_S] *
        A1b[χ_S D_S1_above D_S1_below; χ_SW] *
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        t1[d_ket1; D_N1_above D_above D_S1_above D_W_above] *
        t2[d_ket2; D_N2_above D_E_above D_S2_above D_above] *
        conj(b1[d_bra1; D_N1_below D_below D_S1_below D_W_below]) *
        conj(b2[d_bra2; D_N2_below D_E_below D_S2_below D_below]) *
        O[d_bra1 d_bra2; d_ket1 d_ket2]

    return o
end

function contract_horizontal_nn_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::BoundaryMPSEnv,
    )

    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, = env
    A1t = absorb_right(ALt, Ct)
    A2t = ARt
    A1b = ARb
    A2b = absorb_right(ALb, Cb)
    t1 = ket[1, 1]
    t2 = ket[1, 1]
    b1 = bra[1, 1]
    b2 = bra[1, 1]

    @autoopt @tensor o =
        A1t[χ_NW D_N1_above D_N1_below; χ_N] *
        A2t[χ_N D_N2_above D_N2_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        A2b[χ_SE D_S2_above D_S2_below; χ_S] *
        A1b[χ_S D_S1_above D_S1_below; χ_SW] *
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        t1[d1; D_N1_above D_above D_S1_above D_W_above] *
        t2[d2; D_N2_above D_E_above D_S2_above D_above] *
        conj(b1[d1; D_N1_below D_below D_S1_below D_W_below]) *
        conj(b2[d2; D_N2_below D_E_below D_S2_below D_below])

    return o
end

# vertical nearest neighbor

function contract_vertical_nn_operator(
        O::SquareTensorMap{S, 2},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::BoundaryMPSEnv,
    ) where {S}

    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, GLt, GRt, = env
    # TODO: only do this once
    ACt = (absorb_right(ALt, Ct) + absorb_left(ARt, Ct)) / 2
    ACb = (absorb_right(ALb, Cb) + absorb_left(ARb, Cb)) / 2
    t1 = ket[1, 1]
    t2 = ket[1, 1]
    b1 = bra[1, 1]
    b2 = bra[1, 1]

    @autoopt @tensor o =
        ACt[χ_NW D_N_above D_N_below; χ_NE] *
        GRt[χ_NE D_E1_above D_E1_below; χ_E] *
        GR[χ_E D_E2_above D_E2_below; χ_SE] *
        ACb[χ_SE D_S_above D_S_below; χ_SW] *
        GL[χ_SW D_W2_above D_W2_below; χ_W] *
        GLt[χ_W D_W1_above D_W1_below; χ_NW] *
        t1[d_ket1; D_N_above D_E1_above D_above D_W1_above] *
        t2[d_ket2; D_above D_E2_above D_S_above D_W2_above] *
        conj(b1[d_bra1; D_N_below D_E1_below D_below D_W1_below]) *
        conj(b2[d_bra2; D_below D_E2_below D_S_below D_W2_below]) *
        O[d_bra1 d_bra2; d_ket1 d_ket2]

    return o
end

function contract_vertical_nn_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::BoundaryMPSEnv,
    )

    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, GLt, GRt = env
    # TODO: only do this once
    ACt = (absorb_right(ALt, Ct) + absorb_left(ARt, Ct)) / 2
    ACb = (absorb_right(ALb, Cb) + absorb_left(ARb, Cb)) / 2
    t1 = ket[1, 1]
    t2 = ket[1, 1]
    b1 = bra[1, 1]
    b2 = bra[1, 1]

    @autoopt @tensor o =
        ACt[χ_NW D_N_above D_N_below; χ_NE] *
        GRt[χ_NE D_E1_above D_E1_below; χ_E] *
        GR[χ_E D_E2_above D_E2_below; χ_SE] *
        ACb[χ_SE D_S_above D_S_below; χ_SW] *
        GL[χ_SW D_W2_above D_W2_below; χ_W] *
        GLt[χ_W D_W1_above D_W1_below; χ_NW] *
        t1[d1; D_N_above D_E1_above D_above D_W1_above] *
        t2[d2; D_above D_E2_above D_S_above D_W2_above] *
        conj(b1[d1; D_N_below D_E1_below D_below D_W1_below]) *
        conj(b2[d2; D_below D_E2_below D_S_below D_W2_below])

    return o
end

function PEPSKit.contract_local_tensor(
        ind::Tuple{Int, Int}, O::PartitionFunctionTensor, env::BoundaryMPSEnv
    )
    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, = env
    ACt = (absorb_right(ALt, Ct) + absorb_left(ARt, Ct)) / 2
    ACb = (absorb_right(ALb, Cb) + absorb_left(ARb, Cb)) / 2

    return PEPSKit._contract_site(ACt, ACb, GL, GR, O)
end
function PEPSKit._contract_site(
        ind::Tuple{Int, Int}, network::InfiniteSquareNetwork, env::BoundaryMPSEnv
    )
    @assert size(network) == (1, 1) "Only supports single-site unit cells."

    ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, = env
    ACt = (absorb_right(ALt, Ct) + absorb_left(ARt, Ct)) / 2
    ACb = (absorb_right(ALb, Cb) + absorb_left(ARb, Cb)) / 2

    return PEPSKit._contract_site(ACt, ACb, GL, GR, network[1, 1])
end
function PEPSKit._contract_site(
        ACt::EdgeTensor{S, 2},
        ACb::EdgeTensor{S, 2},
        GL::EdgeTensor{S, 2},
        GR::EdgeTensor{S, 2},
        O::PartitionFunctionTensor,
    ) where {S}
    @autoopt @tensor o =
        ACt[χ_NW D_N; χ_NE] *
        GR[χ_NE D_E; χ_SE] *
        ACb[χ_SE D_S; χ_SW] *
        GL[χ_SW D_W; χ_NW] *
        O[D_W D_S; D_N D_E]

    return o
end


## Symmetric case

# network value
function PEPSKit.network_value(n::InfiniteSquareNetwork, env::SymmetricBoundaryMPSEnv)
    @assert size(n) == (1, 1) "Currently only single-site unit cells are supported..."
    O = n[1, 1]
    AL, AR, C, GL, GR = env
    AC = (absorb_right(AL, C) + absorb_left(AR, C)) / 2
    AC´ = PEPSKit.PEPS_AC_Hamiltonian(GL, O, GR) * AC
    λ = dot(AC, AC´)
    return λ
end


# onsite

function contract_onsite_operator(
        O::SquareTensorMap{S, 1},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::SymmetricBoundaryMPSEnv,
    ) where {S}

    AL, AR, C, GL, GR = env
    # TODO: only do this once
    AC = (absorb_right(AL, C) + absorb_left(AR, C)) / 2
    t = ket[1, 1]
    b = bra[1, 1]

    @autoopt @tensor o =
        AC[χ_NW D_N_above D_N_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        conj(AC[χ_SW D_S_above D_S_below; χ_SE]) *
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        t[d_ket; D_N_above D_E_above D_S_above D_W_above] *
        conj(b[d_bra; D_N_below D_E_below D_S_below D_W_below]) *
        O[d_bra; d_ket]

    return o
end

function contract_onsite_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::SymmetricBoundaryMPSEnv,
    )

    AL, AR, C, GL, GR = env
    # TODO: only do this once
    AC = (absorb_right(AL, C) + absorb_left(AR, C)) / 2
    t = ket[1, 1]
    b = bra[1, 1]

    @autoopt @tensor o =
        AC[χ_NW D_N_above D_N_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        conj(AC[χ_SW D_S_above D_S_below; χ_SE]) *
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        t[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(b[d; D_N_below D_E_below D_S_below D_W_below])

    return o
end

# horizontal nearest neighbor

function contract_horizontal_nn_operator(
        O::SquareTensorMap{S, 2},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::SymmetricBoundaryMPSEnv,
    ) where {S}

    AL, AR, C, GL, GR = env
    A1 = absorb_right(AL, C)
    A2 = AR
    t1 = ket[1, 1]
    t2 = ket[1, 1]
    b1 = bra[1, 1]
    b2 = bra[1, 1]

    @autoopt @tensor o =
        A1[χ_NW D_N1_above D_N1_below; χ_N] *
        A2[χ_N D_N2_above D_N2_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        conj(A2[χ_S D_S2_above D_S2_below; χ_SE]) *
        conj(A1[χ_SW D_S1_above D_S1_below; χ_S]) *
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        t1[d_ket1; D_N1_above D_above D_S1_above D_W_above] *
        t2[d_ket2; D_N2_above D_E_above D_S2_above D_above] *
        conj(b1[d_bra1; D_N1_below D_below D_S1_below D_W_below]) *
        conj(b2[d_bra2; D_N2_below D_E_below D_S2_below D_below]) *
        O[d_bra1 d_bra2; d_ket1 d_ket2]

    return o
end

function contract_horizontal_nn_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::SymmetricBoundaryMPSEnv,
    )

    AL, AR, C, GL, GR = env
    A1 = absorb_right(AL, C)
    A2 = AR
    t1 = ket[1, 1]
    t2 = ket[1, 1]
    b1 = bra[1, 1]
    b2 = bra[1, 1]

    @autoopt @tensor o =
        A1[χ_NW D_N1_above D_N1_below; χ_N] *
        A2[χ_N D_N2_above D_N2_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        conj(A2[χ_S D_S2_above D_S2_below; χ_SE]) *
        conj(A1[χ_SW D_S1_above D_S1_below; χ_S]) *
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        t1[d1; D_N1_above D_above D_S1_above D_W_above] *
        t2[d2; D_N2_above D_E_above D_S2_above D_above] *
        conj(b1[d1; D_N1_below D_below D_S1_below D_W_below]) *
        conj(b2[d2; D_N2_below D_E_below D_S2_below D_below])

    return o
end

# vertical nearest neighbor

function contract_vertical_nn_operator(
        O::SquareTensorMap{S, 2},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::SymmetricBoundaryMPSEnv,
    ) where {S}

    AL, AR, C, GL, GR = env
    # TODO: only do this once
    AC = (absorb_right(AL, C) + absorb_left(AR, C)) / 2
    t1 = ket[1, 1]
    t2 = ket[1, 1]
    b1 = bra[1, 1]
    b2 = bra[1, 1]

    @autoopt @tensor o =
        AC[χ_NW D_N_above D_N_below; χ_NE] *
        GR[χ_NE D_E1_above D_E1_below; χ_E] *
        GR[χ_E D_E2_above D_E2_below; χ_SE] *
        conj(AC[χ_SW D_S_above D_S_below; χ_SE]) *
        GL[χ_SW D_W2_above D_W2_below; χ_W] *
        GL[χ_W D_W1_above D_W1_below; χ_NW] *
        t1[d_ket1; D_N_above D_E1_above D_above D_W1_above] *
        t2[d_ket2; D_above D_E2_above D_S_above D_W2_above] *
        conj(b1[d_bra1; D_N_below D_E1_below D_below D_W1_below]) *
        conj(b2[d_bra2; D_below D_E2_below D_S_below D_W2_below]) *
        O[d_bra1 d_bra2; d_ket1 d_ket2]

    return o
end

function contract_vertical_nn_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::SymmetricBoundaryMPSEnv,
    )

    AL, AR, C, GL, GR = env
    # TODO: only do this once
    AC = (absorb_right(AL, C) + absorb_left(AR, C)) / 2
    t1 = ket[1, 1]
    t2 = ket[1, 1]
    b1 = bra[1, 1]
    b2 = bra[1, 1]

    @autoopt @tensor o =
        AC[χ_NW D_N_above D_N_below; χ_NE] *
        GR[χ_NE D_E1_above D_E1_below; χ_E] *
        GR[χ_E D_E2_above D_E2_below; χ_SE] *
        conj(AC[χ_SW D_S_above D_S_below; χ_SE]) *
        GL[χ_SW D_W2_above D_W2_below; χ_W] *
        GL[χ_W D_W1_above D_W1_below; χ_NW] *
        t1[d1; D_N_above D_E1_above D_above D_W1_above] *
        t2[d2; D_above D_E2_above D_S_above D_W2_above] *
        conj(b1[d1; D_N_below D_E1_below D_below D_W1_below]) *
        conj(b2[d2; D_below D_E2_below D_S_below D_W2_below])

    return o
end

function PEPSKit.contract_local_tensor(
        ind::Tuple{Int, Int}, O::PartitionFunctionTensor, env::SymmetricBoundaryMPSEnv
    )
    AL, AR, C, GL, GR = env
    AC = (absorb_right(AL, C) + absorb_left(AR, C)) / 2

    return PEPSKit._contract_site(AC, GL, GR, O)
end
function PEPSKit._contract_site(
        ind::Tuple{Int, Int}, network::InfiniteSquareNetwork, env::SymmetricBoundaryMPSEnv
    )
    @assert size(network) == (1, 1) "Only supports single-site unit cells."

    AL, AR, C, GL, GR = env
    AC = (absorb_right(AL, C) + absorb_left(AR, C)) / 2

    return PEPSKit._contract_site(AC, GL, GR, network[1, 1])
end
function PEPSKit._contract_site(
        AC::EdgeTensor{S, 2},
        GL::EdgeTensor{S, 2},
        GR::EdgeTensor{S, 2},
        O::PartitionFunctionTensor,
    ) where {S}
    @autoopt @tensor o =
        AC[χ_NW D_N; χ_NE] *
        GR[χ_NE D_E; χ_SE] *
        conj(AC[χ_SW D_S; χ_SE]) *
        GL[χ_SW D_W; χ_NW] *
        O[D_W D_S; D_N D_E]

    return o
end
