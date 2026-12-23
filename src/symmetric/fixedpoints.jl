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

# the single-site case of the boundary MPS `diagonalize_center`
function diagonalize_center(
        AL::TE, AR::TE, C::TC, GL::TE, GR::TE
    ) where {TE <: EdgeTensor, TC <: CornerTensor}
    return _single_site(diagonalize_center(_cell((AL, AR, C, GL, GR))...))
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


# check a boundary-MPS environment
function check_top_boundary_mps_environment(
        network,
        (AL, AR, C, GL, GR)::NTuple{5, AbstractTensorMap},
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

function generate_symmetric_characteristic_equation(
        Cfp::CornerTensor,
        Efp::EdgeTensor, # unused
        Ufp::LeftProjector;
        projector_alg = C4vEighProjector(),
        getsite = getindex,
    )

    iC = _c4v_corner_inverse(projector_alg, Cfp) # diagonal for the eigh projector, full for the QR one
    allocator = TensorOperations.DefaultAllocator()

    # Orthogonal complement without forming a null space: `U_L U_L^† = 1 - U_{fp} U_{fp}^†`.
    perp(x) = x - Ufp * (Ufp' * x)

    function symmetric_characteristic_equation(n, C, E, u)
        O = getsite(n, 1, 1)

        # project input
        C = project_hermitian(C)
        E = project_hermitian(E)

        # assuming 'eigenvalue decomposition' of enlarged corner as ECE = U * S * V
        # where now sectretly V = U†
        U = Ufp + perp(u) # left isometry
        Ep = physical_flip(E) # edge (west or south)

        # then the 'right projector' (which goes on the left side) is U†
        Ud = U'

        # evaluate partial contractions to reuse
        # north edge and its left projector
        EnVd = PEPSKit.contract_EnVd(E, U, O, allocator)
        EwCEnVd = PEPSKit.contract_EwCEnVd(Ep, C, EnVd, allocator)

        # F1: corner
        C´ = Ud * EwCEnVd
        C´ = project_hermitian(C´) # project output
        λ_C = dot(C, C´)
        F1 = C - C´ / λ_C

        # F2: edge
        E´ = PEPSKit.contract_E´(Ud, EnVd, allocator)
        E´ = project_hermitian(E´) # project output
        λ_E = dot(E, E´)
        F2 = E - E´ / λ_E

        # F3: u
        F3 = u - (perp(EwCEnVd) * iC) / λ_C

        return F1, F2, F3
    end

    return symmetric_characteristic_equation
end
