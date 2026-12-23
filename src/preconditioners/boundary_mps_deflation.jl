#
# Block-triangular recombination of the boundary MPS characteristic equations
#

# The slow modes of the boundary MPS linear problem rotate a kept direction i of a bond into a
# discarded direction j, with ratio r = σ_j/σ_i of the singular values of the two-site matrix
# Ψ₂ = H_{A_C2}(A_L C A_R) of that bond. They are spread over the isometry and environment variables,
# so the recombination is block-lower-triangular in the isometry and centre variables s and the
# environment variables g:
#
#     w_s = S̃⁻¹ z_s,   w_g = z_g − A_gs w_s,
#
# where S̃⁻¹ inverts the block (x, y) ↦ (x − r ȳ, y − r x̄) of each pair on the isometry variables
# (x = W_jᴴ l Y_i, y = Z_iᴴ r B_j) and A_gs is the environment part of the linearized centre
# tensor equations, which only goes through the adjoints of H with respect to the environments,
# and whose environment block is approximated by the identity.
# The kept vectors (Y, Z) come from the SVD of A_Lᴴ Ψ₂ A_Rᴴ, the discarded ones (W, B) from that of
# P⊥_L Ψ₂ P⊥_R, block by block in the coupled sectors. On several rows the coupling between the MPS
# rows is not inverted, which leaves the gradient unchanged.

"""
$(TYPEDEF)

Block-lower-triangular recombination of the characteristic equations of `SymmetricBoundaryMPS`
and `BoundaryMPS`, which conditions the linear solve of [`ExperimentalImplicitGradient`](@ref)
without changing the gradient. It inverts the slow pair modes on the isometry variables of every
bond in closed form, from the SVD of the two-site matrix of that bond, and corrects the environment
variables with the environment part of the linearized centre tensor equations. Implemented for an
`InfinitePEPS` on any unit cell. By default the discarded singular vectors come from a block-Krylov
SVD without forming the two-site matrix; `dense = true` takes its dense SVD instead.

## Fields

$(TYPEDFIELDS)

## Constructors

    BoundaryMPSDeflation(; ratio = 0.5, dense = false, oversampling = 8, solver = BlockKrylovSolver(; maxiter = 1, tol = 1.0e-8))
"""
struct BoundaryMPSDeflation <: ImplicitPreconditioner
    "smallest ratio ``σ_j/σ_i`` of a discarded to a kept singular value whose pair is inverted"
    ratio::Float64
    "find the discarded singular vectors by a dense SVD rather than a block-Krylov one (default)"
    dense::Bool
    "discarded singular vectors per sector beyond the kept dimension, for `dense = false`"
    oversampling::Int
    "settings of the block-Krylov SVD, for `dense = false`"
    solver::BlockKrylovSolver
end
function BoundaryMPSDeflation(;
        ratio = 0.5, dense = false, oversampling = 8, solver = BlockKrylovSolver(; maxiter = 1, tol = 1.0e-8)
    )
    return BoundaryMPSDeflation(ratio, dense, oversampling, solver)
end
PRECONDITIONER_SYMBOLS[:BoundaryMPSDeflation] = BoundaryMPSDeflation

# the CTMRG rules
_bmps_only(alg) = throw(ArgumentError("BoundaryMPSDeflation is only supported for SymmetricBoundaryMPS and BoundaryMPS, not for $(nameof(typeof(alg)))"))
_isometry_block_inverse(::BoundaryMPSDeflation, alg::CTMRGAlgorithm, args...) = _bmps_only(alg)

# the boundary MPS rules, which need the environment VJP itself
_boundary_mps_equation_recombination(::Nothing, alg, state, env, vjp_env) = identity
function _boundary_mps_equation_recombination(b::BoundaryMPSDeflation, alg::SymmetricBoundaryMPS, state, env, vjp_env)
    _check_boundary_mps_deflation(state, env)
    pairs = ((_boundary_mps_pairs(env, InfiniteSquareNetwork(state), b), 1, 2, identity),)
    return _block_triangular_recombination(vjp_env, pairs, (1, 2, 3), (4, 5))
end
function _boundary_mps_equation_recombination(b::BoundaryMPSDeflation, alg::BoundaryMPS, state, env, vjp_env)
    _check_boundary_mps_deflation(state, env)
    network = InfiniteSquareNetwork(state)
    # the bottom MPS in the frame of the rotated network, where it is a top MPS
    pairs = (
        (_boundary_mps_pairs(_top(env), network, b), 1, 2, identity),
        (_boundary_mps_pairs(_bottom(env), bottom_network(network), b), 6, 7, rotate_sites),
    )
    # variables (lt, rt, ct, glt, grt, lb, rb, cb, glb, grb, gl, gr)
    return _block_triangular_recombination(vjp_env, pairs, (1, 2, 3, 6, 7, 8), (4, 5, 9, 10, 11, 12))
end
function _boundary_mps_equation_recombination(b::ImplicitPreconditioner, alg, state, env, vjp_env)
    throw(ArgumentError("$(nameof(typeof(b))) is not supported for $(nameof(typeof(alg))), use BoundaryMPSDeflation"))
end

function _check_boundary_mps_deflation(state, env)
    state isa InfinitePEPS ||
        throw(ArgumentError("BoundaryMPSDeflation is only implemented for an InfinitePEPS"))
    return nothing
end

# M(z): S̃⁻¹ on the isometry and centre variables `sidx`, then the environment variables `gidx`
# corrected by `vjp_env` applied to (w_s, 0)
function _block_triangular_recombination(vjp_env, pairs, sidx, gidx)
    return function (z)
        w = collect(Any, z)
        for i in eachindex(w)
            w[i] = i in sidx ? z[i] : zerovector(z[i])
        end
        for (p, il, ir, frame) in pairs
            l′, r′ = _pair_inverse(frame(z[il]), frame(z[ir]), p)
            w[il], w[ir] = frame(l′), frame(r′)
        end
        a = _environment_part(vjp_env, Tuple(w), gidx)
        for (k, i) in enumerate(gidx)
            w[i] = add(z[i], a[k], -1)
        end
        return Tuple(w)
    end
end

# environment part of the VJP of (w_s, 0), by the partial hand-written VJP when available
_environment_part(vjp::Union{BoundaryMPSEnvVJP, FullBoundaryMPSEnvVJP}, w, gidx) = environment_cotangents(vjp, w)
_environment_part(vjp, w, gidx) = (a = vjp(w); map(i -> unthunk(a[i]), gidx))

# pair data of one bond per sector: discarded (W, B) and kept (Y, Z) vectors and ratios r[j, i]
struct BoundaryMPSPairs{K, V}
    blocks::Dict{K, V}
end
# pair data of every bond of a boundary MPS on top of `network`
function _boundary_mps_pairs((AL, AR, C, GL, GR), network, b::BoundaryMPSDeflation)
    return _cellmap(size(AL)) do r, c
        AC = absorb_right(_at(AL, r - 1, c), _at(C, r - 1, c))
        site = (_at(GL, r, c - 1), AC, _at(AR, r - 1, c + 1), network[r, c], network[r, c + 1], _at(GR, r, c + 2))
        L, R = AL[r, c], repartition_right(_at(AR, r, c + 1))
        return b.dense ? _boundary_mps_pairs(_two_site_matrix(site...), L, R, b.ratio) :
            _krylov_pairs(site, L, R, b.ratio, b.oversampling, b.solver)
    end
end
function _boundary_mps_pairs(Ψ::AbstractTensorMap, L::AbstractTensorMap, R::AbstractTensorMap, ratio)
    data = Dict(map(collect(blocksectors(L) ∩ blocksectors(R) ∩ blocksectors(Ψ))) do c
        return c => _boundary_mps_pairs(Matrix(block(Ψ, c)), Matrix(block(L, c)), Matrix(block(R, c)), ratio)
    end)
    return BoundaryMPSPairs(data)
end
function _boundary_mps_pairs(Ψ::AbstractMatrix, L::AbstractMatrix, R::AbstractMatrix, ratio)
    kept = svd(L' * Ψ * R')
    discarded = svd((I - L * L') * Ψ * (I - R' * R))
    return _pair_data(kept.U, Matrix(kept.V), kept.S, discarded.U, discarded.V, discarded.S, ratio)
end
# pairs with ratio σ_j/σ_i in [ratio, 1)
function _pair_data(Y, Z, s, W, B, σ, ratio)
    nd = isempty(s) ? 0 : count(≥(ratio * minimum(s)), σ)
    r = [σ[j] / s[i] for j in 1:nd, i in eachindex(s)]
    r = map(x -> ratio ≤ x < 1 ? x : zero(x), r)
    return (; W = W[:, 1:nd], B = B[:, 1:nd], Y, Z, r)
end

# pair data of one bond without forming Ψ₂: the kept vectors from the SVD of L'Ψ₂R', the discarded ones from a
# block-Krylov SVD of P⊥_L Ψ₂ P⊥_R, with Ψ₂ as the lazy product of its two halves
function _krylov_pairs(site, L, R, ratio, oversampling, solver)
    Ψl, Ψr = _two_site_halves(site...)
    # kept: K = L' Ψ₂ R'
    Uk, Sk, Vkh = svd_compact(L' * SparseCTMRG.apply(HalfInfiniteEnv(Ψl, Ψr), copy(R')))
    # discarded: the largest triplets of the complement, the kept dimension plus `oversampling` per sector
    dims = Dict{sectortype(L), Int}()
    for c in blocksectors(L) ∩ blocksectors(R)
        (mL, n), mR = size(block(L, c)), size(block(R, c), 2)
        k = min(n + oversampling, mL - n, mR - n)
        k > 0 && (dims[c] = k)
    end
    isempty(dims) && return BoundaryMPSPairs(Dict{sectortype(L), Any}())
    Vd = space_from_dims(spacetype(L), dims)
    m = HalfInfiniteEnv(Ψl - L * (L' * Ψl), Ψr - (Ψr * R') * R)
    X₀ = randn(Xoshiro(1234), scalartype(L), domain(R) ← Vd)
    Ud, Sd, Vdh, = block_svdsolve(m, X₀, truncspace(Vd), solver)
    Bd = copy(Vdh')
    data = Dict(map(collect(blocksectors(L) ∩ blocksectors(R) ∩ blocksectors(Uk))) do c
        W, B, σ = if c in blocksectors(Ud)
            Matrix(block(Ud, c)), Matrix(block(Bd, c)), diag(block(Sd, c))
        else
            zeros(scalartype(L), size(block(L, c), 1), 0), zeros(scalartype(L), size(block(R, c), 2), 0), real(scalartype(L))[]
        end
        return c => _pair_data(Matrix(block(Uk, c)), Matrix(block(Vkh, c))', diag(block(Sk, c)), W, B, σ, ratio)
    end)
    return BoundaryMPSPairs(data)
end

# the halves of Ψ₂ on either side of the middle bond (χM Ma Mb), with the twist of `∂AC` on the right
# environment: Ψ₂ is their contraction over that bond, as `HalfInfiniteEnv` applies it
function _two_site_halves(GL, AC, AR, O1, O2, GR)
    k1, b1, k2, b2 = ket(O1), bra(O1), ket(O2), bra(O2)
    GR = twistdual(GR, numind(GR))
    @tensor opt = true Ψl[χSW S1a S1b; χM Ma Mb] :=
        GL[χSW Wa Wb; χNW] * AC[χNW N1a N1b; χM] * k1[d1; N1a Ma S1a Wa] * conj(b1[d1; N1b Mb S1b Wb])
    @tensor opt = true Ψr[χM Ma Mb; χSE S2a S2b] :=
        AR[χM N2a N2b; χNE] * GR[χNE Ea Eb; χSE] * k2[d2; N2a Ea S2a Ma] * conj(b2[d2; N2b Eb S2b Mb])
    return Ψl, Ψr
end

# Ψ₂ = H_{A_C2}(A_C A_R), with the twist of `∂AC` on the right environment
function _two_site_matrix(GL, AC, AR, O1, O2, GR)
    k1, b1, k2, b2 = ket(O1), bra(O1), ket(O2), bra(O2)
    GR = twistdual(GR, numind(GR))
    @tensor opt = true Ψ[χSW S1a S1b; χSE S2a S2b] :=
        GL[χSW Wa Wb; χNW] * AC[χNW N1a N1b; χM] * AR[χM N2a N2b; χNE] * GR[χNE Ea Eb; χSE] *
        k1[d1; N1a Ma S1a Wa] * conj(b1[d1; N1b Mb S1b Wb]) *
        k2[d2; N2a Ea S2a Ma] * conj(b2[d2; N2b Eb S2b Mb])
    return Ψ
end

# S̃⁻¹ on the isometry variables (l, r) of one boundary MPS; bond (i, j) acts on l[i, j] and r[i, j + 1]
function _pair_inverse(l::Matrix, r::Matrix, P::Matrix{<:BoundaryMPSPairs})
    lr = _cellmap((i, j) -> _pair_inverse(l[i, j], _at(r, i, j + 1), P[i, j]), size(l))
    return map(first, lr), _cellmap((i, j) -> last(_at(lr, i, j - 1)), size(r))
end
# on one bond: (x, y) ↦ (x + r ȳ, y + r x̄)/(1 − r²) on each pair, the identity elsewhere
function _pair_inverse(l, r, p::BoundaryMPSPairs)
    l′, r′ = copy(l), copy(r)
    for (c, q) in p.blocks
        isempty(q.r) && continue
        X = q.W' * block(l, c) * q.Y
        Y = transpose(q.Z' * block(r, c) * q.B)
        ΔX = (X .+ q.r .* conj.(Y)) ./ (1 .- q.r .^ 2) .- X
        ΔY = (Y .+ q.r .* conj.(X)) ./ (1 .- q.r .^ 2) .- Y
        block(l′, c) .+= q.W * ΔX * q.Y'
        block(r′, c) .+= q.Z * transpose(ΔY) * q.B'
    end
    return l′, r′
end
