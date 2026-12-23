#
# Convenience alias definitions
#

# just to save some keystrokes

const CornerTensor{S, N} = AbstractTensorMap{T, S, 1, 1} where {T}
const EdgeTensor{S, N} = AbstractTensorMap{T, S, N, 1} where {T}

const SquareTensorMap{S, N} = AbstractTensorMap{T, S, N, N} where {T}
const LeftProjector{S, N} = AbstractTensorMap{T, S, N, 1} where {T}
const RightProjector{S, N} = AbstractTensorMap{T, S, 1, N} where {T}

const CornerTensors{TC} = Array{TC, 3} where {TC <: CornerTensor}
const EdgeTensors{TE} = Array{TE, 3} where {TE <: EdgeTensor}

const EnlargedCorners{TC} = Array{TC, 3} where {TC <: SquareTensorMap}
const LeftProjectors{TP} = Array{TP, 3} where {TP <: LeftProjector}
const RightProjectors{TP} = Array{TP, 3} where {TP <: RightProjector}

#
# Flips and absorptions
#

function physical_flip(A::EdgeTensor{S, N}) where {S, N}
    return flip(A, 2:N)
end
function physical_flip(A::RightProjector{S, N}) where {S, N}
    return flip(A, 3:(N + 1)) # note: virtual is first in the domain
end

"""
    _dag(A::EdgeTensor{S, N})

Adjoint of an edge tensor, but permutes the physical spaces back into the codomain.
Intuitively, this conjugates a tensor and then reinterprets its 'direction' as an edge
tensor.
"""
function _dag(A::EdgeTensor{S, N}) where {S, N}
    return permute(A', ((1, (3:(N + 1))...), (2,)))
end

function absorb_left(
        E::AbstractTensorMap{T, S}, C::CornerTensor{S}
    ) where {T, S}
    pC = (codomainind(C), domainind(C))
    pE = ((codomainind(E)[1],), (codomainind(E)[2:end]..., domainind(E)...))
    pCE = (codomainind(E), domainind(E))
    return tensorcontract(C, pC, false, E, pE, false, pCE)
end
function absorb_right(
        P::AbstractTensorMap{T, S}, C::CornerTensor{S}
    ) where {T, S}
    pP = ((codomainind(P)..., domainind(P)[2:end]...), (domainind(P)[1],))
    pC = (codomainind(C), domainind(C))
    pPC = (codomainind(P), (domainind(P)[end], domainind(P)[1:(end - 1)]...))
    return tensorcontract(P, pP, false, C, pC, false, pPC)
end
# specialized versions; TODO: probably remove, this is a terrible idea for fermionic tensors...
function absorb_left(
        P::RightProjector{S}, C::CornerTensor{S}
    ) where {S}
    return C * P
end
function absorb_right(
        E::EdgeTensor{S}, C::CornerTensor{S}
    ) where {S}
    return E * C
end
function absorb_left_right(T::AbstractTensorMap, CL::CornerTensor, CR::CornerTensor)
    return absorb_right(absorb_left(T, CL), CR)
end

# swap the physical legs on a right isometry, to make it a proper transposition of a left isometry
_swap_phys(A::RightProjector{S, N}) where {S, N} = permute(A, ((1,), (2, reverse(3:(N + 1))...)))

#
# Linear algebra things
#

# schur decomposition, from back when this was not in TensorKit yet
function LinearAlgebra.schur(t::TensorMap; kwargs...)
    return LinearAlgebra.schur!(copy(t); kwargs...)
end
function LinearAlgebra.schur!(t::TensorMap; kwargs...)
    domain(t) == codomain(t) ||
        throw(SpaceMismatch("`schur!` requires domain and codomain to be the same"))

    I = sectortype(t)
    S = spacetype(t)
    dims = TensorKit.SectorDict{I, Int}(c => size(b, 1) for (c, b) in blocks(t))
    W = S(dims)

    T = similar(t, W ← W)
    Z = similar(t, domain(t) ← W)
    values = TensorKit.SectorDict{I, Vector{scalartype(t)}}()
    for (c, b) in blocks(t)
        Tb, Zb, valb = LinearAlgebra.schur!(collect(b); kwargs...)
        copy!(block(T, c), Tb)
        copy!(block(Z, c), Zb)
        values[c] = valb
    end
    return T, Z, values
end

# square root of a diagonal TensorMap, but with complex non-diagonal adjoint
squareroot(t::AbstractTensorMap) = sdiag_pow(t, 0.5)

function ChainRulesCore.rrule(
        ::typeof(squareroot), t::AbstractTensorMap{T, S, 1, 1}
    ) where {T, S}
    domain(t) == codomain(t) ||
        error("Square root of a tensor only exists when domain == codomain.")
    P_t = ProjectTo(t) # does this projection project down to a diagonal variation, if t is diagonal?
    C = squareroot(t)

    function squareroot_pullback(ΔC_)
        ΔC = unthunk(ΔC_)
        F = similar(t)
        for (c, b) in blocks(C)
            copyto!(block(F, c), _squareroot_pullback(b))
        end
        return NoTangent(), P_t(_elementwise_mult(ΔC, F))
    end
    return C, squareroot_pullback
end
function _squareroot_pullback(C::AbstractMatrix)
    # Taking the diagonal only is okay, when dA is diagonal anyway: Fdata[i, i] = 1 / (2 * conj(C[i, i]))
    Cd = diagview(C)
    Cdt = transpose(Cd)
    return @. 1 / conj(Cd + Cdt)
end

# take fourth root of diagonal TensorMap, but with complex non-diagonal adjoint
fourthroot(t::AbstractTensorMap) = sdiag_pow(t, 0.25)

function ChainRulesCore.rrule(
        ::typeof(fourthroot), t::AbstractTensorMap{T, S, 1, 1}
    ) where {T, S}
    domain(t) == codomain(t) ||
        error("Square root of a tensor only exist when domain == codomain.")
    P_t = ProjectTo(t) # does this projection project down to a diagonal variation, if t is diagonal?
    C = fourthroot(t)

    function fourthroot_pullback(ΔC_)
        ΔC = unthunk(ΔC_)
        F = similar(t)
        for (c, b) in blocks(C)
            copyto!(block(F, c), _fourthroot_pullback(b))
        end
        return NoTangent(), P_t(_elementwise_mult(ΔC, F))
    end
    return C, fourthroot_pullback
end
function _fourthroot_pullback(C::AbstractMatrix)
    Fdata = similar(C)
    for i in axes(Fdata, 1), j in axes(Fdata, 2)
        # Taking the diagonal only is okay, when dA is diagonal anyway: Fdata[i, i] = 1 / (4 * conj(C[i, i]^3))
        # However, for Q-deformed CTMRG, we need the full version:
        Fdata[i, j] = 1 / conj(C[i, i]^3 + C[i, i] * C[j, j]^2 + C[i, i]^2 * C[j, j] + C[j, j]^3)
    end
    return Fdata
end

#
# Projections and symmetrizations
#

function project_symmetric!(state::InfinitePEPS)
    @assert length(state) == 1 "No gradients for larger unit cells for now"
    state[1] = PEPSKit.herm_depth_inv(PEPSKit.rot_inv(state[1]))
    return state
end

function project_symmetric!(Z::InfinitePartitionFunction)
    @assert length(Z) == 1 "No gradients for larger unit cells for now"
    Z[1] = PEPSKit.herm_depth_inv(PEPSKit.rot_inv(Z[1]))
    return Z
end

function project_hermitian(E::EdgeTensor)
    E´ = (E + physical_flip(_dag(E))) / 2
    return E´
end
function project_hermitian(C::CornerTensor)
    C´ = (C + C') / 2
    return C´
end

#
# Rotations
#

const edge_dirs = ["N", "E", "S", "W"]
const corner_dirs = ["NW", "NE", "SE", "SW"]

#
# Weird repartitions
#

function repartition_right(E::EdgeTensor{S, N}) where {S, N}
    return permute(E, ((1,), (N + 1, (2:N)...)))
end

function repartition_left(P::RightProjector{S, N}) where {S, N}
    return permute(P, ((1, 3:(N + 1)...), (2,)))
end

#
# Boundary MPS transfer functions through a site
#

# MPSKit's planar `transfer_left/right` for a partition-function tensor O[W S; N E], as `@tensor`
# contractions that Zygote can differentiate. The twists undo those of the supertrace formalism of
# `@tensor` on the contracted legs, for non-dual boundary MPS bonds.
_transfer_left(x, O, A, B) = MPSKit.transfer_left(x, O, A, B)
_transfer_right(x, O, A, B) = MPSKit.transfer_right(x, O, A, B)
_twist_left(gl, O) = (twistnondual(gl, 2), twistnondual(twistdual(O, 2), 3))
_twist_right(gr, O) = (twistdual(gr, 2), twistnondual(O, (2, 3)))
function _transfer_left(gl, O::PartitionFunctionTensor, T, B)
    gl, O = _twist_left(gl, O)
    @tensor t[χ_se D_E; χ_ne] := gl[χ_sw D_W; χ_nw] * conj(B[χ_sw D_S; χ_se]) * O[D_W D_S; D_N D_E] * T[χ_nw D_N; χ_ne]
    return t
end
function _transfer_right(gr, O::PartitionFunctionTensor, T, B)
    gr, O = _twist_right(gr, O)
    @tensor t[χ_nw D_W; χ_sw] := gr[χ_ne D_E; χ_se] * conj(B[χ_sw D_S; χ_se]) * O[D_W D_S; D_N D_E] * T[χ_nw D_N; χ_ne]
    return t
end

#
# Fermion consistency
#

# contract two projectors into bond matrix; proxy for multiplication, but with fermion consistency
function _contract_PR_PL(PR::RightProjector{S, N}, PL::LeftProjector{S, N}) where {S, N}
    pPR = (codomainind(PR), domainind(PR))
    pPL = (codomainind(PL), domainind(PL))
    pPLR = ((1,), (2,))
    return tensorcontract(PR, pPR, false, PL, pPL, false, pPLR)
end

# unused
# # contract two environment matrices into environment matrix; proxy for multiplication, but with fermion consistency
# function _contract_M_M(ML::SquareTensorMap{S, N}, MR::SquareTensorMap{S, N}) where {S, N}
#     pM = (codomainind(ML), domainind(ML))
#     return tensorcontract(ML, pM, false, MR, pM, false, pM)
# end

# unused
# function _contract_M_PL(M::SquareTensorMap{S, N}, PL::LeftProjector{S, N}) where {S, N}
#     pM = (codomainind(M), domainind(M))
#     pPL = (codomainind(PL), domainind(PL))
#     return tensorcontract(M, pM, false, PL, pPL, false, pPL)
# end

function _contract_PR_M(PR::RightProjector{S, N}, M::SquareTensorMap{S, N}) where {S, N}
    pPR = (codomainind(PR), domainind(PR))
    pM = (codomainind(M), domainind(M))
    return tensorcontract(PR, pPR, false, M, pM, false, pPR)
end

# the local sandwich at `(r, c)`, read without making it a differentiable value
constant_site(network, r, c) = ignore_derivatives() do
    return network[r, c]
end

# an enlarged corner whose local sandwich is read through `getsite`
function _enlarged_corner(network, env, coordinates; getsite = getindex)
    _, r, c = coordinates
    Q = EnlargedCorner(network, env, coordinates)
    return EnlargedCorner(Q.C, Q.E_1, Q.E_2, getsite(network, r, c), Q.dir)
end
