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
# Specialized expectation values
#

# generic handling of nearest-neighbor expectation values for different kinds of
# environments

function cost_function(
        peps::InfinitePEPS,
        env, # remove type restriction from PEPSKit implementation
        O::LocalOperator
    )
    E = MPSKit.expectation_value(peps, O, env)
    ignore_derivatives() do
        isapprox(imag(E), 0; atol = sqrt(eps(real(E)))) ||
            @warn "Expectation value is not real: $E."
    end
    return real(E)
end

function MPSKit.expectation_value(
        peps::InfinitePEPS,
        O::LocalOperator,
        env, # remove type restriction from PEPSKit implementation
    )
    checklattice(peps, O)
    term_vals = map(collect(O.terms)) do (inds, operator)
        return contract_local_operator(inds, operator, peps, peps, env) /
            contract_local_norm(inds, peps, peps, env)
    end
    return sum(term_vals)
end

function contract_local_operator(
        inds::Vector{Tuple{Int, Int}},
        O::SquareTensorMap,
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env,
    )
    return contract_local_operator(CartesianIndex.(inds), O, ket, bra, env)
end

function contract_local_norm(
        inds::Vector{Tuple{Int, Int}},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env,
    )
    return contract_local_norm(CartesianIndex.(inds), ket, bra, env)
end

# specialize operator contractions for on-site and nearest-neighbor terms

function contract_local_operator(
        inds::Vector{CartesianIndex{2}},
        O::SquareTensorMap{S, 1},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    ) where {S}
    @assert length(inds) == 1 "One-site operators should correspond to a single coordinate."
    return contract_onsite_operator(O, ket, bra, env)
end

function contract_local_operator(
        inds::Vector{CartesianIndex{2}},
        O::SquareTensorMap{S, 2},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    ) where {S}
    @assert length(inds) == 2 "Two-site operators should correspond to two coordinates."
    shft = inds[2] - inds[1]
    if abs(shft[1]) == 1 && shft[2] == 0
        # vertical nearest neighbor
        return contract_vertical_nn_operator(O, ket, bra, env)
    elseif abs(shft[1]) == 0 && shft[2] == 1
        # horizontal nearest neighbor
        return contract_horizontal_nn_operator(O, ket, bra, env)
    else
        throw(ArgumentError("Indices $inds are not nearest neighbors."))
    end
end

# specialize norm contractions for on-site and nearest-neighbor terms

function contract_local_norm(
        inds::Vector{CartesianIndex{2}},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    )
    length(inds) == 1 && return contract_onsite_norm(ket, bra, env)

    if length(inds) == 2
        shft = inds[2] - inds[1]
        if abs(shft[1]) == 1 && shft[2] == 0
            # vertical nearest neighbor
            return contract_vertical_nn_norm(ket, bra, env)
        elseif abs(shft[1]) == 0 && shft[2] == 1
            # horizontal nearest neighbor
            return contract_horizontal_nn_norm(ket, bra, env)
        else
            throw(ArgumentError("Indices $inds are not nearest neighbors."))
        end
    end
    error("No implementation for contractions for BP environments with $inds")
end

# specific implementations to be overloaded for different environments

function contract_onsite_operator(
        O::SquareTensorMap{S, 1},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    ) where {S}
    throw(ArgumentError("contract_onsite_operator not implemented for environment of type $(typeof(env))."))
end

function contract_onsite_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    )
    throw(ArgumentError("contract_onsite_norm not implemented for environment of type $(typeof(env))."))
end

function contract_horizontal_nn_operator(
        O::SquareTensorMap{S, 2},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    ) where {S}
    throw(ArgumentError("contract_horizontal_nn_operator not implemented for environment of type $(typeof(env))."))
end

function contract_horizontal_nn_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    )
    throw(ArgumentError("contract_horizontal_nn_norm not implemented for environment of type $(typeof(env))."))
end

function contract_vertical_nn_operator(
        O::SquareTensorMap{S, 2},
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    ) where {S}
    throw(ArgumentError("contract_vertical_nn_operator not implemented for environment of type $(typeof(env))."))
end

function contract_vertical_nn_norm(
        ket::InfinitePEPS,
        bra::InfinitePEPS,
        env::Tuple,
    )
    throw(ArgumentError("contract_vertical_nn_norm not implemented for environment of type $(typeof(env))."))
end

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
    Fdata = similar(C)
    for i in axes(Fdata, 1), j in axes(Fdata, 2)
        # Taking the diagonal only is okay, when dA is diagonal anyway: Fdata[i, i] = 1 / (2 * conj(C[i, i]))
        Fdata[i, j] = 1 / conj(C[i, i] + C[j, j])
    end
    return Fdata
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
