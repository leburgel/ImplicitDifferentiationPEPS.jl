"""
Some patches that are pure type piracy, to be merged into PEPSKit.jl eventually.
"""

#
# Safe diagonal powers of complex tensors
#

function PEPSKit.sdiag_pow(
        s::AbstractTensorMap{T, S, 1, 1}, pow::Real; tol::Real = eps(real(scalartype(s)))^(3 / 4)
    ) where {T <: Complex, S}
    # Relative tol w.r.t. largest singular value (use norm(∘, Inf) to make differentiable)
    tol *= norm(s, Inf)
    spow = similar(s)
    for (k, b) in blocks(s)
        copyto!(
            block(spow, k), LinearAlgebra.diagm(_safe_pow.(LinearAlgebra.diag(b), pow, tol))
        )
    end
    return spow
end

#
# Patches for AD on InfinitePEPS
#

function ChainRulesCore.rrule(::typeof(rot180), state::InfinitePEPS)
    state´ = rot180(state)
    function rot180_pullback(Δstate_)
        Δstate = unthunk(Δstate_)
        return NoTangent(), rot180(Δstate)
    end
    return state´, rot180_pullback
end

#
# Patches for AD on InfinitePartitionFunction
#

## Math

function Base.:+(n₁::InfinitePartitionFunction, n₂::InfinitePartitionFunction)
    return InfinitePartitionFunction(unitcell(n₁) + unitcell(n₂))
end
function Base.:-(n₁::InfinitePartitionFunction, n₂::InfinitePartitionFunction)
    return InfinitePartitionFunction(unitcell(n₁) - unitcell(n₂))
end
Base.:*(α::Number, n::InfinitePartitionFunction) = InfinitePartitionFunction(α * unitcell(n))
Base.:*(n::InfinitePartitionFunction, α::Number) = α * n
Base.:/(n::InfinitePartitionFunction, α::Number) = InfinitePartitionFunction(unitcell(n) / α)
LinearAlgebra.dot(n₁::InfinitePartitionFunction, n₂::InfinitePartitionFunction) = dot(unitcell(n₁), unitcell(n₂))
LinearAlgebra.norm(n::InfinitePartitionFunction) = norm(unitcell(n))


## Chainrules

function ChainRulesCore.rrule(::typeof(rot180), pf::InfinitePartitionFunction)
    pf´ = rot180(pf)
    function rot180_pullback(Δpf_)
        Δpf = unthunk(Δpf_)
        return NoTangent(), rot180(Δpf)
    end
    return pf´, rot180_pullback
end

function ChainRulesCore.rrule(
        ::Type{InfiniteSquareNetwork}, pf::InfinitePartitionFunction,
    )
    network = InfiniteSquareNetwork(pf)

    function InfiniteSquareNetwork_pullback(Δnetwork_)
        Δnetwork = unthunk(Δnetwork_)
        Δpf = InfinitePartitionFunction(unitcell(Δnetwork))
        return NoTangent(), Δpf
    end
    return network, InfiniteSquareNetwork_pullback
end

#
# Patches for AD on InfiniteSquareNetwork
#

function ChainRulesCore.rrule(::typeof(rot180), network::InfiniteSquareNetwork)
    network´ = rot180(network)
    function rot180_pullback(Δnetwork_)
        Δnetwork = unthunk(Δnetwork_)
        return NoTangent(), rot180(Δnetwork)
    end
    return network´, rot180_pullback
end


#
# Patches for symmetrization of partition functions
#

function PEPSKit.herm_depth_inv(x::PartitionFunctionTensor)
    return 0.5 * (x + PEPSKit._fit_spaces(PEPSKit.herm_depth(x), x))
end

function PEPSKit.symmetrize!(pf::InfinitePartitionFunction, symm::RotateReflect)
    BraidingStyle(sectortype(pf)) != Bosonic() &&
        error("Spatial symmetrization of PEPS is currently only implemented for bosonic sectors.")

    @assert size(unitcell(pf)) == (1, 1) "Symmetrization of partition functions is currently only implemented for 1x1 unit cells."
    pf[1, 1] = PEPSKit.herm_depth_inv(PEPSKit.rot_inv(pf[1, 1]))
    return pf
end


#
# Unit cells
#

function eachcoordinate(tensor_unitcell::Array{<:AbstractTensorMap, 3})
    return collect(Iterators.product(axes(tensor_unitcell)...))
end

#
# Twists
#

# add rrule for PEPSKit.twistdual through dummy out-of-place function
function _twistdual(t::AbstractTensorMap, i::Int)
    isdual(space(t, i)) || return t
    return twist(t, i)
end
function _twistdual(t::AbstractTensorMap, is)
    is′ = filter(i -> isdual(space(t, i)), is)
    return twist(t, is′)
end
function ChainRulesCore.rrule(
        config::RuleConfig, ::typeof(twistdual), t::AbstractTensorMap, i
    )
    tout, twistdual_pullback = rrule_via_ad(config, _twistdual, t, i)
    return tout, twistdual_pullback
end

# add rrule for PEPSKit.twistnondual through dummy out-of-place function
function _twistnondual(t::AbstractTensorMap, i::Int)
    !isdual(space(t, i)) || return t
    return twist(t, i)
end
function _twistnondual(t::AbstractTensorMap, is)
    is′ = filter(i -> !isdual(space(t, i)), is)
    return twist(t, is′)
end
function ChainRulesCore.rrule(
        config::RuleConfig, ::typeof(twistnondual), t::AbstractTensorMap, i
    )
    tout, twistnondual_pullback = rrule_via_ad(config, _twistnondual, t, i)
    return tout, twistnondual_pullback
end


#
# Transfer functions
#

# twists added here for consistency
function PEPSKit.mps_transfer_left(
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::MPSKit.GenericMPSTensor{S, N₂}, Abar::MPSKit.GenericMPSTensor{S, N₂},
    ) where {S, N₁, N₂}
    Abar = twistdual(Abar, 2:N₂)
    return _mps_transfer_left(v, A, Abar)
end
@generated function _mps_transfer_left(
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::MPSKit.GenericMPSTensor{S, N₂}, Abar::MPSKit.GenericMPSTensor{S, N₂},
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:v, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, 2:(N₂ + 1), -(N₁ + 1))
    t_bot = tensorexpr(:Abar, (1, (3:(N₂ + 1))...), -1)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    return macroexpand(
        @__MODULE__, :(return @tensor $t_out := $t_in * $t_top * conj($t_bot))
    )
end
