#
# The deflated pairs of `CTMRGDeflation`, from the decomposition of the rule's root step
#
# A dense SVD or eigh computes the whole spectrum, of which the truncation keeps only part: the root
# step records the discarded pairs that the preconditioner deflates instead (`RecordDiscarded`). The
# block-Krylov projectors keep their Ritz pairs in their carried state (`sparse/implicit.jl`).
# Pairs are stored per bond and sector, with the kept values in the order of the kept vectors.
#

# a dense decomposition `alg` that records the deflated pairs of the bond `key` in `store`
struct RecordDiscarded{A, B} <: MatrixAlgebraKit.AbstractAlgorithm
    alg::A
    preconditioner::B
    store::Dict{Any, Any}
    key::Any
    lock::ReentrantLock
end

"""
    _record_discarded(alg, preconditioner) -> alg′, store

The CTMRG algorithm `alg` with its dense projector decomposition recording the pairs that
`preconditioner` deflates in `store`; `alg` and `nothing` for other decompositions or without a
`CTMRGDeflation`.
"""
_record_discarded(alg, preconditioner) = alg, nothing
function _record_discarded(alg::SimultaneousCTMRG{<:HalfInfiniteProjector}, preconditioner::CTMRGDeflation)
    return _record_discarded(alg, preconditioner, MatrixAlgebraKit.LAPACK_SVDAlgorithm, nothing)
end
function _record_discarded(alg::C4vCTMRG{<:C4vEighProjector}, preconditioner::CTMRGDeflation)
    return _record_discarded(alg, preconditioner, MatrixAlgebraKit.LAPACK_EighAlgorithm, :c4v)
end
function _record_discarded(alg, preconditioner, dense, key)
    fwd = decomposition_algorithm(alg.projector_alg).fwd_alg
    fwd isa Union{dense, MatrixAlgebraKit.DefaultAlgorithm} || return alg, nothing
    store = Dict{Any, Any}()
    alg = @set alg.projector_alg.decomposition_alg.fwd_alg = RecordDiscarded(fwd, preconditioner, store, key, ReentrantLock())
    return alg, store
end

# PEPSKit's projectors of one bond, with the recorder bound to the bond
function PEPSKit.simultaneous_projectors(
        coordinate, enlarged_corners::Array{E, 3}, env, alg::HalfInfiniteProjector{<:SVDAdjoint{<:RecordDiscarded}}, allocator
    ) where {E}
    alg = @set alg.decomposition_alg.fwd_alg.key = coordinate
    coordinate′ = _next_coordinate(coordinate, size(env)[2:3]...)
    trunc = truncation_strategy(alg, (coordinate[1], coordinate′[2:3]...))
    ec = (enlarged_corners[coordinate...], enlarged_corners[coordinate′...])
    return PEPSKit.compute_projector(ec, PEPSKit._set_decomposition_truncation(alg, trunc), allocator)
end

function MatrixAlgebraKit.svd_trunc!(t::AbstractTensorMap, alg::MatrixAlgebraKit.TruncatedAlgorithm{<:RecordDiscarded})
    r = alg.alg
    USVᴴ = svd_compact!(t, r.alg)
    (U, S, Vᴴ), ind = MatrixAlgebraKit.truncate(svd_trunc!, USVᴴ, alg.trunc)
    _record!(r, USVᴴ[2], ind) do c, kept, J, vals
        σd, Ad, Bd = _deflated_pairs(r.preconditioner, kept, vals[J], Matrix(block(USVᴴ[1], c))[:, J], Matrix(block(USVᴴ[3], c))[J, :]')
        return (; σ = kept, σd, Ad, Bd)
    end
    return U, S, Vᴴ, MatrixAlgebraKit.truncation_error(diagview(USVᴴ[2]), ind)
end
function MatrixAlgebraKit.eigh_trunc!(t::AbstractTensorMap, alg::MatrixAlgebraKit.TruncatedAlgorithm{<:RecordDiscarded})
    r = alg.alg
    DV = eigh_full!(t, r.alg)
    (D, V), ind = MatrixAlgebraKit.truncate(eigh_trunc!, DV, alg.trunc)
    _record!(r, DV[1], ind) do c, kept, J, vals
        λd, Wd = _deflated_pairs(r.preconditioner, kept, vals[J], Matrix(block(DV[2], c))[:, J])
        return (; λk = kept, λd, Wd)
    end
    return D, V, MatrixAlgebraKit.truncation_error(diagview(DV[1]), ind)
end

# per sector of the values `S`, the kept ones (`ind`) and `pairs(c, kept, J, vals)` of the discarded `J`
function _record!(pairs, r::RecordDiscarded, S, ind)
    data = Dict(
        map(collect(blocks(S))) do (c, b)
            vals = real.(collect(diagview(b)))
            k = get(ind, c, 1:0)
            K = k isa Colon ? collect(eachindex(vals)) : collect(k)
            return c => pairs(c, vals[K], setdiff(eachindex(vals), K), vals)
        end
    )
    lock(() -> (r.store[r.key] = data), r.lock)
    return nothing
end

"""
    _root_pairs(alg_root, store, env, preconditioner, U)

The deflated pairs of the root step of `alg_root` from the environment `env`: recorded in `store` by
a dense decomposition (per bond in the order of `eachcoordinate(env, 1:4)` for the half-infinite
projector), from the Ritz pairs of the block-Krylov projectors (`sparse/implicit.jl`), or `nothing`.
`U` are the gauge-fixed kept vectors.
"""
_root_pairs(alg_root, store, env, preconditioner, U) = nothing
_root_pairs(::SimultaneousCTMRG, store::Dict, env, ::CTMRGDeflation, U) = map(co -> store[co], eachcoordinate(env, 1:4))
_root_pairs(::C4vCTMRG, store::Dict, env, ::CTMRGDeflation, U) = store[:c4v]
