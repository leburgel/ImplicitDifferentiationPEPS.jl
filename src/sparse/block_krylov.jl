#
# The block-Krylov decompositions of the sparse CTMRG projectors. The relative-phase gauge used
# to seed the alignment is PEPSKit's `ScramblingEnvGauge()`. The lazy half-infinite environment (`InfiniteEnv`), the CTMRG loop with its
# projector hooks and the reverse rules are in `SparseCTMRG.jl`.
#

const SHARED = ReentrantLock()
shared_get(d, k, default) = lock(() -> get(d, k, default), SHARED)
shared_set!(d, k, v) = lock(() -> (d[k] = v; v), SHARED)
shared_randn(rng, args...) = lock(() -> randn(rng, args...), SHARED)

# New tensors with the storage type of a reference tensor; random blocks are the same numbers as
# `randn(rng, T, V)`.
zeros_like(ref::AbstractTensorMap, T, V) = zerovector!(similar(ref, T, V))
function randn_like(rng, ref::AbstractTensorMap, T, V)
    t = similar(ref, T, V)
    copyto!(t.data, shared_randn(rng, T, V).data)
    return t
end

"""
    trunc_orth!(Z, atol) -> Q

Orthonormal basis of the range of `Z` without the directions whose singular value is below `atol`
(`left_orth!` with `trunctol`).
"""
trunc_orth!(Z::AbstractTensorMap, atol) = first(left_orth!(Z; trunc = trunctol(; atol)))


# ------------------------------------------------------------------------------------------
# 1. The environment as a product of dense enlarged corners
# ------------------------------------------------------------------------------------------

"Number of enlarged-corner applications to a block, counted by every apply function below."
const NAPPLY = Ref(0)
"Number of enlarged-corner applications to single vectors (a block of n columns counts n per corner)."
const NVEC = Ref(0)

"""
    junction_twist(A; inv = false)

The fermionic twist that `@tensor` (`tensorcontract`) applies to a contracted bond and plain composition
`*` does not: a twist on the codomain legs of `A` whose space is dual. PEPSKit builds the half- and
full-infinite environments with `tensorcontract`, so `M = 𝒬₁ ⊙ 𝒬₂ = 𝒬₁ * junction_twist(𝒬₂)`. It
forms the projectors with `*` from the untwisted halves (`contract_projectors`). Identity (no copy) for
bosonic sectors.
"""
function junction_twist(A::AbstractTensorMap; inv::Bool = false)
    TensorKit.BraidingStyle(sectortype(A)) isa TensorKit.Bosonic && return A
    inds = filter(i -> isdual(space(A, i)), codomainind(A))
    isempty(inds) && return A
    return twist(A, inds; inv, copy = true)
end

# The half- and full-infinite environments as lazy products of dense enlarged corners (`InfiniteEnv`: `M = L ⊙ R`,
# halves that are corners or half-infinite environments), applied one corner at a time to a block of vectors. For
# fermions `⊙` twists the bond between the halves, `M = L * T(R)` with `T = junction_twist`. The twist is diagonal
# in the sectors of that bond, so it is applied in place to the intermediate block instead of to a copy of `R`: to
# the codomain legs of `R X` (and of `L' Y`, inverted), and to the domain legs of `Yᴴ L`, which are the same spaces.

# the junction twist on the codomain legs of an intermediate, in place
function twist_codomain!(A::AbstractTensorMap; inv::Bool = false)
    TensorKit.BraidingStyle(sectortype(A)) isa TensorKit.Bosonic && return A
    inds = filter(i -> isdual(codomain(A)[i]), codomainind(A))
    return twist_inplace!(A, inds, inv)
end
# the junction twist on the domain legs of an intermediate, in place
function twist_domain!(A::AbstractTensorMap; inv::Bool = false)
    TensorKit.BraidingStyle(sectortype(A)) isa TensorKit.Bosonic && return A
    inds = filter(i -> isdual(domain(A)[i - numout(A)]), domainind(A))
    return twist_inplace!(A, inds, inv)
end
twist_inplace!(A, inds, inv) = isempty(inds) ? A : twist!(A, inds; inv)

# `A * B` in the storage of the dense quadrant `Q`, a temporary from `allocator` or a regular allocation (`nothing`);
# not `*`, whose storage promotion would also see the storage of a temporary operand
function _product(A::AbstractTensorMap, B::AbstractTensorMap, Q::AbstractTensorMap, allocator)
    T = TensorOperations.promote_contract(scalartype(A), scalartype(B), One)
    TT = TensorKit.tensormaptype(spacetype(A), numout(A), numin(B), TensorKit.similarstoragetype(Q, T))
    V = codomain(A) ← domain(B)
    C = isnothing(allocator) ? TensorOperations.tensoralloc(TT, V, Val(false)) :
        TensorOperations.tensoralloc(TT, V, Val(true), allocator)
    return mul!(C, A, B)
end

"`M * X` for `X : domain(M) ← W`."
function apply(Q::AbstractTensorMap, X::AbstractTensorMap, allocator = nothing)
    NAPPLY[] += 1
    NVEC[] += dim(domain(X))
    return _product(Q, X, Q, allocator)
end
function apply(m::InfiniteEnv, X::AbstractTensorMap, allocator = nothing)
    # the intermediate is a temporary of `m.allocator`, the result one of `allocator` if given (freed by the caller)
    cp = allocator_checkpoint!(m.allocator)
    T = twist_codomain!(apply(m.right, X, m.allocator))
    Y = apply(m.left, T, allocator)
    _release!(T, m.allocator, cp, allocator)
    return Y
end
# free the intermediate `T`, and reset the buffer unless the result came from it too
function _release!(T, allocator, cp, result_allocator)
    tensorfree!(T, allocator)
    result_allocator === allocator || allocator_reset!(allocator, cp)
    return nothing
end
"`M' * Y` for `Y : codomain(M) ← W`."
function apply_adjoint(Q::AbstractTensorMap, Y::AbstractTensorMap, allocator = nothing)
    NAPPLY[] += 1
    NVEC[] += dim(domain(Y))
    return _product(Q', Y, Q, allocator)
end
function apply_adjoint(m::InfiniteEnv, Y::AbstractTensorMap, allocator = nothing)
    cp = allocator_checkpoint!(m.allocator)
    T = twist_codomain!(apply_adjoint(m.left, Y, m.allocator); inv = true)
    X = apply_adjoint(m.right, T, allocator)
    _release!(T, m.allocator, cp, allocator)
    return X
end
"`Y' * M` for `Yᴴ : W ← codomain(M)`."
function apply_left(Q::AbstractTensorMap, Yᴴ::AbstractTensorMap, allocator = nothing)
    NAPPLY[] += 1
    NVEC[] += dim(codomain(Yᴴ))
    return _product(Yᴴ, Q, Q, allocator)
end
function apply_left(m::InfiniteEnv, Yᴴ::AbstractTensorMap, allocator = nothing)
    cp = allocator_checkpoint!(m.allocator)
    T = twist_domain!(apply_left(m.left, Yᴴ, m.allocator))
    X = apply_left(m.right, T, allocator)
    _release!(T, m.allocator, cp, allocator)
    return X
end

# `M X` and `Yᴴ M` as products, differentiable (the twists on copies), for the projectors' `contract_projectors` form
function Base.:*(m::InfiniteEnv, X::AbstractTensorMap)
    count_leaves!(m, dim(domain(X)))
    return m.left * twist_codomain(m.right * X)
end
function Base.:*(Yᴴ::AbstractTensorMap, m::InfiniteEnv)
    count_leaves!(m, dim(codomain(Yᴴ)))
    return twist_domain(Yᴴ * m.left) * m.right
end
count_leaves!(m::InfiniteEnv, n) = ChainRulesCore.ignore_derivatives(() -> (_count!(m.left, n); _count!(m.right, n)))
_count!(::InfiniteEnv, n) = nothing # counted by its own product
_count!(::AbstractTensorMap, n) = (NAPPLY[] += 1; NVEC[] += n; nothing)
twist_codomain(A; inv::Bool = false) = twist_codomain!(copy!(similar(A), A); inv)
twist_domain(A; inv::Bool = false) = twist_domain!(copy!(similar(A), A); inv)
twist_codomain(Δ::AbstractZero; inv::Bool = false) = Δ
twist_domain(Δ::AbstractZero; inv::Bool = false) = Δ
function ChainRulesCore.rrule(::typeof(twist_codomain), A; inv::Bool = false)
    return twist_codomain(A; inv), Δ -> (NoTangent(), twist_codomain(unthunk(Δ); inv = !inv))
end
function ChainRulesCore.rrule(::typeof(twist_domain), A; inv::Bool = false)
    return twist_domain(A; inv), Δ -> (NoTangent(), twist_domain(unthunk(Δ); inv = !inv))
end

"""
Leading and trailing halves `M = M_L ⊙ M_R`, whose intermediates the projectors reuse. The projectors
use the halves as they are (PEPSKit's `contract_projectors`); wherever an intermediate of `M_R` is
composed with one of `M_L` to form `M`, the bond between them needs `junction_twist` (see `join_right`,
`join_left`).
"""
halves(m::InfiniteEnv) = (m.left, m.right)
"`T (M_R X)`: the junction twist on an intermediate of the trailing half, before `M_L` acts on it."
join_right(MRX) = junction_twist(MRX)
"`Tᴴ (M_Lᴴ Y)`: the adjoint junction twist, before `M_Rᴴ` acts on an intermediate of the leading half."
join_left(MLᴴY) = junction_twist(MLᴴY; inv = true)

"Orthonormal basis of the range of a block (thin QR)."
qorth(A::AbstractTensorMap) = first(left_orth!(A))

# ------------------------------------------------------------------------------------------
# 2. Sketch space
# ------------------------------------------------------------------------------------------

"""
Kept space plus oversampling, capped by the full space. `rule = :per_sector`: `p` extra per occupied
sector (`pmin` for sectors empty at χ). `rule = :occupied`: `p` per sector of the kept space only. `rule = :proportional`: `p` shared over the occupied sectors in
proportion to their kept multiplicity, at least `floor` each, and nothing for sectors empty at χ.
"""
sketch_space(Vχ::ComplexSpace, Vfull::ComplexSpace, p::Int; pmin::Int = 0, rule::Symbol = :per_sector, floor::Int = 2) =
    infimum(Vfull, Vχ ⊕ ComplexSpace(p))
function sketch_space(Vχ::S, Vfull::S, p::Int; pmin::Int = 4, rule::Symbol = :per_sector, floor::Int = 2) where {S <: GradedSpace}
    if rule === :occupied   # p per sector of the kept space, none for sectors absent from it
        return infimum(Vfull, Vχ ⊕ S(c => p for c in sectors(Vχ)))
    end
    if rule === :proportional
        n = sum(c -> dim(Vχ, c), sectors(Vχ))
        Vp = S(c => max(floor, ceil(Int, p * dim(Vχ, c) / n)) for c in sectors(Vχ))
        return infimum(Vfull, Vχ ⊕ Vp)
    end
    Vp = S(c => (dim(Vχ, c) > 0 ? p : pmin) for c in sectors(Vfull))
    return infimum(Vfull, Vχ ⊕ Vp)
end


# ------------------------------------------------------------------------------------------
# 6b. Sector-aware helpers for the block Krylov methods
# ------------------------------------------------------------------------------------------

"The rank target of a truncation strategy (`truncrank`, `truncgap` or an intersection containing one), or `nothing`."
target_rank(s::MatrixAlgebraKit.TruncationByOrder) = s.howmany
function target_rank(s::MatrixAlgebraKit.TruncationIntersection)
    rs = filter(!isnothing, map(target_rank, s.components))
    return isempty(rs) ? nothing : minimum(rs)
end
target_rank(s) = nothing

"The bond space of an edge, as PEPSKit's `FixedSpaceTruncation` reads it."
function edge_space(edge)
    V = space(edge, 1)
    return isdual(V) ? flip(V) : V
end

"""
    block_sketch(Vprev, Vfull, p, strategy) -> W

Sketch space of a block method. For a fixed space (`strategy` a `truncspace`) it is the kept space plus
`p` per occupied sector (`sketch_space`). For any other strategy (growth, `truncrank`, `truncerror`)
it follows MPSKit's SketchedExpand: the previous space, plus up to `p` in every sector of the full space,
plus the missing rank of a rank target spread over the sectors in proportion to their size (MPSKit
draws that split at random); the truncation of the Ritz values then decides which sectors are kept.
"""
function block_sketch(Vprev, Vfull, p::Int, strategy; rule::Symbol = :per_sector, floor::Int = 2)
    strategy isa TensorKit.Factorizations.TruncationSpace && return sketch_space(strategy.space, Vfull, p; rule, floor)
    S = typeof(Vfull)
    r = target_rank(strategy)
    extra = r === nothing ? 0 : max(r - dim(Vprev), 0)
    if S <: ComplexSpace
        return infimum(Vfull, ComplexSpace(dim(Vprev) + min(dim(Vfull), p) + extra))
    end
    tot = dim(Vfull)
    Vadd = S(c => min(dim(Vfull, c), p + ceil(Int, extra * dim(Vfull, c) / tot)) for c in sectors(Vfull))
    return infimum(Vfull, Vprev ⊕ Vadd)
end

"An elementary space with the given number of columns per sector."
function space_from_dims(S::Type{<:ElementarySpace}, dims::AbstractDict)
    S <: ComplexSpace && return ComplexSpace(sum(values(dims); init = 0))
    return S(c => n for (c, n) in dims if n > 0)
end

"Keep, in every sector `c`, the columns `sel[c]` of `Z`; sectors missing from `sel` are dropped."
function select_columns(Z::AbstractTensorMap, sel::AbstractDict)
    W = space_from_dims(spacetype(Z), Dict(c => length(v) for (c, v) in sel))
    Zs = zeros_like(Z, scalartype(Z), codomain(Z) ← W)
    for (c, cols) in sel
        isempty(cols) || (block(Zs, c) .= block(Z, c)[:, cols])
    end
    return Zs
end

"""
An isometry `V ← W` whose sector-`c` columns start with the columns `cols(c)` of `Y` (at most
`dim(W, c)` of them), padded with random columns and orthonormalized; used for warm starts.
"""
function warm_block(Y::AbstractTensorMap, W, cols; rng = Random.default_rng())
    X = randn_like(rng, Y, scalartype(Y), codomain(Y) ← W)
    for c in sectors(W)
        c in blocksectors(Y) || continue
        idx = cols(c)
        m = min(dim(W, c), length(idx))
        m > 0 && (view(block(X, c), :, 1:m) .= view(block(Y, c), :, idx[1:m]))
    end
    return qorth(X)
end

"""
Sectors that the block methods decompose densely instead of iterating: the sector's block of `V` has at
most `dense_min` rows or at most `dense_ratio` times the sketch width `dim(W, c)`. For such blocks the
Krylov iteration costs about as much as a dense decomposition and has more overhead per block.
"""
function dense_sectors(V, W, dense_ratio::Real, dense_min::Int)
    (dense_ratio > 0 || dense_min > 0) || return Set{sectortype(W)}()
    return Set(c for c in sectors(W) if dim(W, c) > 0 && (blockdim(V, c) <= dense_min || blockdim(V, c) <= dense_ratio * dim(W, c)))
end
"`X` without the columns of the sectors in `drop`."
function drop_sectors(X::AbstractTensorMap, drop)
    isempty(drop) && return X
    W = domain(X)[1]
    Wr = space_from_dims(typeof(W), Dict(c => dim(W, c) for c in sectors(W) if !(c in drop)))
    Xr = zeros_like(X, scalartype(X), codomain(X) ← Wr)
    for (c, b) in blocks(Xr)
        size(b, 2) > 0 && (b .= block(X, c))
    end
    return Xr
end
"The isometry `V ← Wd` that is the identity on the full block of every sector in `secs` (and absent elsewhere), with the storage of `ref`."
function identity_columns(ref, T, V, secs)
    Wd = space_from_dims(spacetype(V), Dict(c => blockdim(V, c) for c in secs))
    E = zeros_like(ref, T, V ← Wd)
    for c in secs
        b = block(E, c)
        b[diagind(b)] .= one(T)
    end
    return E
end

"""
    adaptive_sketch(Vχ, Vfull, p, ritz; target = 0.5, floor = 2)

Sketch space with per-sector oversampling chosen from the previous step's Ritz values `ritz` (a diagonal
map per sector, descending): in sector `c` the smallest `p_c` in `floor:p` with
`σ[χ_c + p_c] / σ[χ_c] ≤ target`, and `p` where no computed value satisfies it. Sectors with a large gap
at their cut get a narrow sketch; near-degenerate ones keep the full `p`.
"""
function adaptive_sketch(Vχ, Vfull, p::Int, ritz; target::Real = 0.5, floor::Int = 2)
    dims = Dict{sectortype(Vχ), Int}()
    for c in sectors(Vχ)
        χc = dim(Vχ, c)
        sv = c in blocksectors(ritz) ? sort(abs.(Array(block(ritz, c).diag)); rev = true) : Float64[]
        pc = p
        if length(sv) > χc && sv[χc] > 0
            j = findfirst(i -> sv[i] <= target * sv[χc], (χc + 1):length(sv))
            j === nothing || (pc = clamp(j, floor, p))
        end
        dims[c] = pc
    end
    return infimum(Vfull, Vχ ⊕ space_from_dims(typeof(Vχ), dims))
end


# ------------------------------------------------------------------------------------------
# 11. One framework for the block Krylov and subspace-iteration projectors
# ------------------------------------------------------------------------------------------
#
# Every projector call works on the same objects:
#   - the lazy product of dense enlarged corners (`InfiniteEnv`, fermionic twists included), or the
#     dense Hermitian corner for C4v;
#   - a warm start carried between CTMRG iterations: the right Ritz vectors, padded to the sketch;
#   - a per-sector sketch (`:per_sector`, `:occupied`, or `:adaptive` from the previous Ritz values with a
#     stagnation fallback);
#   - a Rayleigh–Ritz step on the basis built so far, whose intermediates (Mᴴ Q, Qᴴ M_L) give the
#     projectors;
#   - a whole-block alignment rotation of the kept vectors against the previous step's (one polar factor per
#     sector) that moves the carried state into the next environment's gauge.
# The amount of work per call is a level:
#   level 1: one block, Q = orth(M X), Mᴴ Q (the alternating subspace-iteration step);
#   level d ≥ 2: block Krylov (block GKL), d blocks.
# Levels 1:krylovdepth, adding blocks until the kept subspace's error is below max(tol, rtol · c), where c is
# the kept-subspace change of the previous CTMRG step (small rtol: steps exact enough for Anderson mixing); both
# are rms sin θ of a subspace angle, bounded through every kept pair's residual and its distance to the discarded
# spectrum (`unconverged_pairs`) after every level, the first included. krylovdepth is the Krylov dimension in
# blocks, maxiter the number of cycles, each after the first a thick restart from the leading Ritz block.
# krylovdepth = maxiter = 1 is plain subspace iteration with one step per call.

"""
    stagnation!(settings, state, hist, change) -> hist

The projector's own stagnation test, so that the `:adaptive` sketch falls back to `:occupied` under any
driver: per bond the last 11 kept-subspace changes
are kept; once the latest has not halved over 10 steps while still above 1e-20 (sin²θ, so η ≈ 1e-10),
`state.safe` is set (to -1).
"""
function stagnation!(s, b, hist, change)
    isfinite(change) || return Float64[]
    hist = push!(copy(hist), change)
    length(hist) > 11 && popfirst!(hist)
    if s.sketch === :adaptive && b.safe[] == 0 && length(hist) == 11 && hist[end] > 1.0e-20 && hist[end] > 0.5 * hist[1]
        b.safe[] = -1
    end
    return hist
end

"Polar factor (closest unitary) of every sector block of a square map."
function sector_polar(O::AbstractTensorMap)
    R = similar(O)
    for (c, b) in blocks(O)
        F = try
            LinearAlgebra.svd(b)
        catch err   # gesdd occasionally fails on overlaps (LAPACKException); QR iteration does not
            err isa LinearAlgebra.LAPACKException || rethrow()
            LinearAlgebra.svd(b; alg = LinearAlgebra.QRIteration())
        end
        block(R, c) .= F.U * F.Vt
    end
    return R
end

"Mean sin²θ between the column spaces of two isometries with the same domain space (Inf if the spaces differ)."
subspace_change(U, Uref) = space(U) == space(Uref) ? max(0.0, 1 - norm(Uref' * U)^2 / dim(domain(U))) : Inf
"""
    subspace_angle(U, Uref)

The root mean square sin θ between the column spaces of two isometries with the same domain space (Inf if
the spaces differ), ‖U − Uref Urefᴴ U‖/√k. Linear in the angle and computed without the cancellation of
`subspace_change`'s 1 − ‖·‖², so it resolves angles down to round-off instead of ≈ 1e-8; the Krylov stopping
tests use it, so that their tolerances bound the angle of the kept subspace, and with it the error of the
projectors and of the fixed point (with the squared measure, tol = 1e-14 allowed angles of 1e-7
and a "converged" forward pass was 1e-8 away from its fixed point).
"""
subspace_angle(U, Uref) = space(U) == space(Uref) ? norm(U - Uref * (Uref' * U)) / sqrt(dim(domain(U))) : Inf

"""
    svd_levels(m, X₀, trunc; dense, target, krylovdepth, restart, keep, width) -> NamedTuple

One cycle of block GKL on the lazy product `m` from the right block `X₀` (section 11), or from a thick `restart`.
After every level the kept triplets' residuals ‖M v − σ u‖ = ‖(1 − Q Qᴴ) M v‖ (Mᴴ u = σ v holds exactly) follow from
the stored images of the right blocks, and the triplets that miss `unconverged_pairs` with `target` give the next left
block, so that converged triplets cost no further applications. The cycle ends once every kept triplet has
converged, or when the left basis would exceed `krylovdepth` times `width`. Sectors in `dense` get the identity
basis and their exact block of M.
"""
function svd_levels(
        m::InfiniteEnv, X₀, trunc; dense = (), target::Float64 = 0.0, krylovdepth::Int = 4,
        restart = nothing, keep = nothing,
        width::Int = X₀ === nothing ? 0 : dim(domain(X₀)),
    )
    mL, mR = halves(m)
    T = scalartype(m)
    X₀ = X₀ === nothing ? nothing : drop_sectors(X₀, dense)
    Qs, Ws, Ys = Any[], Any[], Any[]
    if !isempty(dense)
        # the dense sectors' blocks of M_L and M, from identity columns (block sparse: only those sectors)
        Qd = identity_columns(first_quadrant(m), T, codomain(m), dense)
        Wd = apply_left(mL, Qd')
        Yd = apply_adjoint(m, Qd)
        push!(Qs, Qd); push!(Ws, Wd); push!(Ys, Yd)
    end
    function rr()
        B = adjoint_catdomain(Ys)                           # Qallᴴ M
        u, s, vᴴ = svd_compact!(B)
        (uχ, sχ, vχᴴ), _ = truncate(svd_trunc!, (u, s, vᴴ), trunc)
        return (; u, s, vᴴ, uχ, sχ, vχᴴ)
    end
    depth, δ, conv, full = 0, NaN, false, false
    Vs, Vnext = Any[], nothing                              # right blocks of the block GKL recurrence
    MVs = Any[]                                             # their images
    if restart !== nothing   # thick restart: the kept Ritz block with its known images, no application of M
        krylov = true
        push!(Qs, restart.Q); push!(Ws, restart.W); push!(Ys, restart.Y)
        Vnext = restart.V
        depth = 1
    else
        krylov = dim(domain(X₀)) > 0
        if krylov
            MX = apply(m, X₀)
            push!(MVs, copy(MX))
            Q = qorth(MX)
            W = apply_left(mL, Q')                          # Qᴴ M_L
            Y = apply_adjoint(mR, join_left(W'))            # Mᴴ Q
            push!(Qs, Q); push!(Ws, W); push!(Ys, Y); push!(Vs, X₀)
            depth = 1
        end
    end
    r = rr()
    while krylov && krylovdepth > 1 # (krylovdepth = 1: one subspace-iteration step, unchecked)
        # block GKL: orthonormalize Mᴴ Q against the earlier right blocks before applying M, so that every
        # block is orthonormalized after each single application of M or Mᴴ (never M Mᴴ in one go)
        if Vnext === nothing
            R = copy(Ys[end])                               # Mᴴ (last left block)
            nR = norm(R)
            project_out!(R, Vs)
            Vnext = trunc_orth!(R, 1.0e-12 * nR)
            dim(domain(Vnext)) == 0 && (δ = 0.0; conv = true; break) # an invariant subspace: the Ritz pairs are exact
        end
        push!(Vs, Vnext)
        push!(MVs, apply(m, Vnext))
        Vnext = nothing
        # the kept triplets' residuals (1 − Q Qᴴ) M vᵢ, from the right blocks' images, which span the right Ritz
        # vectors; the next left block is formed from those of the unconverged triplets only
        vχ = copy(r.vχᴴ')
        Rk = MVs[1] * (Vs[1]' * vχ)
        for j in 2:length(Vs)
            mul!(Rk, MVs[j], Vs[j]' * vχ, true, true)
        end
        project_out!(Rk, Qs)
        active, δ = unconverged_pairs(colnorms(Rk), r.s, r.sχ, target)
        conv = all(isempty, values(active))
        conv && break
        nact = sum(length, values(active); init = 0)
        dim(codomain(r.u)) + nact > krylovdepth * width && (full = true; break)
        Z = project_out!(select_columns(Rk, active), Qs)
        nZ = norm(Z)
        # drop directions that are round-off relative to the block
        # before orthogonalization; with only a relative cut on Z itself, a saturated Krylov space
        # (small sectors, small D) adds noise columns that are not orthogonal to the earlier blocks,
        # so the Ritz vectors stop being isometric
        Qn = trunc_orth!(Z, 1.0e-12 * nZ)
        dim(domain(Qn)) == 0 && break
        Wn = apply_left(mL, Qn')
        push!(Qs, Qn); push!(Ws, Wn); push!(Ys, apply_adjoint(mR, join_left(Wn')))
        r = rr()
        depth += 1
    end
    # the leading Ritz block (per sector the first `keep` columns, dense sectors excluded) with its images,
    # for a thick restart: left Ritz vectors, their Qᴴ M_L and Mᴴ Q, and the right Ritz vectors (the next right
    # block of the recurrence), all from quantities already computed
    ritzblock = nothing
    if keep !== nothing && full # only a cycle that ran to its end is restarted
        sel = Dict(c => collect(1:min(dim(keep, c), blockdim(domain(r.u), c))) for c in sectors(keep) if !(c in dense) && c in blocksectors(r.u))
        uk = select_columns(r.u, sel)
        ritzblock = (; Q = basis_combine(Qs, uk), W = rows_combine(Qs, Ws, uk), Y = basis_combine(Ys, uk), V = select_columns(copy(r.vᴴ'), sel))
    end
    Ufull = basis_combine(Qs, r.u)
    Uχ = basis_combine(Qs, r.uχ)
    return (; Uχ, Sχ = r.sχ, Vχᴴ = r.vχᴴ, UᴴML = rows_combine(Qs, Ws, r.uχ), r.s, r.vᴴ, Ufull, depth, δ, conv, ritzblock)
end

"The smallest residual a basis of `K` vectors resolves for values up to `top`: orthonormalizing it loses about K eps."
roundoff_floor(K, top) = 10 * K * eps(typeof(float(top))) * top

"""
    unconverged_pairs(nr, vals, kept, target) -> active, δ

The per-pair stopping rule of `block_svdsolve` and `block_eigsolve`, as KrylovKit's: per sector the kept pairs (the
leading ones of `kept`, values by magnitude) whose residual norm (`nr[c]`, a vector in the order of `kept`;
sectors absent from `nr` are exact) exceeds `target` times the pair's distance to the sector's discarded spectrum,
δᵢ = |λᵢ| − |λ_{χ+1}| from the Ritz values `vals`, never below the round-off floor 10 K eps max |vals| (K the
sector's Ritz values, the basis size: orthonormalizing K vectors loses about K eps). A Ritz vector's component
outside the kept subspace is at most ‖rᵢ‖ / δᵢ (Davis–Kahan for a single vector, Wedin's for an SVD), and the kept
subspace's sin Θ is the root sum of these components, so its rms sin θ is then below `target`. Leading pairs get
δᵢ ≈ |λᵢ| (a relative residual), only pairs near the cut the gap at the cut. `δ` is the rms relative residual ‖r_i‖ / |λ_i|, reported
only.
"""
function unconverged_pairs(nr, vals, kept, target)
    Dh, Dall = kept, vals
    RT = real(eltype(Dall.data))
    top = maximum(abs, Dall.data; init = zero(RT))
    active = Dict{sectortype(Dh), Vector{Int}}()
    tot, n = 0.0, 0
    for (c, b) in blocks(Dh)
        λ = b.diag
        isempty(λ) && continue
        a = sort(abs.(collect(block(Dall, c).diag)); rev = true)
        cut = length(λ) < length(a) ? a[length(λ) + 1] : zero(RT) # the largest discarded |λ|
        atol = max.(target .* (abs.(λ) .- cut), roundoff_floor(length(a), top))
        rc = get(nr, c, zeros(RT, length(λ)))
        active[c] = findall(rc .> atol)
        tot += dim(c) * sum(abs2, rc ./ λ)
        n += dim(c) * length(λ)
    end
    return active, n == 0 ? 0.0 : sqrt(tot / n)
end
"Column norms of each block of `R`, as vectors."
colnorms(R) = Dict(c => Array(vec(sqrt.(sum(abs2, b; dims = 1)))) for (c, b) in blocks(R))

"""
    BlockKrylovSolver(; krylovdepth = 4, maxiter = 6, tol = 1e-12)

The settings of one call of `block_svdsolve` or `block_eigsolve`, named after KrylovKit's `GKL` and `Lanczos`.
The Krylov space grows by one block per level, a block being the columns of the start block `X₀` (the kept
dimension plus the oversampling, chosen per call); `krylovdepth` is the number of blocks per cycle, so KrylovKit's
`krylovdim` would be `krylovdepth` times the block width. A cycle that ends unconverged is thick-restarted from its
leading Ritz block, up to `maxiter` cycles in all. Both stop per pair as KrylovKit does, once every kept pair has a residual
below `tol` times its distance to its sector's discarded spectrum (`unconverged_pairs`), so that `tol` bounds the
kept subspace's rms sin θ (an angle: it is compared with the previous step's change; default 1e-12 as KrylovKit's). Both
check after every level and expand by the residuals of the kept pairs that are not yet converged: `block_eigsolve`
is block Davidson, and `block_svdsolve` forms the next left block from the unconverged triplets' left residuals and
the next right block from its adjoint image, with the cycle ending when the left basis reaches `krylovdepth` times
the start block's width. `krylovdepth = maxiter = 1` is one subspace-iteration step.
"""
Base.@kwdef struct BlockKrylovSolver
    krylovdepth::Int = 4
    maxiter::Int = 6
    tol::Float64 = 1.0e-12
end

"""
    block_svdsolve(m, X₀, trunc, alg::BlockKrylovSolver; dense = ()) -> U, S, Vᴴ, info

Truncated SVD of the lazy product `m` by block GKL from the right block `X₀ : domain(m) ← W` (`svd_levels`), with
the argument order of KrylovKit's `svdsolve(A, x₀, howmany, which, alg)`: the truncation strategy `trunc` takes the
place of `howmany` (always the largest singular values). Sectors in `dense` are decomposed exactly. Returns the kept
factors in the gauge of the Rayleigh–Ritz SVD (`S` diagonal, not normalized) and `info`: all Ritz values with their
left and right vectors (`U_ritz, S_ritz, Vᴴ_ritz`), the intermediate `UᴴML = Uᴴ M_L` from which the projectors
follow, the relative weight of the discarded Ritz values (`truncation_error`, a lower bound that misses the
spectrum beyond the Krylov space) and, as KrylovKit's `ConvergenceInfo`, `converged` (the estimate below `tol`),
`normres` (the last estimate), `numiter` (cycles) and `numops` (levels, block applications of the map). Holds no
state and draws no random numbers.
"""
function block_svdsolve(m::InfiniteEnv, X₀, trunc, alg::BlockKrylovSolver; dense = ())
    (; krylovdepth, maxiter, tol) = alg
    keep = maxiter > 1 ? domain(X₀)[1] : nothing # the sketch space, for the thick restarts
    width = dim(domain(X₀))
    r = svd_levels(m, X₀, trunc; dense, target = tol, krylovdepth, keep, width)
    numops, numiter = r.depth, 1
    while numiter < maxiter && krylovdepth > 1 # thick restart: keep the leading Ritz block with its images, expand from there
        r.ritzblock === nothing && break # stopped within the cycle: converged or at the floor
        r = svd_levels(m, nothing, trunc; dense, target = tol, krylovdepth, restart = r.ritzblock, keep, width)
        numops += r.depth - 1
        numiter += 1
    end
    truncation_error = sqrt(max(0.0, sum(abs2, r.s.data) - sum(abs2, r.Sχ.data))) / norm(r.Sχ)
    info = (;
        U_ritz = r.Ufull, S_ritz = r.s, Vᴴ_ritz = r.vᴴ, r.UᴴML, truncation_error,
        converged = r.conv, normres = r.δ, numiter, numops,
    )
    return r.Uχ, r.Sχ, r.Vχᴴ, info
end

"""
    block_eigsolve(Q, X₀, trunc, alg::BlockKrylovSolver; dense = ()) -> D, V, info

Truncated eigendecomposition of the Hermitian map `Q` by block Davidson without preconditioner from the block
`X₀ : domain(Q) ← W`: after the first block, the basis grows by the residuals of the kept pairs that have not yet
converged, computed from the stored images, so that converged pairs cost no more applications; a cycle ends when
the basis reaches `krylovdepth` times the start block's width, with the restarts of `block_svdsolve`, KrylovKit's
per-pair stopping rule (`BlockKrylovSolver`, checked every level) and KrylovKit's
`eigsolve(A, x₀, howmany, which, alg)` argument order. Sectors in `dense` are decomposed exactly. The kept pairs are those of largest |λ| that `trunc`
keeps (`D` diagonal). `info` holds all Ritz values and vectors (`D_ritz, V_ritz`), the relative weight of the
discarded Ritz values (`truncation_error`, as in `block_svdsolve`), `converged`, `normres` (the rms over the kept
pairs of ‖Q v − λ v‖ / |λ|, reported only), `numiter` and `numops`. Holds no state and draws no random numbers.
"""
function block_eigsolve(Q::AbstractTensorMap, X₀, trunc, alg::BlockKrylovSolver; dense = ())
    (; krylovdepth, maxiter, tol) = alg
    T = scalartype(Q)
    W = domain(X₀)[1]
    # Ritz pairs of the projected matrix ρ = Bᴴ Q B, which grows by one block row and column per level
    function ritz(ρ)
        D, v = eigh_full(ρ)
        (Dχ, vχ), _ = truncate(eigh_trunc!, (copy(D), copy(v)), trunc)
        return (; D, v, Dχ = copy(Dχ), vχ = copy(vχ))
    end
    unconverged(r, nr) = unconverged_pairs(nr, r.D, r.Dχ, tol)
    # the kept pairs' residuals Q v − λ v, from the stored images
    explicit_residuals(kb, QB, r) = basis_combine(QB, r.vχ) - basis_combine(kb, r.vχ) * r.Dχ
    function dense_blocks()
        Bd = identity_columns(Q, T, domain(Q), dense)
        QBd = zeros_like(Q, T, codomain(Q) ← domain(Bd))
        for c in dense
            block(QBd, c) .= block(Q, c)
        end
        return Bd, QBd
    end
    kb, QB, ρ = Any[], Any[], nothing
    function push_block!(b, qb)
        ρ = add_projection(ρ, kb, b, qb)
        push!(kb, b); push!(QB, qb)
        return nothing
    end
    isempty(dense) || push_block!(dense_blocks()...)
    X₀ = drop_sectors(X₀, dense)
    krylov = dim(domain(X₀)) > 0
    depth, δ, conv = 0, NaN, !krylov
    if krylov
        NAPPLY[] += 1; NVEC[] += dim(domain(X₀))
        b = qorth(Q * X₀)
        NAPPLY[] += 1; NVEC[] += dim(domain(b))
        push_block!(b, Q * b)
        depth = 1
    end
    r = ritz(ρ)
    numiter = krylov ? 1 : 0
    if krylov && krylovdepth == 1 # one subspace-iteration step: only the convergence check
        active, δ = unconverged(r, colnorms(explicit_residuals(kb, QB, r)))
        conv = all(isempty, values(active))
    elseif krylov
        levsum = 0
        done = false
        for round in 1:maxiter
            if round > 1 # thick restart: the leading Ritz block per sector with its image Q·(B v), no application
                done && break
                levsum += depth - 1
                numiter += 1
                Dh = r.D
                sel = Dict(c => sortperm(abs.(block(Dh, c).diag); rev = true)[1:min(dim(W, c), blockdim(domain(r.v), c))]
                    for c in sectors(W) if !(c in dense) && c in blocksectors(r.v))
                vk = select_columns(r.v, sel)
                Bk, QBk = basis_combine(kb, vk), basis_combine(QB, vk)
                empty!(kb); empty!(QB); ρ = nothing
                isempty(dense) || push_block!(dense_blocks()...) # the dense sectors keep their exact block
                push_block!(Bk, QBk)
                r = ritz(ρ)
                depth = 1
            end
            while true
                # block Davidson: the kept pairs' residuals from the stored images, and the next block from the
                # unconverged ones only, so that converged pairs cost no more applications
                R = explicit_residuals(kb, QB, r)
                active, δ = unconverged(r, colnorms(R))
                conv = all(isempty, values(active))
                conv && (done = true; break)
                dim(domain(ρ)) + sum(length, values(active)) > krylovdepth * dim(W) && break
                Z = select_columns(R, active)
                nZ = norm(Z)
                project_out!(Z, kb)
                # round-off cut relative to the block before
                # orthogonalization (see svd_levels)
                Bn = first(left_orth!(Z; trunc = trunctol(; atol = 1.0e-12 * nZ)))
                dim(domain(Bn)) == 0 && (done = true; conv = true; break) # an invariant subspace: the Ritz pairs are exact
                NAPPLY[] += 1; NVEC[] += dim(domain(Bn))
                push_block!(Bn, Q * Bn)
                r = ritz(ρ)
                depth += 1
            end
        end
        depth += levsum # levels over all restart rounds, for the statistics
    end
    dsort = sort(abs.(collect(r.D.data)); rev = true)
    truncation_error = sqrt(max(0.0, sum(abs2, dsort) - sum(abs2, r.Dχ.data))) / norm(r.Dχ)
    # the leading Ritz pairs per sector (twice the start block's width), the warm start of a next call
    Dh = r.D
    selr = Dict(c => sortperm(abs.(block(Dh, c).diag); rev = true)[1:min(c in sectors(W) ? 2 * dim(W, c) : typemax(Int), blockdim(domain(r.v), c))]
        for c in blocksectors(r.v))
    info = (;
        D_ritz = select_diagonal(r.D, selr), V_ritz = basis_combine(kb, select_columns(r.v, selr)), truncation_error,
        converged = conv, normres = δ, numiter, numops = depth,
    )
    return r.Dχ, basis_combine(kb, r.vχ), info
end

"`ρ` (the projection Bᴴ Q B on the basis blocks `kb`) extended by the block `b` with image `qb`, Hermitian."
function add_projection(ρ, kb, b, qb)
    M = b' * qb
    ρ === nothing && return project_hermitian(M)
    C = reduce(catcodomain, [bi' * qb for bi in kb]) # Bᴴ Q b
    return project_hermitian(catcodomain(catdomain(ρ, C), catdomain(C', M)))
end

"The rows of the coefficients `v` (one row per basis vector, the blocks `kb` in order, as `catdomain` joins them) that belong to block `j`."
function block_rows(v::AbstractTensorMap, kb, j)
    r = similar(v, scalartype(v), domain(kb[j]) ← domain(v))
    for (c, b) in blocks(r)
        off = sum(i -> blockdim(domain(kb[i]), c), 1:(j - 1); init = 0)
        b .= view(block(v, c), (off + 1):(off + size(b, 1)), :)
    end
    return r
end

"`B v` for the basis blocks `kb` and coefficients `v`, without joining the blocks."
function basis_combine(kb, v)
    Y = kb[1] * block_rows(v, kb, 1)
    for j in 2:length(kb)
        mul!(Y, kb[j], block_rows(v, kb, j), true, true)
    end
    return Y
end

"`vᴴ W` for the row blocks `ws` (block `j` with the rows of `domain(kb[j])`) and coefficients `v`, without joining the blocks."
function rows_combine(kb, ws, v)
    Y = block_rows(v, kb, 1)' * ws[1]
    for j in 2:length(ws)
        mul!(Y, block_rows(v, kb, j)', ws[j], true, true)
    end
    return Y
end

"`(t₁ ⋯ tₖ)ᴴ` for blocks `ts` joined along the domain as `catdomain` joins them, in one allocation."
function adjoint_catdomain(ts)
    W = reduce(⊕, (domain(t)[1] for t in ts))
    B = similar(ts[1], scalartype(ts[1]), W ← codomain(ts[1]))
    for (c, b) in blocks(B)
        off = 0
        for t in ts
            k = blockdim(domain(t), c)
            k > 0 && (view(b, (off + 1):(off + k), :) .= adjoint(block(t, c)))
            off += k
        end
    end
    return B
end

"`Z − B Bᴴ Z` in place, block by block and twice, for the orthonormal blocks `kb`."
function project_out!(Z, kb)
    for _ in 1:2, b in kb
        mul!(Z, b, b' * Z, -1, true)
    end
    return Z
end

"The diagonal entries `sel[c]` of each sector of `D`, in that order."
function select_diagonal(D::DiagonalTensorMap, sel)
    V = space_from_dims(spacetype(D), Dict(c => length(i) for (c, i) in sel))
    S = DiagonalTensorMap{eltype(D.data)}(undef, V)
    for (c, i) in sel
        isempty(i) || (block(S, c).diag .= block(D, c).diag[i])
    end
    return S
end

# ------------------------------------------------------------------------------------------
# 12. The block methods as decomposition algorithms
# ------------------------------------------------------------------------------------------
#
# `BlockKrylovSVD` and `BlockKrylovEigh` are the decomposition algorithms of `HalfInfiniteProjector`,
# `FullInfiniteProjector` and `C4vEighProjector` that use the cores above on the lazy product of enlarged
# corners (C₄ᵥ: on the dense Hermitian corner). Both carry state between CTMRG steps in a `BlockState`
# that all bonds share, keyed by the bond. Before each decomposition the projector binds the bond's key,
# truncation strategy and current space (`_bind_decomposition`); their `svd_trunc!` and `eigh_trunc!` then choose
# the sketch, the warm start and the level, call the core, align the result with the previous step's and
# store the new state.

"""
    BlockSettings(; kwargs...)

The settings of `BlockKrylovSVD` and `BlockKrylovEigh`: `oversampling`
(per kept sector; `nothing`, the default, gives max(8, ⌈0.15 χ⌉)), `sketch` (`:adaptive`, `:occupied` or
`:per_sector`), `sketch_floor`, `sketch_target`, `rtol`, `tol`, `krylovdepth`, `maxiter` (the last
three as in `BlockKrylovSolver`; each call's `tol` is `max(tol, rtol · c)`, see `scaled_target`), `align` (the
rotation of the kept vectors onto the previous step's, one polar factor per sector, that regauges the carried state), `dense_ratio`, `dense_min`,
`exact_truncation_error` (see `projector_contraction_metrics`) and `bond_rng` (see `call_rng`).
"""
Base.@kwdef struct BlockSettings
    oversampling::Union{Int, Nothing} = nothing
    sketch::Symbol = :adaptive
    sketch_floor::Int = 2
    sketch_target::Float64 = 0.5
    rtol::Float64 = 1.0
    tol::Float64 = 1.0e-12 # as KrylovKit's default; targets below the round-off floor stop at the floor
    krylovdepth::Int = 4 # blocks per cycle
    maxiter::Int = 6 # cycles, thick-restarted from the current Ritz vectors while a cycle ends unconverged
    align::Bool = true
    dense_ratio::Float64 = 0.0
    dense_min::Int = 0
    exact_truncation_error::Bool = true # leading_boundary: the exact value once per run (one dense product per bond)
    cold_tol_factor::Float64 = 1.0e2 # calls without a previous change: tol = min(cold_tol_factor · run tol, cold_tol_max)
    cold_tol_max::Float64 = 1.0e-4
    run_tol::Float64 = NaN # the leading_boundary tolerance, set on the run's copy (projector_initialize)
    bond_rng::Bool = false
end

"""
    BlockState(seed = 1234)

The state that a block decomposition carries between CTMRG steps, shared by all bonds and keyed by bond:
the random generator, the carried Ritz bases and kept vectors (`cache`), the alignment reference (`ref`,
not updated while `freeze` is set), the kept space chosen by a gap split (`override`), the flags
`gap_probe` and `safe` and the counters `stats` (calls, levels summed, sketch width summed).
"""
struct BlockState
    rng::Xoshiro
    cache::Dict{Any, Any}
    ref::Dict{Any, Any}
    freeze::Base.RefValue{Bool}
    override::Dict{Any, Any}
    gap_probe::Base.RefValue{Bool}
    safe::Base.RefValue{Int}
    stats::Dict{Symbol, Int}
end
BlockState(seed::Integer = 1234) = BlockState(
    Xoshiro(seed), Dict{Any, Any}(), Dict{Any, Any}(), Ref(false), Dict{Any, Any}(), Ref(false), Ref(0),
    Dict(:calls => 0, :levels => 0, :width => 0, :ns => 0),
)

# the generator of a call's random columns: the shared one, or with `bond_rng` one seeded by the bond key, so that
# copies of a state give the same decomposition whatever the thread order
call_rng(s::BlockSettings, b::BlockState, key) = s.bond_rng ? Xoshiro(hash(key)) : b.rng

"""
    BlockKrylovSVD(; seed = 1234, kwargs...)

Truncated SVD by the block methods of section 11 on the lazy product of enlarged corners, as the decomposition
algorithm of `HalfInfiniteProjector` and `FullInfiniteProjector`, for example

    HalfInfiniteProjector(; decomposition_alg = (; fwd_alg = BlockKrylovSVD(; oversampling = 10)))

or `decomposition_alg = (; alg = :BlockKrylov, oversampling = 10)` in the keywords of a CTMRG algorithm. The
keywords are those of [`BlockSettings`](@ref). The algorithm carries a [`BlockState`](@ref) between CTMRG
steps, so one instance serves one CTMRG run at a time; the projector binds it to a bond before every
decomposition, which sets `key`, `trunc` and the bond's current space `vprev`.
"""
struct BlockKrylovSVD{K, T, V}
    settings::BlockSettings
    state::BlockState
    key::K
    trunc::T
    vprev::V
end
BlockKrylovSVD(; seed::Integer = 1234, kwargs...) =
    BlockKrylovSVD(BlockSettings(; kwargs...), BlockState(seed), nothing, nothing, nothing)

"""
    BlockKrylovEigh(; seed = 1234, kwargs...)

Truncated eigendecomposition of the Hermitian enlarged corner by the block methods of section 11, as the
decomposition algorithm of `C4vEighProjector`, for example

    C4vEighProjector(; decomposition_alg = (; fwd_alg = BlockKrylovEigh(; oversampling = 10)))

The keywords and the carried state are those of [`BlockKrylovSVD`](@ref).
"""
struct BlockKrylovEigh{K, T, V}
    settings::BlockSettings
    state::BlockState
    key::K
    trunc::T
    vprev::V
end
BlockKrylovEigh(; seed::Integer = 1234, kwargs...) =
    BlockKrylovEigh(BlockSettings(; kwargs...), BlockState(seed), nothing, nothing, nothing)

const BlockDecomposition = Union{BlockKrylovSVD, BlockKrylovEigh}
const BlockHalfProjector = HalfInfiniteProjector{<:SVDAdjoint{<:BlockKrylovSVD}}
const BlockFullProjector = FullInfiniteProjector{<:SVDAdjoint{<:BlockKrylovSVD}}
const BlockC4vProjector = C4vEighProjector{<:EighAdjoint{<:BlockKrylovEigh}}

PEPSKit.SVD_FWD_SYMBOLS[:BlockKrylov] = BlockKrylovSVD
PEPSKit.EIGH_FWD_SYMBOLS[:BlockKrylov] = BlockKrylovEigh
# FixedPointGradient differentiates the decomposition by a matrix-free truncated pullback (sparse_fixedpoint.jl); the
# sparse implicit rules differentiate the fixed point instead
PEPSKit._default_svd_rrule_alg(::BlockKrylovSVD) = :TruncPullback
PEPSKit._default_eigh_rrule_alg(::BlockKrylovEigh) = :TruncPullback

"The decomposition `d` bound to one bond: its key, truncation strategy and current space."
bind_bond(d::BlockKrylovSVD, key, trunc, vprev) = BlockKrylovSVD(d.settings, d.state, key, trunc, vprev)
bind_bond(d::BlockKrylovEigh, key, trunc, vprev) = BlockKrylovEigh(d.settings, d.state, key, trunc, vprev)
"The decomposition `d` with a fresh state."
fresh_state(d::BlockKrylovSVD) = BlockKrylovSVD(d.settings, BlockState(), nothing, nothing, nothing)
fresh_state(d::BlockKrylovEigh) = BlockKrylovEigh(d.settings, BlockState(), nothing, nothing, nothing)


"""
    block_decomposition(alg) -> Union{BlockKrylovSVD, BlockKrylovEigh, Nothing}
    block_state(alg) -> BlockState

The block decomposition of a projector or CTMRG algorithm (`nothing` for any other decomposition), and its
carried state.
"""
block_decomposition(alg::Union{HalfInfiniteProjector, FullInfiniteProjector, C4vEighProjector}) =
    _block(PEPSKit.decomposition_algorithm(alg).fwd_alg)
block_decomposition(alg::CTMRGAlgorithm) = block_decomposition(alg.projector_alg)
block_decomposition(alg) = nothing
_block(d::BlockDecomposition) = d
_block(d) = nothing
block_state(alg) = block_decomposition(alg).state

# A call without a previous step's change to scale by (no carried state, or the call after it) is held to the run's
# tolerance, as the dynamic tolerances scale a solver by the error it serves: min(cold_tol_factor · tol, cold_tol_max)
# with the leading_boundary tolerance, converged outside a run. rtol as an absolute angle let these calls stop at
# depth 1 and throw a converged start off (doubling the Hubbard run, 29112); converged with restarts they cost up to
# 30 levels per bond (29125).
cold_target(s::BlockSettings) =
    isfinite(s.run_tol) ? max(s.tol, min(s.cold_tol_factor * s.run_tol, s.cold_tol_max)) : s.tol

# The scale of the error a call may make: the smaller of the previous step's kept-subspace angle and the square root
# of its kept-spectrum change. The angle is not gauge invariant: the environment's bond basis changes between steps
# until the alignment settles (from a stored start the angle was 0.1–0.4 for several steps while the spectra changed
# by 1e-7), and a call scaled by it stopped at depth 1 with errors of 1e-3 that threw the converged start off. The
# spectra are gauge invariant and respond to a projector error θ at second order (29122: η 7e-8 → 1e-4 after
# θ ≈ 1e-3), so θ ≲ √(spectrum change) does not disturb them.
step_scale(st) = st === nothing ? Inf : min(st.angle, sqrt(get(st, :schange, Inf)))
scaled_target(s::BlockSettings, st) =
    (sc = step_scale(st); isfinite(sc) ? max(s.tol, s.rtol * sc) : cold_target(s))

"Relative change of the kept spectrum between steps: per sector the sorted magnitudes of `D` and `Dprev`, each normalized; Inf across spaces."
function spectrum_change(D, Dprev)
    (Dprev === nothing || space(D) != space(Dprev)) && return Inf
    nD, nP = norm(D), norm(Dprev)
    a = 0.0
    for (c, x) in blocks(D)
        u = sort(abs.(x.diag); rev = true)
        v = sort(abs.(block(Dprev, c).diag); rev = true)
        a += dim(c) * sum(abs2, u ./ nD .- v ./ nP)
    end
    return sqrt(a)
end

"Oversampling per kept sector: the given value, or by default max(8, ⌈0.15 χ⌉) for kept dimension χ."
oversampling_for(s::BlockSettings, Vχ) = s.oversampling === nothing ? max(8, ceil(Int, 0.15 * dim(Vχ))) : s.oversampling

"The sketch space of one call: probe, adaptive (from the previous Ritz values) or a fixed rule."
function framework_sketch(s::BlockSettings, b::BlockState, Vprev, Vfull, strategy, st)
    Vχ = strategy isa TensorKit.Factorizations.TruncationSpace ? strategy.space : Vprev
    p = oversampling_for(s, Vχ)
    b.gap_probe[] && return block_sketch(Vprev, Vfull, p, strategy; rule = :per_sector)
    if s.sketch === :adaptive && b.safe[] == 0 && st !== nothing && strategy isa TensorKit.Factorizations.TruncationSpace
        return adaptive_sketch(strategy.space, Vfull, p, st.ritz; target = s.sketch_target, floor = s.sketch_floor)
    end
    rule = s.sketch === :adaptive ? :occupied : s.sketch
    return block_sketch(Vprev, Vfull, p, strategy; rule, floor = s.sketch_floor)
end

"""
    svd_trunc!(m::InfiniteEnv, d::BlockKrylovSVD) -> U, S, Vᴴ, ϵ

Truncated SVD of the lazy product `m` at the bond that `d` is bound to. Picks the kept space (a gap split's override,
else the bound truncation), the sketch, the warm start and the level from the carried state, calls `block_svdsolve`
and stores the new state, with the rotation that aligns the kept vectors with the reference (`Q`, applied to the
carried state after the step, `projector_step!`) and the intermediate `Uᴴ M_L` (`left_product`). Returns the kept
factors (`S` diagonal, not normalized) and the weight of the discarded Ritz values, a lower bound on the truncation
error.
"""
function MatrixAlgebraKit.svd_trunc!(m::InfiniteEnv, d::BlockKrylovSVD)
    s, b, key = d.settings, d.state, d.key
    override = shared_get(b.override, key, nothing)
    strategy = override !== nothing ? truncspace(override) : d.trunc
    st = shared_get(b.cache, key, nothing)
    # a state from other spaces
    (st !== nothing && codomain(st.V) != domain(m)) && (st = nothing)
    W = framework_sketch(s, b, d.vprev, fuse(domain(m)), strategy, st)
    rng = call_rng(s, b, key)
    X₀ = st === nothing ? qorth(randn_like(rng, first_quadrant(m), scalartype(m), domain(m) ← W)) :
        warm_block(st.V, W, c -> 1:blockdim(domain(st.V), c); rng)
    dense = dense_sectors(domain(m), W, s.dense_ratio, s.dense_min)
    target = scaled_target(s, st)
    solver = BlockKrylovSolver(; s.krylovdepth, s.maxiter, tol = target)
    t0 = time_ns()
    U, S, Vᴴ, info = block_svdsolve(m, X₀, strategy, solver; dense)
    b.stats[:ns] += Int(time_ns() - t0)
    UᴴML = info.UᴴML
    depth, δ = info.numops, info.normres
    b.stats[:calls] += 1; b.stats[:levels] += depth; b.stats[:width] += dim(W)
    # alignment with the reference (by default the previous step's aligned kept vectors; frozen on request)
    R = nothing
    ref = shared_get(b.ref, key, nothing)
    if s.align && ref !== nothing && space(ref.U) == space(U) && space(ref.Vᴴ) == space(Vᴴ)
        R = sector_polar(U' * ref.U + Vᴴ * ref.Vᴴ')
    end
    # simultaneous bonds stay unaligned: their regauge after the step cancels R on the kept leg (`regauge_cache!`)
    Ua, Vaᴴ = (R === nothing || key isa NTuple{3, Int}) ? (U, Vᴴ) : (U * R, R' * Vᴴ)
    b.freeze[] || shared_set!(b.ref, key, (; U = Ua, Vᴴ = Vaᴴ))
    change = st === nothing ? Inf : subspace_change(Ua, st.U)
    angle = st === nothing ? Inf : subspace_angle(Ua, st.U)
    schange = st === nothing ? Inf : spectrum_change(S, st.S)
    hist = stagnation!(s, b, st === nothing ? Float64[] : st.hist, change)
    shared_set!(b.cache, key, (;
        V = copy(info.Vᴴ_ritz'), Ufull = info.U_ritz, ritz = info.S_ritz, U = Ua, Vᴴ = Vaᴴ, S, Q = R, change, angle, schange,
        width = dim(W), depth, δ, hist, left = (; U, UᴴML),
    ))
    return U, S, Vᴴ, info.truncation_error * norm(S)
end

const LazyHalfProjector = HalfInfiniteProjector{<:SVDAdjoint{<:BlockKrylovSVD}}
const LazyFullProjector = FullInfiniteProjector{<:SVDAdjoint{<:BlockKrylovSVD}}

# outside the AD trace: Zygote's pullback of the composed lens fails (31288)
function _bind_decomposition(alg::Union{LazyHalfProjector, LazyFullProjector}, trunc, key, edge)
    return ChainRulesCore.ignore_derivatives() do
        @set alg.decomposition_alg.fwd_alg = bind_bond(alg.decomposition_alg.fwd_alg, key, trunc, edge_space(edge))
    end
end

# sequential runs keep the projectors rotated onto the previous step's (their bonds are keyed in rotated frames, which
# the per-step regauge does not map); `nothing` for the simultaneous keys
function sequential_rotation(d::BlockKrylovSVD)
    (d.key isa Tuple && first(d.key) === :sequential) || return nothing
    st = shared_get(d.state.cache, d.key, nothing)
    return st === nothing ? nothing : st.Q
end

"""
    left_product(U, M_L, d)

`Uᴴ M_L`, from the intermediate that the block decomposition `d` stored with this `U` (once), else as a product.
"""
left_product(U, mL, d) = U' * mL
function left_product(U, mL, d::BlockKrylovSVD)
    st = shared_get(d.state.cache, d.key, nothing)
    left = st === nothing ? nothing : get(st, :left, nothing)
    (left === nothing || left.U !== U) && return U' * mL
    shared_set!(d.state.cache, d.key, merge(st, (; left = nothing)))
    return left.UᴴML
end
function ChainRulesCore.rrule(config::RuleConfig{>:HasReverseMode}, ::typeof(left_product), U, mL, d::BlockKrylovSVD)
    y, pb = rrule_via_ad(config, left_product, U, mL, nothing)
    return y, Δ -> (NoTangent(), Base.front(Base.tail(pb(Δ)))..., NoTangent())
end

# the dense projectors' `contract_projectors`, with `Uᴴ M_L` from the decomposition where it has it; S normalized by
# the kept weight, which stands in for the dense projectors' `normalize(M)` (‖M‖ needs M itself)
function PEPSKit.compute_projector(enlarged_corners, alg::Union{LazyHalfProjector, LazyFullProjector}, allocator)
    m = infinite_env(Tuple(enlarged_corners), allocator)
    svd_alg = PEPSKit.decomposition_algorithm(alg)
    U, S, Vᴴ, truncation_error = svd_trunc!(m, svd_alg)
    nrm = norm(S)
    S, truncation_error = S / nrm, truncation_error / nrm
    mL, mR = halves(m)
    isqS = sdiag_pow(S, -0.5)
    P_left = mR * Vᴴ' * isqS
    P_right = isqS * left_product(U, mL, svd_alg.fwd_alg)
    R = ChainRulesCore.ignore_derivatives(() -> sequential_rotation(svd_alg.fwd_alg))
    R === nothing || ((P_left, P_right) = (P_left * R, R' * P_right))
    return (P_left, P_right), (; U, S, V = Vᴴ, truncation_error)
end

"""
    eigh_trunc!(Q, d::BlockKrylovEigh) -> D, V, ϵ

The C₄ᵥ counterpart of `svd_trunc!(m, ::BlockKrylovSVD)` on the dense Hermitian corner `Q`: the kept space, sketch,
warm start and level from the carried state, `block_eigsolve`, the alignment rotation (applied to the
carried state after the step, `projector_step!`) and the new state. Returns the kept eigenpairs (`D` diagonal) and
the weight of the discarded Ritz values.
"""
function MatrixAlgebraKit.eigh_trunc!(Q::AbstractTensorMap, d::BlockKrylovEigh)
    s, b, key = d.settings, d.state, d.key
    override = get(b.override, key, nothing)
    Vχ, strategy = override !== nothing ? (override, truncspace(override)) : (d.vprev, d.trunc)
    st = get(b.cache, key, nothing)
    T = scalartype(Q)
    W = framework_sketch(s, b, Vχ, fuse(domain(Q)), strategy, st)
    (st !== nothing && codomain(st.Bv) != domain(Q)) && (st = nothing)
    order(D) = c -> sortperm(abs.(block(D, c).diag); rev = true)
    rng = call_rng(s, b, key)
    X₀ = st === nothing ? qorth(randn_like(rng, Q, T, domain(Q) ← W)) : warm_block(st.Bv, W, order(st.ritz); rng)
    dense = dense_sectors(domain(Q), W, s.dense_ratio, s.dense_min)
    target = scaled_target(s, st)
    solver = BlockKrylovSolver(; s.krylovdepth, s.maxiter, tol = target)
    t0 = time_ns()
    D, V, info = block_eigsolve(Q, X₀, strategy, solver; dense)
    b.stats[:ns] += Int(time_ns() - t0)
    depth, δ = info.numops, info.normres
    Vprev = (st !== nothing && space(st.V) == space(V)) ? st.V : nothing
    Vref = get(b.ref, key, nothing)
    R = nothing
    s.align && Vref !== nothing && space(Vref) == space(V) && (R = sector_polar(V' * Vref))
    # the C₄ᵥ bond stays unaligned, as the simultaneous bonds of `svd_trunc!`: the regauge after the step rotates the outer leg only
    Va = (R === nothing || key === :c4v) ? V : V * R
    b.freeze[] || (b.ref[key] = Va)
    change = Vprev === nothing ? Inf : subspace_change(Va, Vprev)
    angle = Vprev === nothing ? Inf : subspace_angle(Va, Vprev)
    schange = st === nothing ? Inf : spectrum_change(D, st.Dχ)
    hist = stagnation!(s, b, st === nothing ? Float64[] : st.hist, change)
    b.stats[:calls] += 1; b.stats[:levels] += depth; b.stats[:width] += dim(W)
    b.cache[key] = (;
        Bv = info.V_ritz, ritz = info.D_ritz, V = Va, Dχ = D, Q = R, change, angle, schange, width = dim(W), depth, δ, hist,
    )
    return D, V, info.truncation_error * norm(D)
end

# the dense projector's `c4v_projector!`, bound to the bond
function c4v_projector!(Q, alg::BlockC4vProjector)
    alg = bind_c4v(alg, Q)
    D, V, truncation_error = eigh_trunc!(Q, PEPSKit.decomposition_algorithm(alg))
    return V, (; contraction_metrics = (; truncation_error), D, V)
end
# outside the AD trace, as `_bind_decomposition`
function bind_c4v(alg::BlockC4vProjector, Q)
    return ChainRulesCore.ignore_derivatives() do
        V1 = domain(Q)[1]
        d = bind_bond(alg.decomposition_alg.fwd_alg, :c4v, truncation_strategy(alg), isdual(V1) ? flip(V1) : V1)
        @set alg.decomposition_alg.fwd_alg = d
    end
end

c4v_renormalize_corner(new_edge::CTMRGEdgeTensor, projector, info, alg::BlockC4vProjector, allocator) = info.D / norm(info.D)

"""
    get_reference(alg) / set_reference!(alg, ref) / freeze_reference!(alg, frozen = true)

The alignment reference of a block decomposition (`alg` a projector or CTMRG algorithm with one): per bond key
`(; U, Vᴴ)` (C₄ᵥ, key `:c4v`: the kept `V`). By default it follows the previous step; frozen, every step is
aligned to the same reference (the gauge of a mixing or gradient scheme). `set_reference!` replaces it, e.g.
with a saved one.
"""
get_reference(alg) = copy(block_state(alg).ref)
set_reference!(alg, ref) = (b = block_state(alg); empty!(b.ref); merge!(b.ref, ref); alg)
freeze_reference!(alg, frozen::Bool = true) = (block_state(alg).freeze[] = frozen; alg)

# the last simultaneous step's alignment rotations as bond gauges, per bond as `fix_relative_phases` takes them
# (nothing without cached rotations): the unaligned output is the aligned one in the gauge `fix_relative_phases(·, σ)`
function alignment_gauge(b::BlockState, nr, nc)
    sts = [get(b.cache, (d, r, c), nothing) for d in 1:4, r in 1:nr, c in 1:nc]
    all(st -> st === nothing || st.Q === nothing, sts) && return nothing
    σ = Array{Any}(undef, 4, nr, nc)
    for d in 1:4, r in 1:nr, c in 1:nc
        st = sts[d, r, c]
        σ[kept_bond((d, r, c), nr, nc)...] = st.Q === nothing ? id(storagetype(st.U), domain(st.U)) : st.Q
    end
    return map(identity, σ)
end

# the bond that the projectors at `coordinate` cut (the kept leg of its U and Vᴴ)
function kept_bond((d, r, c), nr, nc)
    N, E, S, W = PEPSKit.NORTH, PEPSKit.EAST, PEPSKit.SOUTH, PEPSKit.WEST
    return d == N ? (N, r, mod1(c + 1, nc)) : d == E ? (E, mod1(r + 1, nr), c) :
        d == S ? (S, r, mod1(c - 1, nc)) : (W, mod1(r - 1, nr), c)
end

# the bonds on the χ legs of the enlarged corner at (dir, r, c): its codomain leg is the out leg of its first edge,
# its domain leg the in leg of its second (`EnlargedCorner`, `fix_gauge_*_edge`)
function enlarged_corner_bonds((dir, r, c), nr, nc)
    N, E, S, W = PEPSKit.NORTH, PEPSKit.EAST, PEPSKit.SOUTH, PEPSKit.WEST
    p(i, n) = mod1(i, n)
    dir == NORTHWEST && return (W, r, p(c - 1, nc)), (N, p(r - 1, nr), p(c + 1, nc))
    dir == PEPSKit.NORTHEAST && return (N, p(r - 1, nr), c), (E, p(r + 1, nr), p(c + 1, nc))
    dir == PEPSKit.SOUTHEAST && return (E, r, p(c + 1, nc)), (S, p(r + 1, nr), p(c - 1, nc))
    return (S, p(r + 1, nr), c), (W, p(r - 1, nr), p(c - 1, nc))
end

"""
`(σ ⊗ 1) X`: the bond gauge `σ` on the first leg of the codomain of `X`, as `σ` composed with `X` transposed (planar,
no twists) to that leg alone in its codomain, and transposed back. Forming `σ ⊗ 1` instead costs one contraction per
pair of fusion trees of `σ` and the identity.
"""
function on_first_leg(σ, X)
    N₁, N = numout(X), numind(X)
    p₂ = (ntuple(i -> N₁ + i, N - N₁)..., ntuple(i -> N₁ + 1 - i, N₁ - 1)...)
    Y = σ * transpose(X, ((1,), p₂))
    pos(l) = l == 1 ? 1 : 1 + findfirst(==(l), p₂)
    return transpose(Y, (ntuple(pos, N₁), ntuple(i -> pos(N₁ + i), N - N₁)))
end

"""
    regauge_cache!(b::BlockState, signs, nquadrants) -> b

Express the state that a block decomposition carries between simultaneous steps (warm starts, Ritz blocks,
kept vectors and alignment reference) in the gauge of `fix_relative_phases(env, signs)`, for the environment
`env` it was last applied to, with `nquadrants` 2 (half-infinite) or 4 (full-infinite). The half-infinite
environment at a coordinate becomes `σ_L M σ_Rᴴ`, with `σ_L` and `σ_R` the gauges of the bonds on its outer χ
legs, so its Ritz vectors become `σ_L U` and `σ_R V`; the kept leg takes the gauge of the bond the coordinate
cuts. Without this, a warm start after a gauge change starts from vectors whose χ components are rotated by the
gauge, and is no better than a cold start.
"""
function regauge_cache!(b::BlockState, signs, nquadrants::Int)
    nr, nc = size(signs)[2:3]
    for co in collect(keys(b.cache))
        st = b.cache[co]
        first_q, last_q = nquadrants == 2 ? (co, _next_coordinate(co, nr, nc)) :
            (_next_coordinate(_next_coordinate(_next_coordinate(co, nr, nc), nr, nc), nr, nc),
            _next_coordinate(_next_coordinate(co, nr, nc), nr, nc))
        σL = signs[first(enlarged_corner_bonds(first_q, nr, nc))...]
        σR = signs[last(enlarged_corner_bonds(last_q, nr, nc))...]
        σK = signs[kept_bond(co, nr, nc)...]
        # a state from the spaces before the last step, which changed them (growth, truncgap): dropped, as `svd_trunc!`
        # would drop it at the next step
        if domain(σL)[1] != space(st.U, 1) || domain(σR)[1] != space(st.V, 1)
            delete!(b.cache, co)
            delete!(b.ref, co)
            continue
        end
        # Ufull keeps the gauge of its step: only the implicit rule reads it, through `unregauged_cache`
        # the kept leg's gauge is the bond's own rotation Q, which the unaligned U and Vᴴ already absorb (`svd_trunc!`)
        U, Vᴴ = (σK === st.Q || st.Q === nothing) ? (on_first_leg(σL, st.U), on_first_leg(σR, copy(st.Vᴴ'))') :
            (on_first_leg(σL, st.U) * σK', σK * on_first_leg(σR, copy(st.Vᴴ'))')
        b.cache[co] = merge(st, (; V = on_first_leg(σR, st.V), U, Vᴴ))
        ref = get(b.ref, co, nothing)
        ref === nothing || (b.ref[co] = ref.U === st.U && ref.Vᴴ === st.Vᴴ ? (; U, Vᴴ) :
            (; U = on_first_leg(σL, ref.U) * σK', Vᴴ = σK * on_first_leg(σR, copy(ref.Vᴴ'))'))
    end
    return b
end
# C₄ᵥ: every bond carries the same gauge R, on the domain χ leg of the enlarged corner; the kept leg stays unaligned
function regauge_cache!(b::BlockState, R)
    st = get(b.cache, :c4v, nothing)
    ref = get(b.ref, :c4v, nothing)
    V = st === nothing ? nothing : on_first_leg(R, st.V)
    st === nothing || (b.cache[:c4v] = merge(st, (; Bv = on_first_leg(R, st.Bv), V)))
    ref === nothing || (b.ref[:c4v] = st !== nothing && ref === st.V ? V : on_first_leg(R, ref))
    return b
end

"""
    root_projector(alg) -> C4vEighProjector

The projector of the implicit rule's extra step after a C₄ᵥ forward pass with the block projector `alg`:
unaligned, so that the step's corner is the diagonal `D` in the gauge of its own decomposition, like the
forward environment's; on the kept space of the last step; and warm-started from a copy of `alg`'s carried state,
which the last step's regauge left in the returned environment's gauge.
"""
function root_projector(alg::BlockC4vProjector)
    d = alg.decomposition_alg.fwd_alg
    b = d.state
    st = get(b.cache, :c4v, nothing)
    trunc = st === nothing ? alg.trunc : truncspace(domain(st.V)[1])
    state = BlockState(
        copy(b.rng), copy(b.cache), Dict{Any, Any}(), Ref(false), Dict{Any, Any}(), Ref(false), Ref(0),
        Dict(:calls => 0, :levels => 0, :width => 0, :ns => 0),
    )
    settings = d.settings
    root = BlockKrylovEigh((@set settings.align = false), state, nothing, nothing, nothing)
    return C4vEighProjector(EighAdjoint(root, alg.decomposition_alg.rrule_alg), trunc, alg.verbosity)
end

# The simultaneous and C₄ᵥ projectors are not rotated: every step's environment is in the gauge of its own decompositions, its kept
# blocks diagonal, as in dense CTMRG. The alignment rotations only move the carried state (warm starts, Ritz blocks,
# kept vectors, reference) into the new environment's gauge after each step, once all bonds' rotations are known (a
# decomposition's outer legs belong to neighbouring cuts). They stay cached until the next step, for the implicit
# rule's root (`alignment_gauge`). Sequential runs instead keep their projectors rotated (`sequential_rotation`).
projector_initialize(alg::Union{BlockHalfProjector, BlockFullProjector, BlockC4vProjector}, ctmrg_alg) =
    @set alg.decomposition_alg.fwd_alg.settings.run_tol = ctmrg_alg.tol
projector_step!(alg::BlockHalfProjector, env, envprev, allocator) = (seed_rotations!(alg, env, envprev, allocator); regauge_step!(block_state(alg), env, 2))
projector_step!(alg::BlockFullProjector, env, envprev, allocator) = (seed_rotations!(alg, env, envprev, allocator); regauge_step!(block_state(alg), env, 4))
"""
    seed_rotations!(alg, env, envprev, allocator)

Rotations for the bonds that had no reference in the step from `envprev` to `env` (a cold start, or the step after a
change of their spaces), from the gauge fix of `env` against `envprev`. Later rotations are measured against a
reference moved by the earlier ones, so a gauge change they never saw stays missing from all of them. The rotations
only warm later steps, so the scrambling fix with loose fixed points suffices.
"""
function seed_rotations!(alg, env, envprev, allocator)
    d = block_decomposition(alg)
    b = d.state
    d.settings.align || return nothing
    bonds = [co for (co, st) in b.cache if co isa NTuple{3, Int} && st.Q === nothing]
    isempty(bonds) && return nothing
    # a step that changed the spaces has no gauge to its input; its bonds are seeded after the next step
    (space.(env.corners) == space.(envprev.corners) && space.(env.edges) == space.(envprev.edges)) || return nothing
    σ = PEPSKit.compute_relative_phases(env, envprev, PEPSKit.ScramblingEnvGauge(), allocator)
    # complex from the Arnoldi fixed points, but real up to round-off for real environments
    scalartype(env.corners[1]) <: Real && (σ = map(real, σ))
    nr, nc = size(env.corners)[2:3]
    for co in bonds
        st = b.cache[co]
        R = σ[kept_bond(co, nr, nc)...]' # the gauge fix maps env to envprev; the rotation maps the other way
        domain(R) == domain(st.U) || continue
        b.cache[co] = merge(st, (; Q = R)) # U and Vᴴ stay unaligned, as in `svd_trunc!`
        b.freeze[] || (b.ref[co] = (; st.U, st.Vᴴ))
    end
    return nothing
end
function regauge_step!(b::BlockState, env, nquadrants)
    signs = alignment_gauge(b, size(env.corners)[2:3]...)
    signs === nothing || regauge_cache!(b, signs, nquadrants)
    return nothing
end

"""
    step_cache(alg, env) -> Dict

The carried state of `alg` with the regauge after its last step undone: its Ritz vectors in the gauge of the
environment `env` that step decomposed, as the implicit rule's preconditioner needs them.
"""
step_cache(alg::BlockHalfProjector, env) = unregauged_cache(block_state(alg), env, 2)
step_cache(alg::BlockFullProjector, env) = unregauged_cache(block_state(alg), env, 4)
function unregauged_cache(b::BlockState, env, nquadrants)
    signs = alignment_gauge(b, size(env.corners)[2:3]...)
    signs === nothing && return b.cache
    c = BlockState(
        copy(b.rng), copy(b.cache), Dict{Any, Any}(), Ref(false), Dict{Any, Any}(), Ref(false), Ref(0),
        Dict(:calls => 0, :levels => 0, :width => 0, :ns => 0),
    )
    return regauge_cache!(c, map(adjoint, signs), nquadrants).cache
end
function projector_step!(alg::BlockC4vProjector, env, envprev, allocator)
    seed_rotations!(alg, env, envprev, allocator)
    b = block_state(alg)
    st = get(b.cache, :c4v, nothing)
    (st === nothing || st.Q === nothing) || regauge_cache!(b, st.Q)
    return nothing
end
# C₄ᵥ: one bond, the same seed
function seed_rotations!(alg::BlockC4vProjector, env, envprev, allocator)
    d = block_decomposition(alg)
    b = d.state
    st = get(b.cache, :c4v, nothing)
    (d.settings.align && st !== nothing && st.Q === nothing) || return nothing
    (space.(env.corners) == space.(envprev.corners) && space.(env.edges) == space.(envprev.edges)) || return nothing
    σ = PEPSKit.compute_relative_phases(env, envprev, PEPSKit.ScramblingEnvGauge(), allocator)[1]
    scalartype(env.corners[1]) <: Real && (σ = real(σ))
    R = σ'
    domain(R) == domain(st.V) || return nothing
    b.cache[:c4v] = merge(st, (; Q = R))
    b.freeze[] || (b.ref[:c4v] = st.V)
    return nothing
end

# The truncation error of each step is the weight of the discarded Ritz values, a lower bound that misses the spectrum
# beyond the Krylov space. Once per run, at the end of `leading_boundary`, the exact value replaces it: per bond the
# map M of the returned environment is formed densely (no decomposition) and the truncation error is
# ‖(1 − U Uᴴ) M‖ / ‖Uᴴ M‖ with the kept block U of M itself, a converged block decomposition warm-started from the
# carried state (which the last step's regauge left in the returned environment's gauge): the last step's kept block can be off
# by the environment's gauge drift, which η does not see (the spectra are gauge invariant), 4.8e-6 in the C4v test
# after its 4 minimal steps where the truncation error then read 5.4e-4 high (29188). It is computed as a residual, not as ‖M‖² − ‖Uᴴ M‖², which would lose everything below
# √eps; it equals the discarded weight when U spans the top of M's spectrum and exceeds it by second order in
# the angle otherwise (of the order of the convergence error). The largest value over the bonds is reported, as
# per step. Sequential runs keep the per-step value (their bonds are keyed in rotated frames).
projector_contraction_metrics(alg::BlockHalfProjector, network, env, metrics, allocator) =
    exact_truncation_error(alg, network, env, metrics, 2, allocator)
projector_contraction_metrics(alg::BlockFullProjector, network, env, metrics, allocator) =
    exact_truncation_error(alg, network, env, metrics, 4, allocator)
function exact_truncation_error(alg, network, env, metrics, nquadrants, allocator)
    d = block_decomposition(alg)
    d.settings.exact_truncation_error || return metrics
    bonds = [k for k in keys(d.state.cache) if k isa NTuple{3, Int}]
    isempty(bonds) && return metrics
    nr, nc = size(env.corners)[2:3]
    ec = map(co -> TensorMap(EnlargedCorner(network, env, co), allocator), PEPSKit.eachcoordinate(env, 1:4))
    ϵ = nothing
    for co in bonds # one bond at a time, so that only one dense M is held
        co2 = _next_coordinate(co, nr, nc)
        if nquadrants == 2
            quadrants = (ec[co...], ec[co2...])
        else
            co3 = _next_coordinate(co2, nr, nc)
            co4 = _next_coordinate(co3, nr, nc)
            quadrants = (ec[co4...], ec[co...], ec[co2...], ec[co3...])
        end
        st = d.state.cache[co]
        (codomain(st.U) == codomain(first(quadrants)) && domain(st.Vᴴ) == domain(last(quadrants))) || continue # the last step changed the environment spaces
        U, = block_svdsolve(infinite_env(Tuple(quadrants), allocator), copy(st.Vᴴ'), truncspace(domain(st.U)[1]), BlockKrylovSolver())
        M = TensorMap(infinite_env(Tuple(quadrants)))
        UᴴM = U' * M
        ϵ = max(something(ϵ, 0.0), norm(M - U * UᴴM) / norm(UᴴM))
    end
    isnothing(ϵ) && return metrics
    return merge(metrics, (; truncation_error = ϵ))
end
function projector_contraction_metrics(alg::BlockC4vProjector, network, env, metrics, allocator)
    d = block_decomposition(alg)
    st = get(d.state.cache, :c4v, nothing)
    (d.settings.exact_truncation_error && st !== nothing) || return metrics
    Q = project_hermitian(PEPSKit.c4v_enlarge(network, env, alg, allocator))
    _, V, = block_eigsolve(Q, st.V, truncspace(domain(st.V)[1]), BlockKrylovSolver())
    VᴴQ = V' * Q
    return merge(metrics, (; truncation_error = norm(Q - V * VᴴQ) / norm(VᴴQ)))
end

