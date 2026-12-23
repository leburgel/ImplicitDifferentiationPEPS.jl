#
# CTMRG preconditioners for the implicit gradient
#
# The projector equations are power iterations for the kept singular (half-infinite) or eigen (C4v)
# vectors, so their block D in the linear problem is nearly singular when the spectrum is nearly
# degenerate at the truncation. Every characteristic equation reads variable minus contraction, so
# the Jacobian's spectrum sits around 1 except for these slow modes. With the preconditioner the
# projector equations are recombined with M = D⁻¹, which leaves the solution and the gradient
# unchanged and moves the isometry block to 1, on the same side of 0 as the rest of the spectrum
# (−D⁻¹ costs GMRES 27–61% more steps). `CTMRGDeflation` inverts D exactly on the discarded
# vectors closest to the cut, which the decomposition of the rule's root step gives
# (`discarded_pairs.jl`), and is the identity on the rest.

"""
    abstract type ImplicitPreconditioner

Supertype of the preconditioners of the linear solve of [`ExperimentalImplicitGradient`](@ref)
(keyword `preconditioner`), which recombine the characteristic equations with an approximate inverse
of their slow block. This conditions the linear problem without changing the gradient.

See [`CTMRGDeflation`](@ref) and [`BoundaryMPSDeflation`](@ref).
"""
abstract type ImplicitPreconditioner end

const PRECONDITIONER_SYMBOLS = IdDict{Symbol, Type{<:ImplicitPreconditioner}}()

"""
$(TYPEDEF)

Approximate inverse of the isometry block of the CTMRG characteristic equations, for `C4vCTMRG`
and for `SimultaneousCTMRG` with a `HalfInfiniteProjector`: exact on up to `maxdeflation` discarded singular
vectors (eigenvectors for C4v) whose largest ratio to a kept singular value (eigenvalue, signed)
exceeds `ratio`, and the plain equations on the rest of the complement. The discarded vectors come
from the decomposition of the rule's extra CTMRG step, so this needs a dense SVD or eigh or the
block-Krylov projectors. Defaults (`nothing`) are `ratio = 0.3`,
`maxdeflation = 64` for half-infinite environments and `ratio = 0.7`, `maxdeflation = 32` for C4v.

Selected with `preconditioner = :CTMRGDeflation`, or with
`preconditioner = (; alg = :CTMRGDeflation, ratio, maxdeflation)`.

## Fields

$(TYPEDFIELDS)

## Constructors

    CTMRGDeflation(; ratio = nothing, maxdeflation = nothing)
"""
struct CTMRGDeflation <: ImplicitPreconditioner
    ratio::Union{Nothing, Float64}
    maxdeflation::Union{Nothing, Int}
    function CTMRGDeflation(ratio, maxdeflation)
        isnothing(maxdeflation) || maxdeflation ≥ 0 ||
            throw(ArgumentError("maxdeflation must be non-negative"))
        return new(ratio, maxdeflation)
    end
end
function CTMRGDeflation(; ratio = nothing, maxdeflation = nothing)
    return CTMRGDeflation(
        isnothing(ratio) ? nothing : Float64(ratio), isnothing(maxdeflation) ? nothing : Int(maxdeflation)
    )
end
# the defaults for half-infinite environments and for the C4v enlarged corner
_resolve_preconditioner(b, alg) = b
_resolve_preconditioner(b::CTMRGDeflation, ::SimultaneousCTMRG) =
    CTMRGDeflation(something(b.ratio, 0.3), something(b.maxdeflation, 64))
_resolve_preconditioner(b::CTMRGDeflation, ::C4vCTMRG) =
    CTMRGDeflation(something(b.ratio, 0.7), something(b.maxdeflation, 32))
# the discarded directions inverted exactly: those whose largest ratio to a kept value,
# maxᵢ xⱼ/xᵢ, exceeds `ratio`, at most `maxdeflation` of the largest ratios
_deflated(ratios, ratio, maxdeflation) = first(filter(j -> ratios[j] > ratio, sortperm(ratios; rev = true)), maxdeflation)
PRECONDITIONER_SYMBOLS[:CTMRGDeflation] = CTMRGDeflation

_select_preconditioner(::Nothing) = nothing
_select_preconditioner(preconditioner::ImplicitPreconditioner) = preconditioner
_select_preconditioner(preconditioner::Symbol) = _select_preconditioner((; alg = preconditioner))
function _select_preconditioner(preconditioner::NamedTuple)
    alg = get(preconditioner, :alg, nothing)
    haskey(PRECONDITIONER_SYMBOLS, alg) ||
        throw(ArgumentError("unknown preconditioner: $alg"))
    return PRECONDITIONER_SYMBOLS[alg](; Base.structdiff(preconditioner, (; alg = nothing))...)
end

# the block of `t` in sector `c`, or an empty matrix of the given size if `t` has none
_block_or_empty(t, c, m, n) = c in blocksectors(t) ? block(t, c) : zeros(scalartype(t), m, n)

# the deflated pairs of one sector: of the discarded values `vals` (vectors `vecs` as columns), those
# selected by `_deflated`
function _deflated_pairs(preconditioner::CTMRGDeflation, kept, vals, vecs...)
    sel = isempty(kept) ? Int[] : _deflated(map(x -> maximum(x ./ kept), vals), preconditioner.ratio, preconditioner.maxdeflation)
    return (vals[sel], map(v -> v[:, sel], vecs)...)
end

# the root step's deflated pairs, an error if its decomposition does not give them
function _check_deflated_pairs(pairs, alg)
    isnothing(pairs) && throw(
        ArgumentError("`CTMRGDeflation` needs the discarded pairs of a dense SVD or eigh or of the block-Krylov projectors, which $(nameof(typeof(alg.projector_alg))) does not give")
    )
    return pairs
end

## Half-infinite environments
#
# In the SVD H = Σ σₙ aₙ bₙᴴ of the half-infinite environment, the isometry block acts on
# δu = Σ x_ji a_j e_iᵀ, δv = Σ y_ij e_i b_jᴴ (j discarded, i kept) as (x, y) ↦ (x − r ȳ, y − r x̄),
# r = σ_j/σ_i, with inverse x = (p + r q̄)/(1 − r²), y = (q + r p̄)/(1 − r²), and as the identity on
# the kept components. `pairs` holds per bond and sector the kept σ in the order of U's columns and the
# deflated (σd, Ad, Bd).

function _isometry_block_inverse(
        preconditioner::CTMRGDeflation, alg::SimultaneousCTMRG{<:HalfInfiniteProjector}, pairs, U, V
    )
    data = map(_check_deflated_pairs(pairs, alg), U, V) do p, Ui, Vi
        return Dict(c => p[c] for c in blocksectors(Ui))
    end
    return z -> _apply_halfinfinite_block_inverse(preconditioner, data, z)
end

# M = D⁻¹
function _apply_halfinfinite_block_inverse(preconditioner, data, z)
    C, E, u, s, v = z
    u′ = similar(u)
    v′ = similar(v)
    for i in eachindex(u)
        u′[i] = zerovector(u[i])
        v′[i] = zerovector(v[i])
        for (c, b) in blocks(u[i])
            du, dv = _halfinfinite_block_inverse(preconditioner, data[i][c], b, block(v[i], c))
            copy!(block(u′[i], c), du)
            copy!(block(v′[i], c), dv)
        end
    end
    return (C, E, u′, s, v′)
end

# exactly on the deflated pairs, the identity on the rest
function _halfinfinite_block_inverse(::CTMRGDeflation, d, pu, pv)
    Ad, Bd = d.Ad, d.Bd
    r = d.σd ./ transpose(d.σ)
    P = Ad' * pu
    Q = transpose(pv * Bd)
    X = (P .+ r .* conj.(Q)) ./ (1 .- r .^ 2)
    Y = (Q .+ r .* conj.(P)) ./ (1 .- r .^ 2)
    return Ad * X .+ (pu .- Ad * P), transpose(Y) * Bd' .+ (pv .- transpose(Q) * Bd')
end

## C4v enlarged corner
#
# The C4v projector equation F3 = u − P⊥ Q U C⁻¹/λ_C, Q the enlarged corner, has the block
# x ↦ x − K x D on the complement of U, K = P⊥ Q P⊥ and D = C⁻¹/λ_C, and the identity along U. At
# the root D = (Uᴴ Q U)⁻¹, diagonal with the kept eigenvalues λ_i of Q in the order of U's columns,
# so in the discarded eigenvectors of Q (eigenvalues λ_j) it acts as x_ji ↦ (1 − λ_j/λ_i) x_ji, as
# for the half-infinite environment with σ_j/σ_i. `pairs` holds per sector λk = λ_i and the deflated (λd, Wd).

function _isometry_block_inverse(preconditioner::CTMRGDeflation, alg::C4vCTMRG, pairs, U)
    pairs = _check_deflated_pairs(pairs, alg)
    data = Dict(c => merge(pairs[c], (; Ub = Matrix(Ub))) for (c, Ub) in blocks(U))
    return z -> _apply_c4v_block_inverse(preconditioner, data, z)
end

# M = D⁻¹
function _apply_c4v_block_inverse(preconditioner, data, z)
    C, E, u = z
    u′ = zerovector(u)
    for (c, d) in data
        ũ = _block_or_empty(u, c, 0, length(d.λk))
        isempty(ũ) && continue
        copy!(block(u′, c), _c4v_block_inverse(preconditioner, d, ũ))
    end
    return (C, E, u′)
end

# exactly on the deflated eigenvectors Wd, the identity on the rest
function _c4v_block_inverse(::CTMRGDeflation, d, t)
    p = t .- d.Ub * (d.Ub' * t)
    Wdp = d.Wd' * p
    Yd = d.Wd * (Wdp ./ (1 .- d.λd ./ transpose(d.λk)))
    return Yd .+ (p .- d.Wd * Wdp) .+ d.Ub * (d.Ub' * t)
end

## Recombined characteristic equations
#
# the rules apply M to the cotangent before the VJPs of F, which right-preconditions the linear problem

# the characteristic equations are used as they are without a preconditioner
_equation_recombination(::Nothing, alg, args...) = identity
_equation_recombination(preconditioner::ImplicitPreconditioner, alg, args...) =
    _isometry_block_inverse(preconditioner, alg, args...)
