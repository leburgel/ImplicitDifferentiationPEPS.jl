#
## Truncated SVD and eigh pullbacks that solve their Sylvester equation with a Krylov solver
#

# MatrixAlgebraKit's `svd_trunc_pullback!` and `eigh_trunc_pullback!` solve the Sylvester equation
# for the contribution of the orthogonal complement of the kept vectors with a (dense) Smith
# iteration. The pullbacks below solve the same equation, right-preconditioned with the inverse of
# the kept singular values or eigenvalues, with `KrylovKit.linsolve`, applying the decomposed map
# and projecting out the kept vectors, without a basis of the complement. The map is a tensor or,
# for the block-Krylov SVD, a lazy half- or full-infinite environment (`SparseCTMRG`). The
# cotangents are checked and prepared by MatrixAlgebraKit, as in its own truncated pullbacks.

using MatrixAlgebraKit: check_and_prepare_svd_cotangents, check_and_prepare_eigh_cotangents, iszerotangent
using PEPSKit: SVDAdjoint, EighAdjoint, _get_pullback_gauge_tol

"""
$(TYPEDEF)

Truncated SVD reverse-rule algorithm, like PEPSKit's `TruncPullback` (MatrixAlgebraKit's
`svd_trunc_pullback!`), but solving the Sylvester equation on the orthogonal complement of the
kept singular vectors with `KrylovKit.linsolve`, right-preconditioned by the inverse kept
singular values.

## Fields

$(TYPEDFIELDS)

## Constructors

    LinsolveSVDPullback(; degeneracy_atol, verbosity = 0, solver_alg = GMRES())

Use it as the `rrule_alg` of an `SVDAdjoint`, e.g.
`SVDAdjoint(; rrule_alg = LinsolveSVDPullback(; solver_alg = GMRES(; tol = 1e-10)))`.
"""
@kwdef struct LinsolveSVDPullback{S <: KrylovKit.LinearSolver}
    "absolute tolerance for identifying degenerate singular values"
    degeneracy_atol::Float64 = PEPSKit.Defaults.rrule_degeneracy_atol
    "suppresses gauge-dependency warnings if `≤ 0`, prints them if `1` and always prints the gauge dependency if `≥ 2`"
    verbosity::Int = 0
    "linear solver for the Sylvester equation"
    solver_alg::S = GMRES()
end

"""
$(TYPEDEF)

Truncated eigh reverse-rule algorithm, like PEPSKit's `TruncPullback` (MatrixAlgebraKit's
`eigh_trunc_pullback!`), but solving the Sylvester equation on the orthogonal complement of the
kept eigenvectors with `KrylovKit.linsolve`, right-preconditioned by the inverse kept
eigenvalues.

## Fields

$(TYPEDFIELDS)

## Constructors

    LinsolveEighPullback(; degeneracy_atol, verbosity = 0, solver_alg = GMRES())

Use it as the `rrule_alg` of an `EighAdjoint`, e.g.
`EighAdjoint(; rrule_alg = LinsolveEighPullback(; solver_alg = GMRES(; tol = 1e-10)))`.
"""
@kwdef struct LinsolveEighPullback{S <: KrylovKit.LinearSolver}
    "absolute tolerance for identifying degenerate eigenvalues"
    degeneracy_atol::Float64 = PEPSKit.Defaults.rrule_degeneracy_atol
    "suppresses gauge-dependency warnings if `≤ 0`, prints them if `1` and always prints the gauge dependency if `≥ 2`"
    verbosity::Int = 0
    "linear solver for the Sylvester equation"
    solver_alg::S = GMRES()
end

#
## rrules
#

_iszero(x) = isnothing(x) || x isa AbstractZero

for f in (:svd_trunc!, :svd_trunc_no_error!)
    f_oop = f === :svd_trunc! ? :svd_trunc : :svd_trunc_no_error
    @eval function ChainRulesCore.rrule(
            ::typeof($f), t::AbstractTensorMap, alg::SVDAdjoint{F, R}
        ) where {F, R <: LinsolveSVDPullback}
        res = $f_oop(t, alg)
        U, S, Vᴴ = res
        function svd_trunc_pullback(Δ′)
            _iszero(Δ′) && return NoTangent(), ZeroTangent(), NoTangent()
            ΔUSVᴴ = map(unthunk, Tuple(unthunk(Δ′))[1:3])
            all(_iszero, ΔUSVᴴ) && return NoTangent(), ZeroTangent(), NoTangent()
            gauge_atol = _get_pullback_gauge_tol(map(x -> isnothing(x) ? ZeroTangent() : x, ΔUSVᴴ), alg.rrule_alg.verbosity)
            A, B = svd_trunc_linsolve_pullback(
                t, (U, S, Vᴴ), ΔUSVᴴ; alg.rrule_alg.degeneracy_atol, gauge_atol, alg.rrule_alg.solver_alg
            )
            return NoTangent(), A * B', NoTangent()
        end
        return res, svd_trunc_pullback
    end
end

function ChainRulesCore.rrule(
        ::typeof(eigh_trunc!), t::AbstractTensorMap, alg::EighAdjoint{F, R}
    ) where {F, R <: LinsolveEighPullback}
    res = eigh_trunc(t, alg)
    D, V = res
    function eigh_trunc_pullback(Δ′)
        _iszero(Δ′) && return NoTangent(), ZeroTangent(), NoTangent()
        ΔDV = map(unthunk, Tuple(unthunk(Δ′))[1:2])
        all(_iszero, ΔDV) && return NoTangent(), ZeroTangent(), NoTangent()
        Δt = eigh_trunc_linsolve_pullback(
            t, (D, V), ΔDV; alg.rrule_alg.degeneracy_atol,
            gauge_atol = _get_pullback_gauge_tol(ΔDV, alg.rrule_alg.verbosity), alg.rrule_alg.solver_alg,
        )
        return NoTangent(), Δt, NoTangent()
    end
    return res, eigh_trunc_pullback
end

#
## Pullbacks
#

# the sector-`c` block of `M Z` (`adjoint`: `Mᴴ Z`) for the columns `Z` of that sector
_block_apply(t::AbstractTensorMap, c, Z::AbstractMatrix, adjoint::Bool, ref) =
    adjoint ? block(t, c)' * Z : block(t, c) * Z

_check_sylvester(info, name) = info.converged == 0 &&
    @warn "$name: Sylvester `linsolve` did not converge (normres = $(info.normres), $(info.numops) operator applications)"

"""
    svd_trunc_linsolve_pullback(m, (U, S, Vᴴ), (ΔU, ΔS, ΔVᴴ); degeneracy_atol, gauge_atol, solver_alg) -> A, B

The truncated-SVD pullback of the map `m`, a tensor or a lazy one, as `ΔM = A Bᴴ`, sector by sector: MatrixAlgebraKit's cotangent
preparation, and for the part outside the kept vectors the Sylvester equation of `LinsolveSVDPullback`,
`P_U M Y S⁻¹ − X = −ΔU₊ S⁻¹`, `P_V Mᴴ X S⁻¹ − Y = −ΔV₊ S⁻¹` (`P_U`, `P_V` the projectors on the complements of
`U`, `V`), solved by `linsolve` with `solver_alg` with `M` applied through `m`. `S` is not normalized here (‖M‖
needs `M`), so the equation is solved for `M / ‖S‖`, and `degeneracy_atol` taken relative to `‖S‖`, as for the
normalized half-infinite environment of the dense projectors.
"""
function svd_trunc_linsolve_pullback(m, USVᴴ, ΔUSVᴴ; degeneracy_atol, gauge_atol, solver_alg)
    (U, S, Vᴴ), (ΔU, ΔS, ΔVᴴ) = USVᴴ, ΔUSVᴴ
    nS = norm(S)
    V = copy!(similar(Vᴴ'), Vᴴ')
    X, Y = zerovector!(similar(U)), zerovector!(similar(V))
    for c in blocksectors(S)
        Uc, Vᴴc, s = block(U, c), block(Vᴴ, c), block(S, c).diag
        Vc = Vᴴc'
        ΔUc = _iszero(ΔU) ? nothing : block(ΔU, c)
        ΔVᴴc = _iszero(ΔVᴴ) ? nothing : block(ΔVᴴ, c)
        ΔSc = _iszero(ΔS) ? nothing : block(ΔS, c)
        hK, aK, ΔU₊, ΔV₊ᴴ, = check_and_prepare_svd_cotangents(
            Uc, s, Vᴴc, ΔUc, ΔSc, ΔVᴴc, length(s); degeneracy_atol = degeneracy_atol * nS, gauge_atol
        )
        mul!(block(X, c), Uc, hK .+ aK)
        isnothing(ΔU₊) && isnothing(ΔV₊ᴴ) && continue
        sinv = transpose(nS ./ s) # of the normalized map M / ‖S‖
        PU(Z) = Z .- Uc * (Uc' * Z)
        PV(Z) = Z .- Vc * (Vc' * Z)
        f((x, y)) = (
            PU(_block_apply(m, c, y, false, U)) .* (sinv ./ nS) .- x,
            PV(_block_apply(m, c, x, true, U)) .* (sinv ./ nS) .- y,
        )
        X₀ = isnothing(ΔU₊) ? zero(Uc) : ΔU₊ .* sinv
        Y₀ = isnothing(ΔV₊ᴴ) ? zero(Vc) : copy(ΔV₊ᴴ') .* sinv
        b = (.-X₀, .-Y₀)
        (Xs, Ys), info = linsolve(f, b, zerovector(b), solver_alg)
        _check_sylvester(info, "svd_trunc_linsolve_pullback")
        # the solution of the normalized map, for M itself
        block(X, c) .+= Xs ./ nS
        copyto!(block(Y, c), Ys ./ nS)
    end
    return catdomain(X, U), catdomain(V, Y)
end

"""
    eigh_trunc_linsolve_pullback(Q, (D, V), (ΔD, ΔV); degeneracy_atol, gauge_atol, solver_alg) -> ΔQ

The truncated-eigh pullback of the Hermitian `Q`, sector by sector: MatrixAlgebraKit's cotangent preparation,
and for the part outside the kept vectors the Sylvester equation of `LinsolveEighPullback`,
`P Q P X D⁻¹ − X = −ΔV₊ D⁻¹` (`P` the projector on the complement of `V`), solved by `linsolve` with
`solver_alg`, without a basis of the complement.
"""
function eigh_trunc_linsolve_pullback(Q, DV, ΔDV; degeneracy_atol, gauge_atol, solver_alg)
    (D, V), (ΔD, ΔV) = DV, ΔDV
    ΔQ = zerovector!(similar(Q))
    for c in blocksectors(D)
        Qc, Vc, d = block(Q, c), block(V, c), block(D, c).diag
        ΔDc = _iszero(ΔD) ? nothing : block(ΔD, c)
        ΔVc = _iszero(ΔV) ? nothing : block(ΔV, c)
        VᴴΔAV, ΔV₊, = check_and_prepare_eigh_cotangents(d, Vc, ΔDc, ΔVc; degeneracy_atol, gauge_atol)
        Z = Vc * VᴴΔAV
        if !iszerotangent(ΔV₊)
            dinv = transpose(MatrixAlgebraKit.inv_safe.(d, degeneracy_atol))
            P(x) = x .- Vc * (Vc' * x)
            f(x) = P(Qc * P(x)) .* dinv .- x
            b = .-(ΔV₊ .* dinv)
            Xs, info = linsolve(f, b, zero(b), solver_alg)
            _check_sylvester(info, "eigh_trunc_linsolve_pullback")
            Z .+= Xs
        end
        # the Hermitian part of Z Vᴴ
        b = block(ΔQ, c)
        mul!(b, Z, Vc', 1 // 2, 1)
        mul!(b, Vc, Z', 1 // 2, 1)
    end
    return ΔQ
end
