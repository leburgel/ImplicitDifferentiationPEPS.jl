using Test
using Random
using LinearAlgebra
using KrylovKit
using TensorKit
using MatrixAlgebraKit
using MatrixAlgebraKit: svd_trunc_pullback!, eigh_trunc_pullback!
using ImplicitDifferentiationPEPS
using ImplicitDifferentiationPEPS: svd_trunc_linsolve_pullback, eigh_trunc_linsolve_pullback

# the GMRES-based truncated pullbacks have to agree with MatrixAlgebraKit's truncated pullbacks,
# which solve the same Sylvester equation with a Smith iteration

Random.seed!(1234)
const solver_alg = GMRES(; tol = 1.0e-13, krylovdim = 60, maxiter = 50)
const rtol = 1.0e-10
const kwargs = (; degeneracy_atol = 1.0e-13, gauge_atol = 1.0e-8, solver_alg)

function svd_pullback(t, USVᴴ, ΔUSVᴴ)
    A, B = svd_trunc_linsolve_pullback(t, USVᴴ, ΔUSVᴴ; kwargs...)
    return A * B'
end
eigh_pullback(t, DV, ΔDV) = eigh_trunc_linsolve_pullback(t, DV, ΔDV; kwargs...)
# MatrixAlgebraKit's pullbacks of tensors take zero cotangents rather than `nothing`
zeros_for_nothing(Δ, F) = map((x, y) -> isnothing(x) ? zero(y) : x, Δ, F)

# a matrix whose `p` largest singular values are separated from the rest by a gap
function gapped_matrix(T, m, n, p)
    U = Matrix(qr(randn(T, m, m)).Q)
    V = Matrix(qr(randn(T, n, n)).Q)
    k = min(m, n)
    s = [sort(1 .+ rand(p); rev = true); sort(0.5 .* rand(k - p); rev = true)]
    return U[:, 1:k] * Diagonal(s) * V[:, 1:k]'
end

# remove the gauge-dependent (imaginary diagonal) part of the cotangents
function gauge_invariant(U, Vᴴ, ΔU, ΔVᴴ)
    isnothing(ΔU) || (ΔU = ΔU - U * Diagonal(im .* imag.(diag(U' * ΔU))))
    isnothing(ΔVᴴ) || (ΔVᴴ = ΔVᴴ - Diagonal(-im .* imag.(diag(Vᴴ * ΔVᴴ'))) * Vᴴ)
    return ΔU, ΔVᴴ
end

@testset "svd_trunc_linsolve_pullback ($T, $m×$n, p = $p)" for T in (Float64, ComplexF64),
        (m, n, p) in ((30, 30, 8), (25, 40, 6), (40, 25, 6))

    A = TensorMap(gapped_matrix(T, m, n, p), ℂ^m ← ℂ^n)
    U, S, Vᴴ = svd_trunc(A; trunc = truncrank(p))
    ΔUm, ΔVᴴm = gauge_invariant(block(U, Trivial()), block(Vᴴ, Trivial()), randn(T, m, p), randn(T, p, n))
    ΔU, ΔVᴴ = TensorMap(T.(ΔUm), space(U)), TensorMap(T.(ΔVᴴm), space(Vᴴ))
    ΔS = DiagonalTensorMap(randn(real(T), p), domain(S, 1))
    for ΔUSVᴴ in ((ΔU, ΔS, ΔVᴴ), (ΔU, nothing, nothing), (nothing, nothing, ΔVᴴ), (nothing, ΔS, nothing))
        ref = svd_trunc_pullback!(zero(A), A, (U, S, Vᴴ), zeros_for_nothing(ΔUSVᴴ, (U, S, Vᴴ)))
        @test svd_pullback(A, (U, S, Vᴴ), ΔUSVᴴ) ≈ ref rtol = rtol
    end
end

@testset "eigh_trunc_linsolve_pullback ($T, n = $n, p = $p)" for T in (Float64, ComplexF64),
        (n, p) in ((30, 8), (50, 12))

    # kept by magnitude, with negative eigenvalues on both sides of the cut
    Q = Matrix(qr(randn(T, n, n)).Q)
    d = [(1 .+ rand(p)) .* rand((-1, 1), p); 0.5 .* rand(n - p) .* rand((-1, 1), n - p)]
    A = TensorMap(Matrix(Hermitian(Q * Diagonal(d) * Q')), ℂ^n ← ℂ^n)
    D, V = eigh_trunc(A; trunc = truncrank(p; by = abs))
    Vm = block(V, Trivial())
    ΔVm = randn(T, n, p)
    ΔV = TensorMap(T.(ΔVm - Vm * Diagonal(im .* imag.(diag(Vm' * ΔVm)))), space(V))
    ΔD = DiagonalTensorMap(randn(real(T), p), domain(D, 1))
    for ΔDV in ((ΔD, ΔV), (nothing, ΔV), (ΔD, nothing))
        ref = eigh_trunc_pullback!(zero(A), A, (D, V), zeros_for_nothing(ΔDV, (D, V)))
        @test eigh_pullback(A, (D, V), ΔDV) ≈ ref rtol = rtol
    end
end

@testset "blockwise on symmetric tensors" begin
    V = U1Space(0 => 6, 1 => 5, -1 => 5)
    W = U1Space(0 => 3, 1 => 2, -1 => 2)

    t = randn(ComplexF64, V ← V)
    U, S, Vᴴ = svd_trunc(t; trunc = truncspace(W))
    ΔU, ΔVᴴ = randn(ComplexF64, space(U)), randn(ComplexF64, space(Vᴴ))
    for c in blocksectors(U) # gauge-invariant cotangents
        ΔUc, ΔVᴴc = gauge_invariant(block(U, c), block(Vᴴ, c), block(ΔU, c), block(ΔVᴴ, c))
        block(ΔU, c) .= ΔUc
        block(ΔVᴴ, c) .= ΔVᴴc
    end
    ΔUSVᴴ = (ΔU, zero(S), ΔVᴴ)
    ref = svd_trunc_pullback!(zero(t), t, (U, S, Vᴴ), ΔUSVᴴ)
    @test svd_pullback(t, (U, S, Vᴴ), ΔUSVᴴ) ≈ ref rtol = rtol

    h = randn(ComplexF64, V ← V)
    h = (h + h') / 2
    D, Ṽ = eigh_trunc(h; trunc = truncspace(W))
    ΔṼ = randn(ComplexF64, space(Ṽ))
    for c in blocksectors(Ṽ)
        b = block(Ṽ, c)
        block(ΔṼ, c) .-= b * Diagonal(im .* imag.(diag(b' * block(ΔṼ, c))))
    end
    ΔDV = (zero(D), ΔṼ)
    ref = eigh_trunc_pullback!(zero(h), h, (D, Ṽ), ΔDV)
    @test eigh_pullback(h, (D, Ṽ), ΔDV) ≈ ref rtol = rtol
end
