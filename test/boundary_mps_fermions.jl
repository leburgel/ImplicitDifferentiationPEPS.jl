"""
Testing the boundary MPS contraction and its gradients for fermions, on the 2×2 Fermi-Hubbard
model, and the network value and implicit gradient of the fermionic dimer partition function.
"""

using Test
using Random
using LinearAlgebra
using MPSKit
using MPSKitModels
using PEPSKit
using TensorKit
using Zygote
using KrylovKit
using ImplicitDifferentiationPEPS

using MPSKit: add_physical_charge
using ImplicitDifferentiationPEPS: constant_site
using PEPSKit: hook_pullback, peps_normalize, cost_function, real_inner, unitcell

const IDPE = ImplicitDifferentiationPEPS

include(joinpath(@__DIR__, "models.jl"))

sd = 42039482049
cell = (2, 2)

boundary_tol = 1.0e-11
gradient_tol = 1.0e-10
vjp_tol = 1.0e-10
rule_tol = 1.0e-6
fd_tol = 1.0e-3
ctmrg_tol = 5.0e-3 # boundary MPS and CTMRG at the same environment space differ by a truncation error

solver_alg = GMRES(; tol = gradient_tol, maxiter = 30, krylovdim = 50, verbosity = 1)
reldiff(a, b) = norm(a - b) / norm(b)
randlike(x::AbstractTensorMap) = randn(scalartype(x), space(x))
randlike(x::Union{Tuple, AbstractArray}) = map(randlike, x)

S = fℤ₂ ⊠ U1Irrep
H = add_physical_charge(
    hubbard_model(ComplexF64, U1Irrep, Trivial, InfiniteSquare(cell...); t = 1.0, U = 8.0),
    fill(S((1, 1)), cell...),
)
V = Vect[S]((0, 0) => 2, (1, 1) => 1, (1, -1) => 1)
Venv = Vect[S]((0, 0) => 4, (1, -1) => 2, (1, 1) => 2, (0, 2) => 1, (0, -2) => 1)

Random.seed!(sd)
peps = peps_normalize(InfinitePEPS(randn, ComplexF64, physicalspace(H), fill(V, cell)))
network = InfiniteSquareNetwork(peps)

alg = BoundaryMPS(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
env, info = leading_boundary(initial_boundary_mps_environment(peps, Venv), peps, alg)
ALt, ARt, Ct, GLt, GRt, ALb, ARb, Cb, GLb, GRb, GL, GR = IDPE._unpack(env)
iso(AL, AR) = IDPE._isometry_variables(AL, AR)
x = (iso(ALt, ARt)..., Ct, GLt, GRt, iso(ALb, ARb)..., Cb, GLb, GRb, GL, GR)

@testset "Fermionic boundary MPS: fixed point" begin
    @test info.converged
    F = IDPE.generate_full_boundary_mps_characteristic_equation(env; getsite = constant_site)
    @test maximum(Fi -> maximum(norm, Fi), F(network, x...)) < 1.0e-6
    ctm, = leading_boundary(CTMRGEnv(randn, ComplexF64, peps, Venv), peps; tol = boundary_tol, maxiter = 1000)
    @test abs(cost_function(peps, env, H) - cost_function(peps, ctm, H)) / abs(cost_function(peps, ctm, H)) < ctmrg_tol
end

@testset "Fermionic boundary MPS: hand-written VJPs" begin
    F = IDPE.generate_full_boundary_mps_characteristic_equation(env; getsite = constant_site)
    FS, F_pullback = Zygote.pullback((y...) -> F(network, y...), x...)
    hand = IDPE.FullBoundaryMPSEnvVJP(network, env)
    F_state = IDPE.generate_full_boundary_mps_characteristic_equation(env)
    _, S_pullback = Zygote.pullback(ψ -> F_state(InfiniteSquareNetwork(ψ), x...), peps)
    for _ in 1:2
        ΔF = randlike(FS)
        @test maximum(map(reldiff, hand(ΔF), F_pullback(ΔF))) < vjp_tol
        ad = only(S_pullback(ΔF))
        ad = ad isa InfinitePEPS ? unitcell(ad) : ad.A
        @test reldiff(unitcell(IDPE.state_vjp(hand, ΔF)), ad) < vjp_tol
    end
end

@testset "Fermionic boundary MPS: gradients" begin
    function gradient(gradient_alg)
        return only(
            Zygote.gradient(peps) do ψ
                env′, = hook_pullback(leading_boundary, env, ψ, alg; alg_rrule = gradient_alg)
                return cost_function(ψ, env′, H)
            end
        )
    end
    g_ref = gradient(ExperimentalImplicitGradient(; solver_alg))

    # the directional derivative against a central finite difference, warm-started from `env`
    Random.seed!(sd + 1)
    dir = InfinitePEPS(randn, ComplexF64, physicalspace(H), fill(V, cell))
    dir = dir / norm(dir)
    energy(ψ) = cost_function(ψ, first(leading_boundary(env, ψ, alg)), H)
    ε = 1.0e-4
    fd = (energy(peps + ε * dir) - energy(peps - ε * dir)) / (2ε)
    @test abs(real_inner(peps, g_ref, dir) - fd) / abs(fd) < fd_tol

    dense = (; alg = :BoundaryMPSDeflation, dense = true)
    for gradient_alg in (
            ExperimentalImplicitGradient(; solver_alg, preconditioner = :BoundaryMPSDeflation),
            ExperimentalImplicitGradient(; solver_alg, preconditioner = dense),
            SplitImplicitGradient(; solver_alg),
            NestedImplicitGradient(; solver_alg),
            FixedPointGradient(; solver_alg),
        )
        @test reldiff(gradient(gradient_alg), g_ref) < rule_tol
    end
end

# the fermionic dimer model, whose bottom boundary MPS must be computed on the planar rotation of
# the network (see `bottom_network`) for the correct network value
@testset "Fermionic partition function: dimer model" begin
    Z = fermionic_dimer()
    n = InfiniteSquareNetwork(Z)
    χd = Vect[FermionParity](0 => 8, 1 => 8)
    alg_d = BoundaryMPS(; tol = 1.0e-9, maxiter = 2000, verbosity = 1)
    env_d, info_d = leading_boundary(initial_boundary_mps_environment(Z, χd), Z, alg_d)
    @test info_d.converged
    λ = network_value(n, env_d)
    # the leading eigenvalue of the column transfer matrix, from the top boundary MPS alone
    λ_top = MPSKit.leading_eigenvalue(IDPE.multiline_mps(env_d.ALt, env_d.Ct), IDPE.network_mpo(n))
    @test abs(imag(λ)) / abs(λ) < 1.0e-8
    @test log(abs(λ)) / 2 ≈ log(abs(λ_top)) / 2 atol = 1.0e-6
    @test log(abs(λ)) / 2 ≈ 0.915965594177219 / π rtol = 1.0e-3
end

@testset "Fermionic boundary MPS: block-Krylov pairs" begin
    krylov = BoundaryMPSDeflation(; solver = BlockKrylovSolver(; maxiter = 6, tol = 1.0e-12))
    dense = BoundaryMPSDeflation(; dense = true)
    for (e, n) in ((IDPE._top(env), network), (IDPE._bottom(env), IDPE.bottom_network(network)))
        for (a, b) in zip(IDPE._boundary_mps_pairs(e, n, krylov), IDPE._boundary_mps_pairs(e, n, dense))
            @test keys(a.blocks) == keys(b.blocks)
            for c in keys(b.blocks)
                @test a.blocks[c].r ≈ b.blocks[c].r rtol = 1.0e-8
            end
        end
    end
end
