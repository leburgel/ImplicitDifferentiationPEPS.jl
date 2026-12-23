"""
Testing the hand-written VJPs of the boundary MPS characteristic equations against AD, for PEPS and
partition functions, and the implicit gradients against the fixed-point and split rules.
"""

using Test
using Random
using LinearAlgebra
using MPSKit
using PEPSKit
using TensorKit
using Zygote
using KrylovKit
using ImplicitDifferentiationPEPS

using ImplicitDifferentiationPEPS: constant_site
using PEPSKit: hook_pullback, peps_normalize, cost_function, unitcell

const IDPE = ImplicitDifferentiationPEPS

include(joinpath(@__DIR__, "models.jl"))

sd = 20261015

boundary_tol = 1.0e-12
gradient_tol = 1.0e-12
vjp_tol = 1.0e-10
comp_tol = 1.0e-8

D = 2
χ = 6

solver_alg = GMRES(; tol = gradient_tol, maxiter = 30, krylovdim = 50, verbosity = 1)

# random cotangents with the spaces of the equations' outputs
randlike(x::AbstractTensorMap) = randn(scalartype(x), space(x))
randlike(x::Union{Tuple, AbstractArray}) = map(randlike, x)
reldiff(a, b) = norm(a - b) / norm(b)
vjpdiff(a, b) = maximum(map((x, y) -> norm(x - y) / max(norm(y), eps()), a, b))

# the environment part of the VJP of the centre tensor equations alone, against the full VJP
function environment_cotangent_diff(hand, FS, gidx)
    ΔF = ntuple(i -> i in gidx ? map(zerovector, FS[i]) : randlike(FS[i]), length(FS))
    full = hand(ΔF)
    return vjpdiff(IDPE.environment_cotangents(hand, ΔF), map(i -> full[i], gidx))
end

Random.seed!(sd)
peps = peps_normalize(InfinitePEPS(randn, ComplexF64, ℂ^2, ℂ^D))
psym = symmetrize!(deepcopy(peps), RotateReflect())

## Symmetric boundary MPS
# -----------------------

alg_sym = SymmetricBoundaryMPS(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
env_sym, = leading_boundary(C4vBoundaryMPSEnv(randn, ComplexF64, psym, ℂ^χ), psym, alg_sym)
H_sym = heisenberg_XYZ_c4v(InfiniteSquare(); Jx = -1.0, Jy = 1.0, Jz = -1.0)

@testset "Symmetric boundary MPS: hand-written environment VJP" begin
    network = InfiniteSquareNetwork(psym)
    mats = IDPE._c4v_matrices(env_sym)
    AL, AR, C, GL, GR = mats
    F = IDPE.generate_boundary_mps_characteristic_equation(mats; getsite = constant_site)
    x = (map(zerovector, AL), map(A -> zerovector(IDPE.repartition_right(A)), AR), C, GL, GR)
    FS, F_pullback = Zygote.pullback((x...) -> F(network, x...), x...)
    @test maximum(F -> maximum(norm, F), FS) < 1.0e-8
    hand = IDPE.BoundaryMPSEnvVJP(network, mats)
    for _ in 1:3
        ΔF = randlike(FS)
        @test vjpdiff(hand(ΔF), F_pullback(ΔF)) < vjp_tol
    end
    @test environment_cotangent_diff(hand, FS, (4, 5)) < vjp_tol
end

@testset "Symmetric boundary MPS: gradients" begin
    function gradient(gradient_alg)
        return only(
            Zygote.gradient(psym) do ψ
                env′, = hook_pullback(leading_boundary, env_sym, ψ, alg_sym; alg_rrule = gradient_alg)
                return cost_function(ψ, env′, H_sym)
            end
        )
    end
    g_ref = gradient(ExperimentalImplicitGradient(; solver_alg))
    g_fp = gradient(FixedPointGradient(; solver_alg))
    @test reldiff(g_fp, g_ref) < 1.0e-6
    for preconditioner in (:BoundaryMPSDeflation, (; alg = :BoundaryMPSDeflation, ratio = 0.1))
        @test reldiff(gradient(ExperimentalImplicitGradient(; solver_alg, preconditioner)), g_ref) < comp_tol
    end
    @test_throws ArgumentError gradient(ExperimentalImplicitGradient(; solver_alg, preconditioner = :CTMRGDeflation))
end

## Asymmetric boundary MPS
# ------------------------

alg = BoundaryMPS(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
env, = leading_boundary(BoundaryMPSEnv(randn, ComplexF64, peps, ℂ^χ), peps, alg)
H = heisenberg_XYZ(ComplexF64, Trivial, InfiniteSquare(); Jx = -1.0, Jy = 1.0, Jz = -1.0)

@testset "Asymmetric boundary MPS: hand-written environment VJP" begin
    network = InfiniteSquareNetwork(peps)
    ALt, ARt, Ct, GLt, GRt, ALb, ARb, Cb, GLb, GRb, GL, GR = IDPE._unpack(env)
    iso(AL, AR) = (map(zerovector, AL), map(A -> zerovector(IDPE.repartition_right(A)), AR))
    F = IDPE.generate_full_boundary_mps_characteristic_equation(env; getsite = constant_site)
    x = (iso(ALt, ARt)..., Ct, GLt, GRt, iso(ALb, ARb)..., Cb, GLb, GRb, GL, GR)
    FS, F_pullback = Zygote.pullback((x...) -> F(network, x...), x...)
    @test maximum(F -> maximum(norm, F), FS) < 1.0e-8
    hand = IDPE.FullBoundaryMPSEnvVJP(network, env)
    for _ in 1:3
        ΔF = randlike(FS)
        @test vjpdiff(hand(ΔF), F_pullback(ΔF)) < vjp_tol
    end
    @test environment_cotangent_diff(hand, FS, (4, 5, 9, 10, 11, 12)) < vjp_tol
    # the mixed equations on their own, which the full VJP adds to the top and bottom ones
    Fm = IDPE.generate_mixed_environment_characteristic_equation(env; getsite = constant_site)
    xm = (iso(ALt, ARt)..., Ct, iso(ALb, ARb)..., Cb, GL, GR)
    FSm, Fm_pullback = Zygote.pullback((x...) -> Fm(network, x...), xm...)
    handm = IDPE.MixedEnvVJP(network, (ALt, ARt, Ct, ALb, ARb, Cb, GL, GR))
    ΔFm = randlike(FSm)
    @test vjpdiff(handm(ΔFm), Fm_pullback(ΔFm)) < vjp_tol
end

@testset "Asymmetric boundary MPS: gradients" begin
    function gradient(gradient_alg)
        return only(
            Zygote.gradient(peps) do ψ
                env′, = hook_pullback(leading_boundary, env, ψ, alg; alg_rrule = gradient_alg)
                return cost_function(ψ, env′, H)
            end
        )
    end
    g_ref = gradient(ExperimentalImplicitGradient(; solver_alg))
    for gradient_alg in (SplitImplicitGradient, NestedImplicitGradient, FixedPointGradient)
        @test reldiff(gradient(gradient_alg(; solver_alg)), g_ref) < 1.0e-6
    end
    for preconditioner in (:BoundaryMPSDeflation, (; alg = :BoundaryMPSDeflation, ratio = 0.1))
        @test reldiff(gradient(ExperimentalImplicitGradient(; solver_alg, preconditioner)), g_ref) < comp_tol
    end
    @test_throws ArgumentError gradient(ExperimentalImplicitGradient(; solver_alg, preconditioner = :CTMRGDeflation))
end

## Partition functions
# --------------------

# the state cotangent from AD, an InfinitePartitionFunction or its Tangent
_cells(x) = x isa InfinitePartitionFunction ? unitcell(x) : x.A

iso(AL, AR) = (map(zerovector, AL), map(A -> zerovector(IDPE.repartition_right(A)), AR))

# the hand-written environment and state VJPs against AD
function check_partition_function_vjps(Z, env, generate, hand, x)
    network = InfiniteSquareNetwork(Z)
    F = generate(env; getsite = constant_site)
    FS, F_pullback = Zygote.pullback((y...) -> F(network, y...), x...)
    F_state = generate(env)
    _, S_pullback = Zygote.pullback(z -> F_state(InfiniteSquareNetwork(z), x...), Z)
    for _ in 1:2
        ΔF = randlike(FS)
        @test vjpdiff(hand(ΔF), F_pullback(ΔF)) < vjp_tol
        @test reldiff(unitcell(IDPE.state_vjp(hand, ΔF)), _cells(only(S_pullback(ΔF)))) < vjp_tol
    end
    @test environment_cotangent_diff(hand, FS, length(FS) == 5 ? (4, 5) : (4, 5, 9, 10, 11, 12)) < vjp_tol
    return nothing
end

@testset "Symmetric boundary MPS: hand-written VJPs, classical Ising partition function" begin
    O, = classical_ising(; beta = 0.85 * log(1 + sqrt(2)) / 2)
    Z = InfinitePartitionFunction(O)
    alg_z = SymmetricBoundaryMPS(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
    env_z, = leading_boundary(C4vBoundaryMPSEnv(randn, ComplexF64, Z, ℂ^χ), Z, alg_z)
    mats = IDPE._c4v_matrices(env_z)
    AL, AR, C, GL, GR = mats
    hand = IDPE.BoundaryMPSEnvVJP(InfiniteSquareNetwork(Z), mats)
    check_partition_function_vjps(Z, mats, IDPE.generate_boundary_mps_characteristic_equation, hand, (iso(AL, AR)..., C, GL, GR))
end

# the twelve equations of the asymmetric boundary MPS
function check_full_partition_function_vjps(Z, env)
    ALt, ARt, Ct, GLt, GRt, ALb, ARb, Cb, GLb, GRb, GL, GR = IDPE._unpack(env)
    x = (iso(ALt, ARt)..., Ct, GLt, GRt, iso(ALb, ARb)..., Cb, GLb, GRb, GL, GR)
    hand = IDPE.FullBoundaryMPSEnvVJP(InfiniteSquareNetwork(Z), env)
    return check_partition_function_vjps(Z, env, IDPE.generate_full_boundary_mps_characteristic_equation, hand, x)
end

@testset "Asymmetric boundary MPS: hand-written VJPs, 2x2 classical Ising partition function" begin
    O, = classical_ising(; beta = 0.85 * log(1 + sqrt(2)) / 2)
    Z = InfinitePartitionFunction(fill(O, 2, 2))
    alg_z = BoundaryMPS(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
    env_z, = leading_boundary(initial_boundary_mps_environment(ComplexF64, Z, ℂ^χ), Z, alg_z)
    check_full_partition_function_vjps(Z, env_z)
end

# the comparison with AD holds at any point, so the critical dimer model need not be converged far
@testset "Asymmetric boundary MPS: hand-written VJPs, fermionic dimer partition function" begin
    Z = fermionic_dimer()
    alg_z = BoundaryMPS(; tol = 1.0e-8, maxiter = 500, verbosity = 1)
    env_z, = leading_boundary(initial_boundary_mps_environment(ComplexF64, Z, Vect[FermionParity](0 => 4, 1 => 4)), Z, alg_z)
    check_full_partition_function_vjps(Z, env_z)
end
