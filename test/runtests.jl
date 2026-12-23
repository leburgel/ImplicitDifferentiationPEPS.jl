using ImplicitDifferentiationPEPS
using Test
using SafeTestsets
# the test-only dependencies are loaded before any test compiles code: loaded after the asymmetric
# CTMRG tests, QuadGK's method table activation spent over an hour invalidating their code
using QuadGK

# check if user supplied args
pat = r"(?:--group=)(\w+)"
arg_id = findfirst(contains(pat), ARGS)
const GROUP = if isnothing(arg_id)
    uppercase(get(ENV, "GROUP", "ALL"))
else
    uppercase(only(match(pat, ARGS[arg_id]).captures))
end

@time begin
    if GROUP == "ALL" || GROUP == "SYMMETRIC"
        @time @safetestset "Symmetric contractions" begin
            include("symmetric.jl")
        end
        @time @safetestset "C4v CTMRG" begin
            include("symmetric_c4v.jl")
        end
        @time @safetestset "Partition functions" begin
            include("symmetric_partition_functions.jl")
        end
    end
    if GROUP == "ALL" || GROUP == "ASYMMETRIC"
        @time @safetestset "Asymmetric CTMRG" begin
            include("asymmetric.jl")
        end
        @time @safetestset "Asymmetric CTMRG - non-trivial unit cell" begin
            include("asymmetric_unitcells.jl")
        end
        @time @safetestset "Asymmetric boundary MPS" begin
            include("asymmetric_partition_functions.jl")
        end
    end
    if GROUP == "ALL" || GROUP == "BOUNDARY_MPS"
        @time @safetestset "Symmetric boundary MPS" begin
            include("symmetric_boundary_mps.jl")
        end
        @time @safetestset "Asymmetric boundary MPS" begin
            include("asymmetric_boundary_mps.jl")
        end
        @time @safetestset "Boundary MPS local preconditioner" begin
            include("boundary_mps_preconditioner.jl")
        end
        @time @safetestset "Boundary MPS environments" begin
            include("boundary_mps_environments.jl")
        end
    end
    if GROUP == "ALL" || GROUP == "IMPLICIT"
        @time @safetestset "Hand-written VJPs" begin
            include("hand_vjp.jl")
        end
        @time @safetestset "Preconditioners" begin
            include("preconditioners.jl")
        end
        @time @safetestset "Boundary MPS preconditioners and hand-written VJPs" begin
            include("boundary_mps_implicit.jl")
        end
        @time @safetestset "Boundary MPS on larger unit cells" begin
            include("boundary_mps_multisite.jl")
        end
        @time @safetestset "Boundary MPS for fermions" begin
            include("boundary_mps_fermions.jl")
        end
    end
    if GROUP == "ALL" || GROUP == "SPARSE"
        @time @safetestset "CTMRG with block-Krylov projectors" begin
            include("sparse_ctmrg.jl")
        end
    end
    if GROUP == "ALL" || GROUP == "UTILITY"
        @time @safetestset "GMRES-based truncated SVD and eigh pullbacks" begin
            include("linsolve_pullbacks.jl")
        end
    end
end
