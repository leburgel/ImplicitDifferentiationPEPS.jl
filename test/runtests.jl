using ImplicitDifferentiationPEPS
using Test
using SafeTestsets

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
    end
    if GROUP == "ALL" || GROUP == "UTILITY"
        # empty for now...
    end
end
