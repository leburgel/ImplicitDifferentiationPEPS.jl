"""
Plot the accuracy of the implicit and black-box reverse-mode gradients against the CTMRG
convergence tolerance, for C4v CTMRG (D = 4, χ = 50) and CTMRG on a 2x2 unit cell (D = 4, χ = 36)
on optimization checkpoints of the Heisenberg model. Δ is the relative error of the directional
derivative along random directions with respect to a Richardson-extrapolated finite difference,
with the median over checkpoints and directions.
"""

using Pkg: Pkg
Pkg.activate(dirname(@__FILE__))
using CairoMakie
include("theme.jl")
using CSV
using DataFrames
using LaTeXStrings
using Statistics

output_dir = mkpath(joinpath(dirname(@__FILE__), "plots/accuracy"))
files = ["c4v_ctmrg_D4_chi50.csv", "ctmrg_D4_chi36.csv"]
df = reduce(vcat, [CSV.read(joinpath(dirname(@__FILE__), "data/accuracy", f), DataFrame) for f in files])

# relative error with respect to the finite-difference reference of the same checkpoint and direction
key(r) = (r.setup, r.D, r.chi, r.iter, r.dir)
ref = Dict(key(r) => r.value for r in eachrow(filter(r -> r.quantity == "fd_richardson", df)))
df.delta = [abs(r.value - ref[key(r)]) / abs(ref[key(r)]) for r in eachrow(df)]
stats = combine(
    groupby(df, [:setup, :D, :chi, :quantity, :boundary_tol]),
    :delta => (x -> median(filter(isfinite, x))) => :median
)

boundary_tols = [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-8, 1.0e-10]
setups = [("c4v_ctmrg_heisenberg", "c4v", 50), ("ctmrg_heisenberg", "ctmrg", 36)]
names = Dict("c4v_ctmrg_heisenberg" => "C_{4v} \\text{ CTMRG}", "ctmrg_heisenberg" => "\\text{CTMRG}")
colors = Dict("c4v_ctmrg_heisenberg" => CUSTOM_COLORS[5], "ctmrg_heisenberg" => CUSTOM_COLORS[3])
markers = Dict("c4v_ctmrg_heisenberg" => :dtriangle, "ctmrg_heisenberg" => :rect)
methods = [("implicit_deflinv", "\\text{ (i)}", :solid), ("blackbox", "\\text{ (bb)}", :dash)]

for (setup, short, χ) in setups
    with_theme(publication_theme()) do
        fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
        ax = Axis(
            fig[1, 1];
            xlabel = "convergence tolerance", ylabel = L"\Delta", xscale = log10, yscale = log10,
            yticks = 10.0 .^ (-12:2:2),
            ytickformat = v -> [rich("10", superscript(replace(string(round(Int, log10(x))), "-" => "−"))) for x in v],
        )
        for (m, tag, linestyle) in methods
            d = filter(r -> r.setup == setup && r.quantity == m && r.boundary_tol in boundary_tols, stats)
            sort!(d, :boundary_tol; rev = true)
            scatterlines!(
                ax, d.boundary_tol, d.median;
                label = L"%$(names[setup]),\ \chi = %$χ %$tag",
                color = colors[setup], marker = markers[setup], markersize = 7, linestyle, linewidth = 1.5,
            )
        end
        axislegend(ax; position = (0.05, 0.97))
        save(joinpath(output_dir, "implicit_gradient_accuracy_$(short)_D4_chi$(χ).pdf"), fig; pt_per_unit = 1)
    end
end
