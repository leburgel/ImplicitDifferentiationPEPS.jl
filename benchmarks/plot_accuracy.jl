"""
Plot the accuracy of implicit and black-box reverse-mode differentiation as a function
of the CTMRG convergence tolerance computed from first order finite-difference gradients.
"""

using Pkg: Pkg
Pkg.activate(dirname(@__FILE__))
include("utility.jl")
using LinearAlgebra
using CSV
using DataFrames

output_dir = joinpath(dirname(@__FILE__), "plots/accuracy")

boundary_alg_types = ["C4vCTMRG", "SimultaneousCTMRG"]
boundary_alg_names = ["C_{4v} \\text{ CTMRG}", "\\text{CTMRG}"]

D = 3
chi = 20

boundary_tols = [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-8, 1.0e-10]
gradient_max_feval = 200
step_size = 1.0e-3

#
## Plotting arguments
#

colors = Dict(1 => CUSTOM_COLORS[5], 2 => CUSTOM_COLORS[3])
linestyle = :solid
linewidth = 1.2
markersize = 8
markers = Dict(1 => :dtriangle, 2 => :rect)

pubtheme = publication_theme(; subplot_height_to_width_ratio = INV_GOLDEN_RATIO)

fname = "./data/accuracy/implicit_diff_accuracy_D_$(D)_chi_$(chi).csv"
df = CSV.read(fname, DataFrame)

with_theme(pubtheme) do
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = "convergence tolerance", ylabel = L"\Delta",
        xscale = log10, yscale = log10,
        xlabelsize = 9,
    )

    foreach(enumerate(boundary_alg_types)) do (i, boundary_alg_type)
        # filter
        dff = filter(row -> row.boundary_alg == boundary_alg_type, df)
        dff = filter(row -> row.gradient_max_feval == gradient_max_feval, dff)
        dff = filter(row -> row.step_size == step_size, dff)
        dff = filter(row -> row.boundary_tol in boundary_tols, dff)
        sort!(dff, :boundary_tol, rev = true)

        # plot
        scatterlines!(
            ax, dff.boundary_tol, dff.diff_implicit;
            label = L"%$(boundary_alg_names[i])\text{ (i)}",
            color = colors[i],
            marker = markers[i], markersize,
            linestyle = :solid, linewidth,
        )
        scatterlines!(
            ax, dff.boundary_tol, dff.diff_blackbox;
            label = L"%$(boundary_alg_names[i])\text{ (bb)}",
            color = colors[i],
            marker = markers[i], markersize,
            linestyle = :dash, linewidth,
        )

    end

    axislegend(ax, position = (0.05, 0.97))
    save(joinpath(output_dir, "implicit_gradient_accuracy.pdf"), fig; pt_per_unit = 1)
end
