"""
Plot the speedup for solving the gradient linear problem using implicit differentiation
over fixed-point differentiation for asymmetric CTMRG.
"""

using Pkg: Pkg
Pkg.activate(dirname(@__FILE__))
using TOML
include("utility.jl")

data_dir = joinpath(dirname(@__FILE__), "data/asymmetric_ctmrg_fh")
output_dir = joinpath(dirname(@__FILE__), "plots/asymmetric_ctmrg_fh")

#
## Load and process data
#

data = [TOML.parsefile(fp) for fp in readdir(data_dir; join = true)]
bonddims = sort([dat["bonddim"] for dat in data])
envdims = Dict(dat["bonddim"] => dat["envdims"] for dat in data)
gradient_times = Dict(dat["bonddim"] => dat["gradient_median_times"] for dat in data)
gradient_stds = Dict(dat["bonddim"] => dat["gradient_time_stds"] for dat in data)
contraction_times = Dict(dat["bonddim"] => dat["contraction_min_times"] for dat in data)
contraction_stds = Dict(dat["bonddim"] => dat["contraction_time_stds"] for dat in data)


gradient_times_nested = Dict(D => gradient_times[D]["Simultaneous CTMRG + GMRES fixedpoint"] for D in bonddims)
gradient_times_root = Dict(D => gradient_times[D]["Simultaneous CTMRG + GMRES implicit"] for D in bonddims)
gradient_stds_nested = Dict(D => gradient_stds[D]["Simultaneous CTMRG + GMRES fixedpoint"] for D in bonddims)
gradient_stds_root = Dict(D => gradient_stds[D]["Simultaneous CTMRG + GMRES implicit"] for D in bonddims)

gradient_speedups = Dict(
    D => copy(gradient_times_nested[D]) ./ gradient_times_root[D] for D in bonddims
)
gradient_speedup_stds = Dict(
    D => division_error_propagate(
            gradient_times_nested[D], gradient_times_root[D],
            gradient_stds_nested[D], gradient_stds_root[D]
        ) for D in bonddims
)

# speedups as a function of D²χ
D²χs_unsorted = Int[]
total_speedups_unsorted = Float64[]
total_speedup_stds_unsorted = Float64[]
for D in bonddims
    append!(D²χs_unsorted, D^2 * envdims[D])
    append!(total_speedups_unsorted, gradient_speedups[D])
    append!(total_speedup_stds_unsorted, gradient_speedup_stds[D])
end
sp = sortperm(D²χs_unsorted)
D²χs = D²χs_unsorted[sp]
total_speedups = total_speedups_unsorted[sp]
total_speedup_stds = total_speedup_stds_unsorted[sp]
total_speedup_stds[6] = total_speedup_stds[16] = 0 # remove σ outliers that are incompatible with log-scale

#
## Plotting arguments
#

colors = Dict(
    4 => CUSTOM_COLORS[1], 6 => CUSTOM_COLORS[3], 8 => CUSTOM_COLORS[4],
    9 => CUSTOM_COLORS[5], 12 => CUSTOM_COLORS[6],
)
markers = Dict(4 => :dtriangle, 6 => :rect, 8 => :diamond, 9 => :circle, 12 => :star5)
linewidth = 1.2
markersize = 8
linestyle = (:dot, :dense)
xticks = 10:10:100
whiskerwidth = 3.5
trunc_range = 1:10

hline_linestyle = :dash
hline_color = :dimgrey
hline_linewidth = 1.0

color_total = WONG_COLORS[3]
color_inset = :grey52
linestyle_total = :solid
linewidth_total = 1.0
markersize_total = 6
marker_total = :circle
xticks_total = [100, 500, 1000, 5000, 10000]
xminorticks_total = vcat(10:10:90, 200:100:900, 2000:1000:9000, 10000:10000:30000)
yticks_total = [0.1, 1]
alpha_band_total = 0.35

#
## Set up plot
#

with_theme(publication_theme()) do
    # speedup as a function of χ for different Ds
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 5.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"\chi", ylabel = L"t_\text{fixed-point} / t_\text{implicit}",
        xticks, xminorticks = IntervalsBetween(2), xminorticksvisible = false,
        yminorticks = IntervalsBetween(4),
        limits = (nothing, nothing, 0.0, 3.15)
    )
    for D in bonddims
        trunc_range_D = range( # truncate D-specific ranges to at most last(trunc_range)
            first(trunc_range),
            length(envdims[D]) ≥ last(trunc_range) ? last(trunc_range) : length(envdims[D])
        )
        errorbars!(
            ax, envdims[D][trunc_range_D], gradient_speedups[D][trunc_range_D], gradient_speedup_stds[D][trunc_range_D];
            whiskerwidth, color = colors[D], linewidth,
        )
        scatterlines!(
            ax, envdims[D][trunc_range_D], gradient_speedups[D][trunc_range_D];
            color = colors[D], linewidth, linestyle, markersize, marker = markers[D], label = L"D=%$D"
        )
    end
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    axislegend(ax; position = (0.985, 1.0), patchlabelgap = 2)
    ax_inset = Axis( # total speedup of D²χ inset
        fig[1, 1];
        width = Relative(0.34), height = Relative(0.34), halign = 0.18, valign = 0.9,
        limits = (nothing, nothing, 0.1, 4.1), spinewidth = 1.0,
        xlabel = L"D^2 \chi", xlabelpadding = -2,
        xlabelsize = 8, ylabelsize = 8, xticklabelsize = 7, yticklabelsize = 7,
        xticklabelpad = -1, yticklabelpad = 2, xticksize = 3, yticksize = 3,
        xticks = [1000, 10000], xminorticksvisible = false, xscale = log10,
        yticks = [0.1, 1.0, 3.0], yminorticksvisible = false, yscale = log10,
    )
    band!(
        ax_inset, D²χs, total_speedups .- total_speedup_stds, total_speedups .+ total_speedup_stds;
        color = color_inset, alpha = alpha_band_total,
    )
    scatterlines!(
        ax_inset, D²χs, total_speedups;
        color = color_inset, linewidth = 0.75linewidth_total, linestyle = linestyle_total,
        markersize = 0.6markersize_total, marker = marker_total
    )
    hlines!(ax_inset, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = 0.8hline_linewidth)
    save(joinpath(output_dir, "asymmetric_ctmrg_fh_speedups.pdf"), fig; pt_per_unit = 1)

    # total speedup as a function of D²χ
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"D^2\chi", ylabel = L"t_\text{fixed-point} / t_\text{implicit}",
        xticks = xticks_total, xminorticks = xminorticks_total, xscale = log10,
        yticks = yticks_total, yminorticks = IntervalsBetween(9), yscale = log10,
        limits = (nothing, nothing, 0.1, 3.5),
    )
    band!(
        ax, D²χs, total_speedups .- total_speedup_stds, total_speedups .+ total_speedup_stds;
        color = color_total, alpha = alpha_band_total,
    )
    scatterlines!(
        ax, D²χs, total_speedups;
        color = color_total, linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total
    )
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    save(joinpath(output_dir, "asymmetric_ctmrg_fh_speedups_total.pdf"), fig; pt_per_unit = 1)
end
