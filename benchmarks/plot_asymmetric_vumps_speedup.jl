"""
Plot the speedup for solving the gradient linear problem using implicit differentiation over
fixed-point differentiation for single-site VUMPS without spatial symmetries on the sublattice-
rotated Heisenberg model.
"""

using Pkg: Pkg
Pkg.activate(dirname(@__FILE__))
using TOML
include("utility.jl")

data_dir = joinpath(dirname(@__FILE__), "data/asymmetric_vumps")
output_dir = joinpath(dirname(@__FILE__), "plots/asymmetric_vumps")

#
## Load and process data
#

data = [TOML.parsefile(fp) for fp in readdir(data_dir; join = true)]
bonddims = sort([dat["bonddim"] for dat in data])
envdims = Dict(dat["bonddim"] => dat["envdims"] for dat in data)
gradient_times = Dict(dat["bonddim"] => dat["gradient_median_times"] for dat in data)
gradient_stds = Dict(dat["bonddim"] => dat["gradient_time_stds"] for dat in data)

gradient_times_nested = Dict(D => gradient_times[D]["Asymmetric VUMPS + GMRES fixedpoint"] for D in bonddims)
gradient_times_root = Dict(D => gradient_times[D]["Asymmetric VUMPS + GMRES implicit"] for D in bonddims)
gradient_stds_nested = Dict(D => gradient_stds[D]["Asymmetric VUMPS + GMRES fixedpoint"] for D in bonddims)
gradient_stds_root = Dict(D => gradient_stds[D]["Asymmetric VUMPS + GMRES implicit"] for D in bonddims)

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

#
## Plotting arguments
#

colors = Dict(
    3 => CUSTOM_COLORS[1], 4 => CUSTOM_COLORS[3],
    5 => CUSTOM_COLORS[4], 6 => CUSTOM_COLORS[5],
)
markers = Dict(
    2 => :dtriangle, 3 => :xcross, 4 => :rect,
    5 => :diamond, 6 => :circle, 7 => :star5
)
linewidth = 1.2
markersize = 8
linestyle = (:dot, :dense)
xticks = 10:10:120
yticks = 1:5
whiskerwidth = 3.5
trunc_range = Colon()

hline_linestyle = :dash
hline_color = :dimgrey
hline_linewidth = 1.0

color_total = WONG_COLORS[3]
linestyle_total = :solid
linewidth_total = 1.0
markersize_total = 6
marker_total = :circle
xticks_total = [100, 500, 1000, 5000]
xminorticks_total = vcat(10:10:90, 200:100:900, 2000:1000:10000)
alpha_band_total = 0.35

#
## Set up plot
#

with_theme(publication_theme()) do
    # speedup with sylvester eigh rrule
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"\chi", ylabel = L"t_\text{fixed-point} / t_\text{implicit}",
        xticks, xminorticksvisible = false,
        yticks, yminorticks = IntervalsBetween(4),
    )
    for D in [3, 4, 5, 6]
        errorbars!(
            ax, envdims[D][trunc_range], gradient_speedups[D][trunc_range], gradient_speedup_stds[D][trunc_range];
            whiskerwidth, color = colors[D], linewidth,
        )
        scatterlines!(
            ax, envdims[D][trunc_range], gradient_speedups[D][trunc_range];
            color = colors[D], linewidth, linestyle, markersize, marker = markers[D], label = L"D=%$D"
        )
    end
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    axislegend(ax; position = (0.04, 1.0))
    save(joinpath(output_dir, "asymmetric_vumps_speedups.pdf"), fig; pt_per_unit = 1)

    # total sylvester speedup as a function of D²χ
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"D^2\chi", ylabel = L"t_\text{fixed-point} / t_\text{implicit}",
        xscale = log10, yscale = log10,
        xticks = xticks_total, xminorticks = xminorticks_total,
        yticks, yminorticks = IntervalsBetween(2),
    )
    band!(
        ax, D²χs, total_speedups .- total_speedup_stds,
        total_speedups .+ total_speedup_stds,
        color = color_total, alpha = alpha_band_total,
    )
    scatterlines!(
        ax, D²χs, total_speedups;
        color = color_total, linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total
    )
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    save(joinpath(output_dir, "asymmetric_vumps_speedups_total.pdf"), fig; pt_per_unit = 1)
end
