"""
Plot the speedup for solving the gradient linear problem using implicit differentiation over
fixed-point differentiation for C4v-symmetric CTMRG.
"""

using Pkg: Pkg
Pkg.activate(dirname(@__FILE__))
using TOML
include("utility.jl")

data_dir = joinpath(dirname(@__FILE__), "data/c4v_ctmrg")
output_dir = joinpath(dirname(@__FILE__), "plots/c4v_ctmrg")

#
## Load and process data
#

data = [TOML.parsefile(fp) for fp in readdir(data_dir; join = true)]
bonddims = sort([dat["bonddim"] for dat in data])
envdims = Dict(dat["bonddim"] => dat["envdims"] for dat in data)
gradient_times = Dict(dat["bonddim"] => dat["gradient_median_times"] for dat in data)
gradient_stds = Dict(dat["bonddim"] => dat["gradient_time_stds"] for dat in data)

gradient_times_nested_syl = Dict(D => gradient_times[D]["C4v CTMRG + GMRES fixedpoint (sylvester)"] for D in bonddims)
gradient_times_nested_lin = Dict(D => gradient_times[D]["C4v CTMRG + GMRES fixedpoint (linsolve)"] for D in bonddims)
gradient_times_root = Dict(D => gradient_times[D]["C4v CTMRG + GMRES implicit"] for D in bonddims)
gradient_stds_nested_syl = Dict(D => gradient_stds[D]["C4v CTMRG + GMRES fixedpoint (sylvester)"] for D in bonddims)
gradient_stds_nested_lin = Dict(D => gradient_stds[D]["C4v CTMRG + GMRES fixedpoint (linsolve)"] for D in bonddims)
gradient_stds_root = Dict(D => gradient_stds[D]["C4v CTMRG + GMRES implicit"] for D in bonddims)

gradient_speedups_syl = Dict(
    D => copy(gradient_times_nested_syl[D]) ./ gradient_times_root[D] for D in bonddims
)
gradient_speedups_lin = Dict(
    D => copy(gradient_times_nested_lin[D]) ./ gradient_times_root[D] for D in bonddims
)
gradient_speedup_stds_syl = Dict(
    D => division_error_propagate(
            gradient_times_nested_syl[D], gradient_times_root[D],
            gradient_stds_nested_syl[D], gradient_stds_root[D]
        ) for D in bonddims
)
gradient_speedup_stds_lin = Dict(
    D => division_error_propagate(
            gradient_times_nested_lin[D], gradient_times_root[D],
            gradient_stds_nested_lin[D], gradient_stds_root[D]
        ) for D in bonddims
)

# speedups as a function of D²χ
D²χs_unsorted = Int[]
total_speedups_syl_unsorted = Float64[]
total_speedup_stds_syl_unsorted = Float64[]
total_speedups_lin_unsorted = Float64[]
total_speedup_stds_lin_unsorted = Float64[]
for D in bonddims
    append!(D²χs_unsorted, D^2 * envdims[D])
    append!(total_speedups_syl_unsorted, gradient_speedups_syl[D])
    append!(total_speedup_stds_syl_unsorted, gradient_speedup_stds_syl[D])
    append!(total_speedups_lin_unsorted, gradient_speedups_lin[D])
    append!(total_speedup_stds_lin_unsorted, gradient_speedup_stds_lin[D])
end
sp = sortperm(D²χs_unsorted)
D²χs = D²χs_unsorted[sp]
total_speedups_syl = total_speedups_syl_unsorted[sp]
total_speedup_stds_syl = total_speedup_stds_syl_unsorted[sp]
total_speedups_lin = total_speedups_lin_unsorted[sp]
total_speedup_stds_lin = total_speedup_stds_lin_unsorted[sp]
total_speedup_stds_lin[13] = 0.0 # remove σ outlier that are incompatible with log-scale

#
## Plotting arguments
#

colors = Dict(D => CUSTOM_COLORS[D - 1] for D in bonddims)
markers = Dict(
    2 => :dtriangle, 3 => :xcross, 4 => :rect,
    5 => :diamond, 6 => :circle, 7 => :star5
)
linewidth = 1.2
markersize = 8
linestyle = (:dot, :dense)
xticks = 10:10:120
yticks_syl = 1:2:9
yticks_lin = 1:4
whiskerwidth = 3.5
trunc_range = 1:10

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
        yticks = yticks_syl, yminorticks = IntervalsBetween(4),
    )
    for D in 2:7
        errorbars!(
            ax, envdims[D][trunc_range], gradient_speedups_syl[D][trunc_range], gradient_speedup_stds_syl[D][trunc_range];
            whiskerwidth, color = colors[D], linewidth,
        )
        scatterlines!(
            ax, envdims[D][trunc_range], gradient_speedups_syl[D][trunc_range];
            color = colors[D], linewidth, linestyle, markersize, marker = markers[D], label = L"D=%$D"
        )
    end
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    axislegend(ax; position = (0.04, 1.0))
    save(joinpath(output_dir, "c4v_ctmrg_speedups_sylvester.pdf"), fig; pt_per_unit = 1)

    # speedup with linsolve eigh rrule
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"\chi", ylabel = L"t_\text{fixed-point} / t_\text{implicit}",
        xticks, xminorticksvisible = false,
        yticks = yticks_lin, yminorticks = IntervalsBetween(4),
    )
    ylims!(ax, 0.3, nothing)
    for D in 2:7
        errorbars!(
            ax, envdims[D][trunc_range], gradient_speedups_lin[D][trunc_range], gradient_speedup_stds_lin[D][trunc_range];
            whiskerwidth, color = colors[D], linewidth,
        )
        scatterlines!(
            ax, envdims[D][trunc_range], gradient_speedups_lin[D][trunc_range];
            color = colors[D], linewidth, linestyle, markersize, marker = markers[D], label = L"D=%$D"
        )
    end
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    axislegend(ax; position = (0.04, 1.0))
    save(joinpath(output_dir, "c4v_ctmrg_speedups_linsolve.pdf"), fig; pt_per_unit = 1)

    # total sylvester speedup as a function of D²χ
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"D^2\chi", ylabel = L"t_\text{fixed-point} / t_\text{implicit}",
        xscale = log10, yscale = log10,
        xticks = xticks_total, xminorticks = xminorticks_total,
        yticks = 1:2:9, yminorticks = IntervalsBetween(2),
    )
    band!(
        ax, D²χs, total_speedups_syl .- total_speedup_stds_syl,
        total_speedups_syl .+ total_speedup_stds_syl,
        color = color_total, alpha = alpha_band_total,
    )
    scatterlines!(
        ax, D²χs, total_speedups_syl;
        color = color_total, linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total
    )
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    save(joinpath(output_dir, "c4v_ctmrg_speedups_total_sylvester.pdf"), fig; pt_per_unit = 1)

    # total linsolve speedup as a function of D²χ
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"D^2\chi", ylabel = L"t_\text{fixed-point} / t_\text{implicit}",
        xscale = log10, yscale = log10,
        xticks = xticks_total, xminorticks = xminorticks_total,
        yticks = 1:4, yminorticks = IntervalsBetween(2),
    )
    band!(
        ax, D²χs, total_speedups_lin .- total_speedup_stds_lin,
        total_speedups_lin .+ total_speedup_stds_lin;
        color = color_total, alpha = alpha_band_total,
    )
    scatterlines!(
        ax, D²χs, total_speedups_lin;
        color = color_total, linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total
    )
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    save(joinpath(output_dir, "c4v_ctmrg_speedups_total_linsolve.pdf"), fig; pt_per_unit = 1)
end
