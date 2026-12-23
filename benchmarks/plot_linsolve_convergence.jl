"""
Plot the relative residual of the linear problem of the implicit gradient against the GMRES
iteration, for the plain characteristic equations and with a preconditioner, for C4v CTMRG, CTMRG,
C4v boundary MPS and boundary MPS (D = 4, χ = 40, Heisenberg model).
"""

using Pkg: Pkg
Pkg.activate(dirname(@__FILE__))
using CairoMakie
include("theme.jl")
using CSV
using DataFrames

output_dir = mkpath(joinpath(dirname(@__FILE__), "plots/linsolve"))
data = Dict(
    k => CSV.read(joinpath(dirname(@__FILE__), "data/linsolve/$(k)_linsolve_residuals.csv"), DataFrame)
        for k in ("ctmrg", "bmps")
)

panels = [
    ("ctmrg", "c4v", rich("(a) C", subscript("4v"), " CTMRG")),
    ("ctmrg", "halfinfinite", "(b) CTMRG"),
    ("bmps", "c4v", rich("(c) C", subscript("4v"), " boundary MPS")),
    ("bmps", "asymmetric", "(d) boundary MPS"),
]
variants = ["plain", "preconditioned"]
colors = Dict("plain" => CUSTOM_COLORS[1], "preconditioned" => CUSTOM_COLORS[3])
linestyles = Dict("plain" => :dash, "preconditioned" => :solid)

with_theme(publication_theme(; single_column = false)) do
    fig = Figure(; size = (SCIPOST_PHYS_CODEBASES_PTWIDTH, 135.0), figure_padding = (2.0, 6.0, 2.0, 2.0))
    axes = map(enumerate(panels)) do (i, (kind, case, title))
        ax = Axis(
            fig[2, i];
            title, titlesize = 8, titlegap = 3,
            ylabel = i == 1 ? "relative residual" : "",
            yscale = log10, yticks = LogTicks(-12:3:0), yticklabelsvisible = i == 1,
            yminorticks = [10.0^k for k in -13:0],
        )
        for v in variants
            d = sort(filter(r -> r.case == case && r.variant == v, data[kind]), :iteration)
            # up to the residual floor of the problem, the same for both variants
            d = d[1:findfirst(<=(1.1 * minimum(d.residual)), d.residual), :]
            lines!(ax, d.iteration, d.residual; color = colors[v], linestyle = linestyles[v], label = v)
        end
        ylims!(ax, 1.0e-13, 3.0)
        xlims!(ax, 0, nothing)
        ax
    end
    linkyaxes!(axes...)
    Label(fig[3, 1:4], "GMRES iteration"; fontsize = 10, padding = (0, 0, 0, 0))
    Legend(fig[1, 1:4], axes[1]; orientation = :horizontal, framevisible = false, colgap = 12, padding = (0, 0, 0, 0))
    rowgap!(fig.layout, 1, 2)
    rowgap!(fig.layout, 2, 2)
    colgap!(fig.layout, 6)
    save(joinpath(output_dir, "linsolve_convergence.pdf"), fig; pt_per_unit = 1)
end
