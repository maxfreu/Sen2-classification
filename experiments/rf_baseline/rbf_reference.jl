# Cross-check of experiments/rf_baseline/rbf.py against the algorithm as written in
# extract_sentinel_pixels/rbf_interp.jl. Structure and variable names are kept, with two
# changes: dates are plain integers (days since an epoch) so no Dates dependency is needed,
# and sum_yw / sum_w are reset for every interpolation date. In the original they are
# allocated once outside the loop over target dates and never cleared, so every target date
# also carries the weights of all previous ones.

struct TSIParams{N,S,C}
    rbf_nk::N
    rbf_sigma::S
    rbf_cutoff::C
end

TSIParams(sigma, cutoff) = TSIParams(length(sigma), sigma, cutoff)

struct RBF{T}
    nk::Int
    nbin::Int
    kernel::Vector{Vector{T}}
    max_ce::Vector{Int}
    Δt_max::Int
    max_w::Vector{T}
end

function rbf_kernel(tsi::TSIParams)
    nk = tsi.rbf_nk
    nbin = 8 * tsi.rbf_sigma[nk]
    if nbin % 2 == 0
        nbin += 1
    end

    rbf = RBF(nk, nbin, [zeros(Float64, nbin) for _ in 1:nk], zeros(Int, nk),
              div(nbin - 1, 2), zeros(Float64, nk))

    for k in 1:rbf.nk
        sum = 0.0
        sigma = tsi.rbf_sigma[k]
        sigma2_inv = 1 / sigma^2
        c = 1 / (sqrt(2π) * sigma)

        for bin in 1:rbf.nbin
            Δt = bin - rbf.Δt_max - 1
            rbf.kernel[k][bin] = c * exp(-0.5 * Δt^2 * sigma2_inv)

            if Δt >= 0
                sum += rbf.kernel[k][bin]
                if sum <= tsi.rbf_cutoff / 2.0
                    rbf.max_ce[k] = Δt
                    rbf.max_w[k] += rbf.kernel[k][bin]
                end
            end
        end
        rbf.max_w[k] *= 2.0
    end
    return rbf
end

function interpolate_rbf(raw_days::Vector{Int}, y_raw::Matrix{T}, interp_days::Vector{Int},
                         nodata::T, tsi::TSIParams) where T
    nc = size(y_raw, 2)
    rbf = rbf_kernel(tsi)
    y_interp = zeros(T, length(interp_days), nc)

    for p in 1:nc
        t_left = ones(Int, rbf.nk)

        for (ti, interp_day) in enumerate(interp_days)
            sum_yw = zeros(Float64, rbf.nk)   # reset per interpolation date (bug fix)
            sum_w = zeros(Float64, rbf.nk)

            for k in 1:rbf.nk
                for traw in t_left[k]:length(raw_days)
                    raw_day = raw_days[traw]
                    if interp_day - raw_day > rbf.max_ce[k]
                        t_left[k] = traw
                        continue
                    elseif raw_day - interp_day > rbf.max_ce[k]
                        break
                    elseif y_raw[traw, p] != nodata
                        idx = raw_day - interp_day + rbf.Δt_max + 1
                        sum_yw[k] += y_raw[traw, p] * rbf.kernel[k][idx]
                        sum_w[k] += rbf.kernel[k][idx]
                    end
                end
            end

            sum_kd = 0.0
            sum_d = 0.0
            for k in 1:rbf.nk
                if sum_w[k] > 0
                    sum_kd += sum_yw[k] / rbf.max_w[k]
                    sum_d += sum_w[k] / rbf.max_w[k]
                end
            end
            y_interp[ti, p] = sum_d > 0 ? sum_kd / sum_d : nodata
        end
    end
    return y_interp
end

scratch = length(ARGS) >= 1 ? ARGS[1] : @__DIR__
raw = readlines(joinpath(scratch, "rbf_input.csv"))
raw_days = Int[]
raw_values = Float64[]
for line in raw
    day, value = split(line, ",")
    push!(raw_days, parse(Int, day))
    push!(raw_values, parse(Float64, value))
end
interp_days = [parse(Int, l) for l in readlines(joinpath(scratch, "rbf_targets.csv"))]

params = TSIParams((8, 16, 32), 0.995)
out = interpolate_rbf(raw_days, reshape(raw_values, (length(raw_values), 1)), interp_days,
                      -9999.0, params)

open(joinpath(scratch, "rbf_julia_out.csv"), "w") do io
    for v in out[:, 1]
        println(io, v)
    end
end
println("wrote ", length(out), " interpolated values")
