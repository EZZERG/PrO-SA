#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 8) {
  stop("Usage: run_pscl_ideal.R <train_csv> <out_dir> <d> <maxiter> <burnin> <thin> <bpv> <seed>")
}

train_csv <- args[1]
out_dir <- args[2]
d_dim <- as.integer(args[3])
maxiter <- as.integer(args[4])
burnin <- as.integer(args[5])
thin <- as.integer(args[6])
bpv <- as.numeric(args[7])
seed <- as.integer(args[8])

suppressPackageStartupMessages(library(pscl))

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(seed)

cat(sprintf("[pscl::ideal] Reading %s (d=%d, maxiter=%d, burnin=%d, thin=%d, bpv=%.4g, seed=%d)\n",
            train_csv, d_dim, maxiter, burnin, thin, bpv, seed))

df <- read.csv(train_csv, row.names = 1, check.names = FALSE)
mat <- as.matrix(df)
storage.mode(mat) <- "numeric"
I_dim <- nrow(mat)
J_dim <- ncol(mat)

rc <- rollcall(
  mat,
  yea = 1,
  nay = 0,
  missing = NA,
  notInLegis = 9,
  legis.names = rownames(mat),
  vote.names = colnames(mat)
)

# Use literal default priors=NULL when bpv==0.04 (variance 25), else pass priors=list(bpv=bpv)
priors_arg <- if (abs(bpv - 0.04) < 1e-12) NULL else list(bpv = bpv)

t0 <- proc.time()[["elapsed"]]
fit <- ideal(
  rc,
  dropList = list(lop = NA),
  d = d_dim,
  maxiter = maxiter,
  burnin = burnin,
  thin = thin,
  priors = priors_arg,
  store.item = TRUE,
  verbose = FALSE
)
wall_seconds <- proc.time()[["elapsed"]] - t0

if (fit$n != I_dim || fit$m != J_dim) {
  stop(sprintf("Dimension mismatch! Expected (%d, %d), got (%d, %d)", I_dim, J_dim, fit$n, fit$m))
}
if (!identical(dimnames(fit$x)[[2]], rownames(mat))) {
  stop("Legislator ordering mismatch after pscl::ideal!")
}
if (!identical(dimnames(fit$beta)[[2]], colnames(mat))) {
  stop("Roll-call ordering mismatch after pscl::ideal!")
}

itervec <- as.integer(dimnames(fit$x)[[1]])
keep <- itervec > burnin
x_keep <- fit$x[keep, , , drop = FALSE]       # (S, I, d)
beta_keep <- fit$beta[keep, , , drop = FALSE] # (S, J, d+1): last col is Difficulty (alpha)
S_draws <- dim(x_keep)[1]

cat(sprintf("[pscl::ideal] Finished in %.2f s. Kept %d draws (iters %d..%d). dims: x=(%d,%d,%d), beta=(%d,%d,%d)\n",
            wall_seconds, S_draws, min(itervec[keep]), max(itervec[keep]),
            dim(x_keep)[1], dim(x_keep)[2], dim(x_keep)[3],
            dim(beta_keep)[1], dim(beta_keep)[2], dim(beta_keep)[3]))

# Save exact float64 binary arrays in R column-major (Fortran) order
con_x <- file(file.path(out_dir, "x_draws.bin"), "wb")
writeBin(as.double(x_keep), con_x, size = 8)
close(con_x)

con_b <- file(file.path(out_dir, "beta_draws.bin"), "wb")
writeBin(as.double(beta_keep), con_b, size = 8)
close(con_b)

con_xb <- file(file.path(out_dir, "xbar.bin"), "wb")
writeBin(as.double(fit$xbar), con_xb, size = 8)
close(con_xb)

con_bb <- file(file.path(out_dir, "betabar.bin"), "wb")
writeBin(as.double(fit$betabar), con_bb, size = 8)
close(con_bb)

# Write JSON metadata manually (zero extra R package dependencies)
meta_json <- sprintf(
  paste0(
    "{\n",
    "  \"d\": %d,\n",
    "  \"I\": %d,\n",
    "  \"J\": %d,\n",
    "  \"S\": %d,\n",
    "  \"maxiter\": %d,\n",
    "  \"burnin\": %d,\n",
    "  \"thin\": %d,\n",
    "  \"bpv\": %.12g,\n",
    "  \"item_prior_var\": %.12g,\n",
    "  \"seed\": %d,\n",
    "  \"iter_min\": %d,\n",
    "  \"iter_max\": %d,\n",
    "  \"wall_seconds\": %.6f,\n",
    "  \"pscl_version\": \"%s\",\n",
    "  \"beta_cols\": [%s]\n",
    "}\n"
  ),
  d_dim, I_dim, J_dim, S_draws,
  maxiter, burnin, thin,
  bpv, 1.0 / bpv, seed,
  min(itervec[keep]), max(itervec[keep]),
  wall_seconds,
  as.character(packageVersion("pscl")),
  paste(sprintf("\"%s\"", dimnames(fit$beta)[[3]]), collapse = ", ")
)
writeLines(meta_json, file.path(out_dir, "meta.json"))
