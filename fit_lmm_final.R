#!/usr/bin/env Rscript
# LMM (lme4) candidate for the model comparison (run_comparison.py).
# Reuses fit_lmm(), get_split(), make_features() and fixed_coefficients() from
# train_lmm_v3.R:  y ~ (x1 + ... + xp) * t + (1 + t | subject), ML on TRAINING data.
#
# Rscript fit_lmm_final.R <dataset dir> <output dir> <train_lmm_v3.R path>
# Writes <output>/lmm_fit.json (D, sigma2, timing, diagnostics) and
#        <output>/test_fixed_coefficients.csv (n_test x 2, basis [1, t]).
# Timing (proc.time) covers model fitting and the fixed-effect computation for
# test subjects only; reading the CSV files is excluded.

args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 3L) stop("Usage: fit_lmm_final.R <data dir> <output dir> <train_lmm_v3.R>")
source(args[3])  # function definitions only (main() is guarded by sys.nframe())
for (pkg in c("lme4", "jsonlite"))
  if (!requireNamespace(pkg, quietly=TRUE)) stop("Install R package ", pkg)

data_dir <- args[1]; out <- args[2]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
read <- function(name) read.csv(file.path(data_dir, name), check.names=FALSE)
s <- read("subjects.csv")
o <- read("observations.csv")
xcols <- grep("^x[0-9]+$", names(s), value=TRUE)
xcols <- xcols[order(as.integer(sub("^x", "", xcols)))]
tr <- get_split(s, o, "train", xcols)
te <- get_split(s, o, "test", xcols)
x <- as.matrix(tr$subjects[, xcols, drop=FALSE])
center <- colMeans(x)
scale <- sqrt(colMeans(sweep(x, 2, center, "-")^2))  # ddof = 0, as for the networks
scale[scale < 1e-10] <- 1
df <- make_features(tr$subjects, tr$ids, tr$observations$t, xcols, center, scale)
df$y <- tr$observations$y
formula <- as.formula(paste0("y ~ (", paste(xcols, collapse=" + "), ") * t + (1 + t | subject)"))

t0 <- proc.time()
fitted <- fit_lmm(formula, df)
fit <- fitted$fit
D <- as.matrix(lme4::VarCorr(fit)$subject)[c("(Intercept)", "t"), c("(Intercept)", "t"), drop=FALSE]
sigma2 <- stats::sigma(fit)^2
t1 <- proc.time()
coef_test <- fixed_coefficients(fit, te$subjects, xcols, center, scale)
t2 <- proc.time()

cpu <- function(a, b) {
  d <- b - a
  sum(d[c("user.self", "sys.self")], na.rm=TRUE) + sum(d[c("user.child", "sys.child")], na.rm=TRUE)
}
write.csv(data.frame(c0=coef_test[, 1], c1=coef_test[, 2]),
          file.path(out, "test_fixed_coefficients.csv"), row.names=FALSE)
jsonlite::write_json(list(
    D=unname(D), sigma2=sigma2, singular=lme4::isSingular(fit),
    log_likelihood=as.numeric(logLik(fit)), n_fixed_parameters=length(lme4::fixef(fit)),
    optimization=fitted$attempts, lme4_version=as.character(packageVersion("lme4")),
    fit_wall_seconds=unname((t1 - t0)["elapsed"]), fit_cpu_seconds=cpu(t0, t1),
    predict_wall_seconds=unname((t2 - t1)["elapsed"]), predict_cpu_seconds=cpu(t1, t2)),
  file.path(out, "lmm_fit.json"), auto_unbox=TRUE, digits=NA, pretty=TRUE)
