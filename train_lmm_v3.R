#!/usr/bin/env Rscript
# Conventional LMM baseline for lmmnnDyn simulation V3 (CSV datasets).
# Fixed: alpha0 + x'beta0 + (alpha1 + x'beta1)*t
# Random: correlated subject-specific intercept and slope; Gaussian errors.
# Training-only ML; validation/test outcomes never enter estimation.
# Warm prediction manually conditions on NEW test subject's available history.
# Rscript train_lmm_v3.R --data data_v3/N500_basis-linear/rep000

parse_args <- function(args) {
  out <- list(data=NULL, output=NULL, output_root="results_v3/lmm",
              save_predictions=FALSE)
  i <- 1L
  while (i <= length(args)) {
    key <- args[i]
    if (key == "--help") {
      cat("Rscript train_lmm_v3.R --data <CSV dataset directory> [--output <dir>] [--output-root <dir>] [--save-predictions]\n")
      quit(status=0L)
    }
    if (key == "--save-predictions") {
      out$save_predictions <- TRUE
      i <- i+1L
      next
    }
    if (!key %in% c("--data", "--output", "--output-root") || i == length(args))
      stop("Unknown flag or missing value: ", key)
    out[[gsub("-", "_", substring(key, 3))]] <- args[i+1L]
    i <- i+2L
  }
  if (is.null(out$data)) stop("--data is required; pass a V3 CSV dataset directory")
  out
}

basis_matrix <- function(t, kind) {
  h <- switch(kind,
              linear=t,
              plateau=-expm1(-4*t),
              relapse={ z <- 8*t/3; z*exp(1-z) },
              stop("Unknown basis: ", kind))
  cbind(1, h)
}

get_split <- function(s, o, split, xcols) {
  S <- s[s$split == split, , drop=FALSE]
  S <- S[order(S$subject), , drop=FALSE]
  O <- o[o$split == split, , drop=FALSE]
  O <- O[order(O$subject, O$t), , drop=FALSE]
  n <- nrow(S)
  if (!n || anyDuplicated(S$subject) || !identical(as.integer(S$subject), seq_len(n)-1L))
    stop("Unexpected subject identifiers in ", split)
  ids <- match(O$subject, S$subject)
  if (anyNA(ids) || anyNA(S$m) || any(S$m < 1) ||
      !all(tabulate(ids, nbins=n) == S$m))
    stop("Mismatched observation counts in ", split)
  if (!all(is.finite(as.matrix(S[, xcols, drop=FALSE]))) ||
      !all(is.finite(O$t)) || !all(is.finite(O$y)) ||
      any(O$t < 0 | O$t > 1))
    stop("Nonfinite or out-of-range input: ", split)
  list(subjects=S, observations=O, ids=ids,
       groups=base::split(seq_len(nrow(O)), factor(ids, levels=seq_len(n))))
}

make_features <- function(S, ids, t, xcols, center, scale) {
  x <- sweep(sweep(as.matrix(S[ids, xcols, drop=FALSE]), 2, center, "-"),
             2, scale, "/")
  colnames(x) <- xcols
  data.frame(t=t, x, subject=factor(S$subject[ids]), check.names=FALSE)
}

fit_lmm <- function(formula, df) {
  attempts <- list()
  candidates <- list()
  specs <- list(list(name="bobyqa", control=list(maxfun=200000)),
                list(name="nloptwrap", control=list(maxeval=200000)))
  for (spec in specs) {
    ws <- character()
    obj <- tryCatch(
      withCallingHandlers(
        lme4::lmer(formula, data=df, REML=FALSE, na.action=na.fail,
                   control=lme4::lmerControl(optimizer=spec$name,
                     optCtrl=spec$control, check.rankX="stop.deficient")),
        warning=function(w) {ws <<- c(ws, conditionMessage(w)); invokeRestart("muffleWarning")}),
      error=function(e) e)
    if (inherits(obj, "error")) {
      attempts[[length(attempts)+1L]] <- list(optimizer=spec$name, success=FALSE,
                                             error=conditionMessage(obj), warnings=ws)
      next
    }
    conv <- obj@optinfo$conv
    msg <- as.character(conv$lme4$messages)
    # Singular fits are valid ML boundary solutions. Only non-boundary
    # convergence messages and nonzero optimizer exit codes cause a retry.
    other <- msg[!grepl("boundary.*singular", msg, ignore.case=TRUE)]
    opt_ok <- is.null(conv$opt) || all(unlist(conv$opt)==0)
    ll <- as.numeric(logLik(obj))
    success <- opt_ok && !length(other) && is.finite(ll)
    attempts[[length(attempts)+1L]] <- list(optimizer=spec$name, success=success,
      log_likelihood=ll, singular=lme4::isSingular(obj), messages=msg, warnings=ws)
    if (success) {
      candidates[[length(candidates)+1L]] <- obj
      # First converged fit is enough. Second optimizer is a fallback.
      break
    }
  }
  if (!length(candidates))
    stop("LMM failed convergence: ", jsonlite::toJSON(attempts, auto_unbox=TRUE))
  list(fit=candidates[[1]], attempts=attempts)
}

fixed_coefficients <- function(fit, S, xcols, center, scale) {
  ids <- seq_len(nrow(S))
  # Fixed-effects-only predictions at t=0 and 1 recover intercept/slope.
  f0 <- as.numeric(predict(fit, newdata=make_features(S, ids, rep(0,length(ids)),
              xcols, center, scale), re.form=NA, allow.new.levels=TRUE))
  f1 <- as.numeric(predict(fit, newdata=make_features(S, ids, rep(1,length(ids)),
              xcols, center, scale), re.form=NA, allow.new.levels=TRUE))
  ans <- cbind(f0, f1-f0)
  if (!all(is.finite(ans))) stop("Nonfinite fixed predictions")
  ans
}

evaluate_dynamic <- function(f, D, sigma2, basis, test, targets, truth) {
  if (!is.finite(sigma2) || sigma2 <= 0 || !all(is.finite(D)) ||
      min(eigen(D, symmetric=TRUE, only.values=TRUE)$values) < -1e-9)
    stop("Invalid covariance estimates")
  O <- test$observations
  Pobs <- basis(O$t)
  n <- nrow(f)
  settings <- c("cold", "warm_025", "warm_050")
  cutoff <- c(NA_real_, .25, .5)
  res <- list()
  for (k in seq_along(settings)) {
    mask <- if (is.na(cutoff[k])) rep(TRUE, length(targets)) else targets > cutoff[k]
    Pt <- basis(targets[mask])
    pred <- f %*% t(Pt)
    counts <- integer(n)
    if (!is.na(cutoff[k])) {
      for (i in seq_len(n)) {
        ix <- test$groups[[i]]
        ix <- ix[O$t[ix] <= cutoff[k]]
        counts[i] <- length(ix)
        if (!length(ix)) next
        P <- Pobs[ix, , drop=FALSE]
        r <- O$y[ix] - drop(P %*% f[i,])
        V <- P %*% D %*% t(P) + sigma2 * diag(nrow(P))
        # Use V rather than D^{-1}: works even if the fit is singular.
        C <- chol(V)
        alpha <- backsolve(C, forwardsolve(t(C), r))
        bhat <- D %*% t(P) %*% alpha
        pred[i,] <- pred[i,] + drop(Pt %*% bhat)
      }
    }
    err <- (pred-truth[, mask, drop=FALSE])^2
    res[[settings[k]]] <- list(pred=pred, targets=targets[mask],
      subject_mse=rowMeans(err), mse=mean(err), n_subjects=n,
      n_targets=sum(mask), n_pairs=length(err),
      n_zero_history=sum(counts==0L), mean_history=mean(counts))
  }
  res
}

main <- function(args) {
  if (!requireNamespace("lme4", quietly=TRUE) ||
      !requireNamespace("jsonlite", quietly=TRUE))
    stop("Install required packages: install.packages(c('lme4','jsonlite'))")
  if (!dir.exists(args$data)) stop("CSV dataset directory not found: ", args$data)
  read <- function(name) read.csv(file.path(args$data,name), check.names=FALSE)
  s <- read("subjects.csv")
  o <- read("observations.csv")
  meta <- jsonlite::fromJSON(file.path(args$data, "meta.json"))
  sc <- meta$scenario
  rep_id <- as.integer(meta$rep)
  out <- if (is.null(args$output)) file.path(args$output_root, sc$name,
          sprintf("rep%03d", rep_id)) else args$output
  if (file.exists(file.path(out,"metrics.json")) ||
      file.exists(file.path(out,"model.rds")))
    stop("Existing LMM result: ", out, "; choose a new --output path")
  xcols <- grep("^x[0-9]+$", names(s), value=TRUE)
  xcols <- xcols[order(as.integer(sub("^x","",xcols)))]
  if (length(xcols) != 100L) stop("Expected 100 baseline covariates in V3")
  tr <- get_split(s,o,"train",xcols)
  nt <- nrow(tr$subjects)
  if (nt != sc$n_train) stop("Training sample size mismatch")

  # Same training-subject standardization convention as FixedEffectNet (ddof=0).
  x <- as.matrix(tr$subjects[, xcols, drop=FALSE])
  center <- colMeans(x)
  scale <- sqrt(colMeans(sweep(x,2,center,"-")^2))
  scale[scale < 1e-10] <- 1
  df <- make_features(tr$subjects,tr$ids,tr$observations$t,xcols,center,scale)
  df$y <- tr$observations$y
  formula <- as.formula(paste0("y ~ (", paste(xcols, collapse=" + "),
                               ") * t + (1 + t | subject)"))
  fitted <- fit_lmm(formula, df)
  fit <- fitted$fit
  if (length(lme4::fixef(fit)) != 2L*(length(xcols)+1L))
    stop("Unexpected number of fixed effects")
  D <- as.matrix(lme4::VarCorr(fit)$subject)[c("(Intercept)","t"),c("(Intercept)","t"),drop=FALSE]
  sigma2 <- stats::sigma(fit)^2
  singular <- lme4::isSingular(fit)
  if (singular) message("WARNING: singular covariance; retaining converged boundary solution.")

  # Only now use independent test data / simulation truth.
  test <- get_split(s,o,"test",xcols)
  T <- read("test_targets.csv")
  T <- T[order(T$subject,T$t), , drop=FALSE]
  targets <- as.numeric(meta$targets)
  n <- nrow(test$subjects)
  G <- length(targets)
  if (nrow(T) != n*G || !all(T$subject == rep(test$subjects$subject, each=G)) ||
      !all(abs(T$t - rep(targets,n)) < 1e-12) || !all(is.finite(T$X_true)))
    stop("Unexpected latent test target layout")
  truth <- matrix(T$X_true,nrow=n,ncol=G,byrow=TRUE)
  true_f <- as.matrix(test$subjects[,c("f0_1","f0_2")])
  true_D <- as.matrix(meta$D)
  true_sigma2 <- as.numeric(meta$sigma2)
  true <- function(t) basis_matrix(t,sc$basis)
  fitted_basis <- function(t) basis_matrix(t,"linear")
  fixed <- fixed_coefficients(fit,test$subjects,xcols,center,scale)
  result <- evaluate_dynamic(fixed,D,sigma2,fitted_basis,test,targets,truth)
  oracle <- evaluate_dynamic(true_f,true_D,true_sigma2,true,test,targets,truth)
  rows <- do.call(rbind,lapply(names(result),function(setting) {
    a <- result[[setting]]; b <- oracle[[setting]]
    delta <- a$subject_mse-b$subject_mse
    data.frame(scenario=sc$name,rep=rep_id,n_train=nt,true_basis=sc$basis,
      method="lmm",version="original",setting=setting,history_used=setting!="cold",
      mse=a$mse,oracle_mse=b$mse,excess_mse=mean(delta),
      paired_mc_se=if (n>1) sd(delta)/sqrt(n) else NA_real_,
      n_subjects=a$n_subjects,n_targets=a$n_targets,n_pairs=a$n_pairs,
      n_zero_history=a$n_zero_history,mean_history=a$mean_history)
  }))
  grid <- seq(0,1,length.out=meta$truth_grid_size)
  P <- true(grid); Q <- fitted_basis(grid)
  w <- rep(1,length(grid)); w[c(1,length(w))] <- .5
  A <- qr.solve(Q*sqrt(w),P*sqrt(w))
  Dstar <- A %*% true_D %*% t(A)
  kernel_rmse <- sqrt(mean((Q%*%D%*%t(Q)-P%*%true_D%*%t(P))^2))
  fixed_rmse <- sqrt(mean((fixed%*%t(Q)-true_f%*%t(P))^2))
  d_error <- norm(D-Dstar,type="F")
  eig <- eigen(D,symmetric=TRUE,only.values=TRUE)$values
  stats <- list(method="lmm",version="original",scenario=sc$name,rep=rep_id,
    n_train=nt,n_val=sum(s$split=="val"),n_test=n,fit_basis="linear",
    dgp_basis_for_evaluation=sc$basis,estimation="ML",validation_used_for_estimation=FALSE,
    n_fixed_parameters=length(lme4::fixef(fit)),n_covariance_parameters=4L,
    log_likelihood=as.numeric(logLik(fit)),singular=singular,optimization=fitted$attempts,
    estimated_D=unname(D),estimated_sigma2=sigma2,D_projected=unname(Dstar),
    sigma2_true=true_sigma2,D_frobenius_error=d_error,
    D_relative_error=d_error/norm(Dstar,type="F"),sigma2_abs_error=abs(sigma2-true_sigma2),
    min_eigenvalue=min(eig),trace_ratio=sum(diag(D))/sum(diag(Dstar)),
    random_effect_kernel_rmse=kernel_rmse,test_fixed_trajectory_rmse=fixed_rmse,
    prediction=rows)
  dir.create(out,recursive=TRUE,showWarnings=FALSE)
  write.csv(rows,file.path(out,"prediction_metrics.csv"),row.names=FALSE)
  beta <- lme4::fixef(fit)
  write.csv(data.frame(term=names(beta),estimate=as.numeric(beta)),
            file.path(out,"fixed_effects.csv"),row.names=FALSE)
  saveRDS(list(model=fit,xcols=xcols,input_mean=center,input_std=scale,
               fit_basis="linear",estimation="ML"),file.path(out,"model.rds"))
  if (args$save_predictions) {
    pred <- do.call(rbind,lapply(names(result),function(k) {
      a <- result[[k]]
      data.frame(setting=k,subject=rep(test$subjects$subject,each=length(a$targets)),
          t=rep(a$targets,n),prediction=as.vector(t(a$pred)))
    }))
    write.csv(pred,file.path(out,"predictions.csv"),row.names=FALSE)
  }
  jsonlite::write_json(stats,file.path(out,"metrics.json"),auto_unbox=TRUE,
                       pretty=TRUE,digits=NA,na="null")
  print(rows[,c("setting","mse","oracle_mse","excess_mse")],row.names=FALSE)
  cat("Estimated D:\n"); print(D)
  cat("Projected true D:\n"); print(Dstar)
  cat(sprintf("sigma2=%.6f | Fixed RMSE=%.6f | RE kernel RMSE=%.6f | Singular=%s\n",
      sigma2,fixed_rmse,kernel_rmse,singular))
  cat("Saved to ",out,"\n",sep="")
}

if (sys.nframe() == 0L) main(parse_args(commandArgs(trailingOnly=TRUE)))
