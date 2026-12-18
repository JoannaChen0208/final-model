#!/usr/bin/env Rscript
library(fdapace)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5L) stop('Expected input, output, grid size, mean method, cov method')
out <- args[2]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
df <- read.csv(args[1])
stopifnot(all(c('subject_id','time','y') %in% names(df)), all(is.finite(df$time)), all(is.finite(df$y)))
df <- df[order(df$subject_id, df$time), ]
groups <- split(df, df$subject_id)
Ly <- lapply(groups, function(d) d$y)
Lt <- lapply(groups, function(d) d$time)
methods <- c('Default','GCV')
stopifnot(args[4] %in% methods, args[5] %in% methods)
opts <- list(dataType='Sparse', error=TRUE, kernel='gauss', nRegGrid=as.integer(args[3]), methodSelectK=1, verbose=FALSE,
             methodBwMu=args[4], methodBwCov=args[5])
fit <- FPCA(Ly, Lt, optns=opts)
g <- fit$workGrid
stopifnot(length(fit$lambda)>=1, ncol(fit$phi)>=1, length(fit$mu)==length(g), nrow(fit$phi)==length(g), all(dim(fit$smoothedCov)==c(length(g),length(g))))
write.csv(data.frame(time=g, pooled_mean=fit$mu, phi1=fit$phi[,1]), file.path(out,'basis.csv'), row.names=FALSE)
write.table(fit$smoothedCov, file.path(out,'covariance.csv'), sep=',', row.names=FALSE, col.names=FALSE)
write.csv(data.frame(eigenvalue=fit$lambda), file.path(out,'eigenvalues.csv'), row.names=FALSE)
write.csv(data.frame(bw_mu=fit$bwMu,bw_cov=fit$bwCov,sigma2=fit$sigma2,fdapace_version=as.character(packageVersion('fdapace'))),file.path(out,'metadata.csv'),row.names=FALSE)
