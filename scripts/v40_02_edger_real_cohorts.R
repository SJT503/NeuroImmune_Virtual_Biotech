# P2-2. Run from the project root with Rscript.exe --vanilla.
suppressPackageStartupMessages(library(edgeR))
BiocParallel::register(BiocParallel::SerialParam())
stopifnot(inherits(BiocParallel::bpparam(), "SerialParam"))
options(digits = 17)
args <- commandArgs(trailingOnly = TRUE)
cache <- "scratch/v40_edger_real"
stopifnot(length(args) == 1L, args %in% c("canary", "full"))
cat("R", as.character(getRversion()), "edgeR", as.character(packageVersion("edgeR")),
    "BiocParallel SerialParam", "prior.count=2", args, "\n")
jobs <- read.csv(file.path(cache, "v40_manifest.csv"), stringsAsFactors = FALSE)
if (args == "canary") jobs <- jobs[1L, , drop = FALSE]

fit_region <- function(id) {
    prefix <- file.path(cache, paste0("v40_", id))
    meta <- read.csv(paste0(prefix, "_obs.csv"), colClasses = "character")
    x <- read.csv(paste0(prefix, "_counts.csv"), check.names = FALSE, row.names = 1,
                  na.strings = NULL, colClasses = c("character", rep("integer", nrow(meta))))
    Y <- as.matrix(x)
    stopifnot(identical(colnames(Y), meta$sample_id), all(Y >= 0),
              all(colSums(Y) == as.numeric(meta$library_size)),
              !anyDuplicated(meta[c("donor", "phase", "lineage")]))
    # One coefficient per donor, plus K-1 lineage contrasts specific to each phase.
    # The phase intercept is already in the span of the nested donor indicators.
    phases <- unique(meta$phase)
    donor <- factor(meta$donor)
    lineage <- factor(meta$lineage)
    K <- nlevels(lineage)
    stopifnot(K >= 2, all(rowSums(table(donor, meta$phase) > 0) == 1),
              all(table(meta$phase, lineage) > 0))
    D <- model.matrix(~ 0 + donor)
    L <- model.matrix(~ 0 + lineage)[, -1, drop = FALSE]
    blocks <- lapply(phases, function(p) L * (meta$phase == p))
    design <- do.call(cbind, c(list(D), blocks))
    colnames(design) <- make.unique(colnames(design))
    rownames(design) <- meta$sample_id
    stopifnot(qr(design)$rank == ncol(design), nrow(design) > ncol(design))
    totals <- vapply(phases, function(p) rowSums(Y[, meta$phase == p, drop=FALSE]),
                     numeric(nrow(Y)))
    keep <- which(rowSums(Y) >= 15L)
    if (args == "canary") keep <- head(keep, 250L)
    # Use the same original library exposures as the P2-1 rates, even after filtering.
    y <- edgeR::DGEList(Y[keep, , drop = FALSE], lib.size = colSums(Y))
    # Cox-Reid common dispersion per region. Only the nuisance dispersion uses
    # edgeR's abundance-stratified subset. Fit all eligible genes below.
    y <- edgeR::estimateGLMCommonDisp(y, design, method = "CoxReid", subset = 1000L)
    stopifnot(is.finite(y$common.dispersion), y$common.dispersion >= 0)
    fit <- edgeR::glmFit(y, design, prior.count = 2)
    stopifnot(!any(fit$failed), all(is.finite(fit$coefficients)))
    # Yanai tau is invariant to the donor-specific multiplicative factor. The
    # reference lineage has log relative rate zero in every phase.
    out <- data.frame(gene = rownames(Y), check.names = FALSE)
    for (i in seq_along(phases)) {
        j <- ncol(D) + (i - 1L) * (K - 1L) + seq_len(K - 1L)
        eta <- cbind(0, fit$coefficients[, j, drop = FALSE])
        peak <- do.call(pmax, as.data.frame(eta))
        tau <- rowSums(1 - exp(eta - peak)) / (K - 1L)
        stopifnot(all(is.finite(tau)), all(tau >= 0 & tau <= 1 + 1e-12))
        v <- rep(NA_real_, nrow(Y))
        v[keep] <- tau
        v[totals[, i] < 15L] <- NA_real_
        out[[phases[i]]] <- v
    }
    file <- if (args == "canary") file.path(cache, "v40_canary.csv") else paste0(prefix, "_tau.csv")
    write.csv(out, file, row.names = FALSE, na = "")
    cat(id, "genes_fit", length(keep), "K", K, "donors", ncol(D),
        "design_rank", qr(design)$rank, "residual_df", nrow(design)-ncol(design),
        "common_dispersion", y$common.dispersion, "phases", paste(phases, collapse=","), "\n")
    flush(stdout())
}
for (id in jobs$id) fit_region(id)
