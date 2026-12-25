#!/usr/bin/env Rscript
# Genuine R Bioconductor baselines (edgeR 4.8.2, limma, ashr 2.2.63, DESeq2 1.50.2)
# Batch runner: invoked in a single R session via pure-ASCII relative paths from project root.

suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
  library(ashr)
  library(BiocParallel)
})

# Mandatory Windows R serial execution rule (avoid socket exhaustion)
BiocParallel::register(BiocParallel::SerialParam())

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript --vanilla scripts/v40_run_edger_baselines.R <manifest_csv>")
}
manifest_path <- args[1]
manifest <- read.csv(manifest_path, stringsAsFactors = FALSE)
if (!"mode" %in% names(manifest)) manifest$mode <- "benchmark"
manifest$mode[is.na(manifest$mode) | manifest$mode == ""] <- "benchmark"
if (!all(manifest$mode %in% c("benchmark", "s3"))) {
  stop("Manifest mode must be 'benchmark' or 's3'.")
}
if (!"run_deseq2" %in% names(manifest)) manifest$run_deseq2 <- 0L
pkgs <- c("edgeR", "limma", "ashr", "BiocParallel")
if (any(manifest$run_deseq2 == 1L)) {
  if (!requireNamespace("DESeq2", quietly = TRUE)) stop("DESeq2 is required")
  pkgs <- c(pkgs, "DESeq2")
}
cat("[R]", R.version.string, paste(pkgs, vapply(pkgs, function(p)
  as.character(packageVersion(p)), character(1)), collapse = ", "), "\n")

yanai_tau_mat <- function(Rmat) {
  # Rmat: G x K non-negative rates
  K <- ncol(Rmat)
  mx <- apply(Rmat, 1, max)
  sm <- rowSums(Rmat)
  tau <- ifelse(mx > 0, pmin(1, pmax(0, (K - sm / mx) / (K - 1))), NA_real_)
  return(tau)
}

frechet_delta_se_and_p <- function(R0, R1, V0, V1, df_vec) {
  # Evaluate Yanai gradient at each stratum's fitted rates -> Delta-method SE for tau(R1) - tau(R0)
  K <- ncol(R0)
  G <- nrow(R0)
  grad_var <- function(R, V) {
    mx_idx <- max.col(R, ties.method = "first")
    mx_val <- R[cbind(seq_len(G), mx_idx)]
    ratios <- R / pmax(mx_val, 1e-15)
    W <- -ratios / (K - 1)
    W[cbind(seq_len(G), mx_idx)] <- 0
    W[cbind(seq_len(G), mx_idx)] <- -rowSums(W)
    rowSums((W^2) * V)
  }
  v_t0 <- grad_var(R0, V0)
  v_t1 <- grad_var(R1, V1)
  se <- sqrt(pmax(v_t0 + v_t1, 1e-12))
  dtau <- yanai_tau_mat(R1) - yanai_tau_mat(R0)
  pval <- 2 * pt(-abs(dtau) / se, df = pmax(df_vec, 2))
  tcrit <- qt(0.975, df = pmax(df_vec, 2))
  list(
    se = se,
    pval = pval,
    ci_lo = pmax(-1, dtau - tcrit * se),
    ci_hi = pmin(1, dtau + tcrit * se)
  )
}

log_complement_delta <- function(R0, R1, V0, V1, df_vec) {
  # M2c: the test uses u = -log(1 - tau). The interval stays on the delta-tau scale.
  arm <- function(R, V) {
    tau <- yanai_tau_mat(R)
    dom <- cbind(seq_len(nrow(R)), max.col(R, ties.method = "first"))
    off <- R / R[dom]
    off[dom] <- 0
    # Gradient with respect to log rates. Only the test statistic clips 1 - tau.
    grad <- -off / pmax(rowSums(off), 1e-6)
    grad[dom] <- 1
    var_u <- pmax(rowSums(grad^2 * V), 1e-12)
    list(tau = tau, u = -log(pmax(1 - tau, 0.005)),
         var_u = var_u, se_tau = (1 - tau) * sqrt(var_u))
  }
  a0 <- arm(R0, V0)
  a1 <- arm(R1, V1)
  df <- pmax(df_vec, 2)
  se_u <- sqrt(pmax(a0$var_u + a1$var_u, 1e-12))
  dtau <- a1$tau - a0$tau
  half_width <- qt(0.975, df = df) * sqrt(a0$se_tau^2 + a1$se_tau^2)
  list(
    pval = 2 * pt(-abs(a1$u - a0$u) / se_u, df = df),
    ci_lo = pmax(-1, dtau - half_width),
    ci_hi = pmin(1, dtau + half_width)
  )
}

classify_4way_R <- function(R0, R1, swap_tau_min = 0.35, swap_delta_cap = 0.12) {
  R0 <- pmax(R0, 1e-15)
  R1 <- pmax(R1, 1e-15)
  G <- nrow(R0)
  tau0 <- yanai_tau_mat(R0)
  tau1 <- yanai_tau_mat(R1)
  dtau <- tau1 - tau0
  k0 <- max.col(R0, ties.method = "first")
  k1 <- max.col(R1, ties.method = "first")

  lamA <- R0
  lamA[cbind(seq_len(G), k0)] <- R1[cbind(seq_len(G), k0)]
  lamB <- R1
  lamB[cbind(seq_len(G), k0)] <- R0[cbind(seq_len(G), k0)]
  tauA <- yanai_tau_mat(lamA)
  tauB <- yanai_tau_mat(lamB)
  dtau_dom <- 0.5 * ((tauA - tau0) + (tau1 - tauB))
  dtau_off <- 0.5 * ((tauB - tau0) + (tau1 - tauA))

  swap_lo <- (log(R1[cbind(seq_len(G), k1)]) - log(R1[cbind(seq_len(G), k0)])) -
             (log(R0[cbind(seq_len(G), k1)]) - log(R0[cbind(seq_len(G), k0)]))
  is_swap <- (k1 != k0) & (pmin(tau0, tau1) >= swap_tau_min) &
             (swap_lo > log(2.0)) & (abs(dtau) <= swap_delta_cap)

  mech <- ifelse(
    !is.finite(dtau), "NA",
    ifelse(is_swap, "H1d_Dominant_Lineage_Swap",
    ifelse(dtau > 0, "H1c_Subacute_NeoSpecialization",
    ifelse(abs(dtau_off) >= abs(dtau_dom), "H1a_Ectopic_Spillover_Gain",
           "H1b_Dominant_Lineage_Loss")))
  )
  mech
}

run_one_dataset <- function(counts_csv, meta_csv, out_csv, run_deseq2, mode) {
  t0_wall <- proc.time()[3]
  meta <- read.csv(meta_csv, colClasses = "character")
  Y_df <- read.csv(counts_csv, check.names = FALSE, row.names = 1)
  Y <- as.matrix(Y_df)
  required <- c("sample_id", "lineage", "time", "donor", "library_size")
  if (!all(required %in% names(meta)) || anyNA(meta[required]) ||
      any(meta[required] == "") || anyDuplicated(meta$sample_id) ||
      !identical(colnames(Y), meta$sample_id)) {
    stop("Invalid metadata or sample IDs do not match count columns in order: ", meta_csv)
  }
  if (!is.numeric(Y) || any(!is.finite(Y)) || any(Y < 0 | Y > .Machine$integer.max | Y != floor(Y))) {
    stop("Expected finite, nonnegative integer counts: ", counts_csv)
  }
  storage.mode(Y) <- "integer"
  gene_ids <- rownames(Y)
  G <- nrow(Y)

  lin_levels <- sort(unique(meta$lineage))
  K <- length(lin_levels)
  lin <- factor(meta$lineage, levels = lin_levels)
  tm <- factor(meta$time, levels = c("t0", "t1"))
  don <- factor(meta$donor, levels = unique(meta$donor))
  lib <- as.numeric(meta$library_size)
  if (K < 2L || anyNA(tm) || any(!is.finite(lib) | lib <= 0) ||
      any(table(don, lin) != 1L) || any(rowSums(table(don, tm) > 0L) != 1L) ||
      any(colSums(table(don, tm) > 0L) < 2L)) {
    stop("Expected positive libraries and complete, independent donor blocks in both arms: ", meta_csv)
  }

  # Filter genes matching ChronoSpec observability (>=15 total UMI and >=1 in each arm)
  tot0 <- rowSums(Y[, tm == "t0", drop = FALSE])
  tot1 <- rowSums(Y[, tm == "t1", drop = FALSE])
  obs_mask <- ((tot0 + tot1) >= 15L) & (tot0 >= 1L) & (tot1 >= 1L)

  Y_obs <- Y[obs_mask, , drop = FALSE]
  G_obs <- nrow(Y_obs)

  y <- DGEList(counts = Y_obs, lib.size = lib)

  # Donors are nested within arms. Their indicators already span the time main effect.
  M_don <- model.matrix(~ 0 + don)
  M_lin <- model.matrix(~ lin)[, -1, drop = FALSE]
  M_int <- M_lin * as.numeric(tm == "t1")
  colnames(M_int) <- paste0(colnames(M_lin), ":t1")
  rownames(M_don) <- rownames(M_lin) <- rownames(M_int) <- meta$sample_id
  design_blk <- cbind(M_don, M_lin, M_int)
  if (qr(design_blk)$rank != ncol(design_blk)) {
    stop(sprintf("Rank-deficient design_blk: rank=%d ncol=%d", qr(design_blk)$rank, ncol(design_blk)))
  }
  y_blk <- estimateDisp(y, design_blk, robust = TRUE)

  # --- M2: Simplest edgeR shrunk-rate plug-in Yanai tau (glmFit prior.count=2) ---
  grp_levels <- c(paste0(lin_levels, "__t0"), paste0(lin_levels, "__t1"))
  grp <- factor(paste0(meta$lineage, "__", meta$time), levels = grp_levels)
  design_cell <- model.matrix(~ 0 + grp)
  colnames(design_cell) <- grp_levels
  if (qr(design_cell)$rank != ncol(design_cell)) {
    stop("Rank-deficient design_cell!")
  }

  fit_p2 <- edgeR::glmFit(y_blk, design_cell, prior.count = 2)
  # coefficients are natural-log relative expression rates (offset = log(lib.size))
  R0_m2 <- exp(fit_p2$coefficients[, seq_len(K), drop = FALSE])
  m2_tau0 <- yanai_tau_mat(R0_m2)
  if (mode == "s3") {
    # One already aggregated flat or macro input per row. Keep the M2 observation mask.
    out <- data.frame(gene = gene_ids, m2_tau0 = NA_real_)
    out$m2_tau0[obs_mask] <- m2_tau0
    write.csv(out, out_csv, row.names = FALSE)
    cat(sprintf("[R] %s | s3 K=%d obs=%d/%d | %.2fs\n",
                basename(out_csv), K, G_obs, G, proc.time()[3] - t0_wall))
    return(invisible(NULL))
  }
  R1_m2 <- exp(fit_p2$coefficients[, (K + 1L):(2L * K), drop = FALSE])
  m2_tau1 <- yanai_tau_mat(R1_m2)
  m2_dtau <- m2_tau1 - m2_tau0
  m2_mech <- classify_4way_R(R0_m2, R1_m2)

  # --- M4a: edgeR-QLF unblocked (~ lin * tm) ---
  design_int <- model.matrix(~ lin * tm)
  if (qr(design_int)$rank != ncol(design_int)) {
    stop("Rank-deficient design_int!")
  }
  y_int <- estimateDisp(y, design_int, robust = TRUE)
  fit_ql <- glmQLFit(y_int, design_int, robust = TRUE)
  idx_int <- grep(":", colnames(design_int))
  qlf_unblk <- glmQLFTest(fit_ql, coef = idx_int)
  m4a_pval <- qlf_unblk$table$PValue

  # --- M4b: edgeR-QLF donor-blocked (~ 0 + don + lin_nonref + lin_nonref:tm1) ---
  fit_blk <- glmQLFit(y_blk, design_blk, robust = TRUE)
  idx_blk_int <- (ncol(M_don) + ncol(M_lin) + 1L):ncol(design_blk)
  qlf_blk <- glmQLFTest(fit_blk, coef = idx_blk_int)
  m4b_pval <- qlf_blk$table$PValue

  # Diagonal log-rate variance approximation using blocked NB dispersion and QL moderation.
  disp_g <- y_blk$tagwise.dispersion
  s2_post <- fit_blk$s2.post
  df_tot <- qlf_blk$df.total
  if (is.null(df_tot) || length(df_tot) == 0L) {
    df_tot <- fit_blk$df.prior + fit_blk$df.residual.adj
  }
  V0_edgeR <- matrix(0, nrow = G_obs, ncol = K)
  V1_edgeR <- matrix(0, nrow = G_obs, ncol = K)
  for (ki in seq_len(K)) {
    c0 <- which(lin == lin_levels[ki] & tm == "t0")
    c1 <- which(lin == lin_levels[ki] & tm == "t1")
    mu0_mat <- outer(R0_m2[, ki], lib[c0])
    mu1_mat <- outer(R1_m2[, ki], lib[c1])
    I0 <- rowSums(mu0_mat / (1 + disp_g * mu0_mat))
    I1 <- rowSums(mu1_mat / (1 + disp_g * mu1_mat))
    V0_edgeR[, ki] <- s2_post / pmax(I0, 1e-6)
    V1_edgeR[, ki] <- s2_post / pmax(I1, 1e-6)
  }
  m2a_inf <- frechet_delta_se_and_p(R0_m2, R1_m2, V0_edgeR, V1_edgeR, df_tot)
  m2c_inf <- log_complement_delta(R0_m2, R1_m2, V0_edgeR, V1_edgeR, df_tot)

  # M2b: refit all lineage rates per arm and fold, holding the blocked dispersion fixed.
  jackknife_tau <- function(arm) {
    donors <- unique(don[tm == arm])
    jk <- matrix(NA_real_, nrow = G_obs, ncol = length(donors))
    for (di in seq_along(donors)) {
      keep_cols <- which(tm == arm & don != donors[di])
      design_k <- model.matrix(~ 0 + lin, data = data.frame(lin = lin[keep_cols]))
      fit_k <- edgeR::glmFit(y_blk[, keep_cols], design_k, dispersion = disp_g, prior.count = 2)
      jk[, di] <- yanai_tau_mat(exp(fit_k$coefficients))
    }
    jk
  }
  jk_tau0 <- jackknife_tau("t0")
  jk_tau1 <- jackknife_tau("t1")
  D0 <- ncol(jk_tau0)
  D1 <- ncol(jk_tau1)
  var_jk0 <- ((D0 - 1) / D0) * rowSums((jk_tau0 - rowMeans(jk_tau0))^2)
  var_jk1 <- ((D1 - 1) / D1) * rowSums((jk_tau1 - rowMeans(jk_tau1))^2)
  m2b_se <- sqrt(pmax(var_jk0 + var_jk1, 1e-12))
  df_jk <- max(D0 + D1 - 2L, 2L)
  m2b_pval <- 2 * pt(-abs(m2_dtau) / m2b_se, df = df_jk)
  t_jk <- qt(0.975, df = df_jk)
  m2b_ci_lo <- pmax(-1, m2_dtau - t_jk * m2b_se)
  m2b_ci_hi <- pmin(1, m2_dtau + t_jk * m2b_se)

  # --- M3: Strongest off-the-shelf per-stratum edgeR + ashr EB rates + Yanai tau ---
  fit_p01 <- glmFit(y_blk, design_cell, prior.count = 0.125)
  eta0_raw <- fit_p01$coefficients[, seq_len(K), drop = FALSE]
  eta1_raw <- fit_p01$coefficients[, (K + 1L):(2L * K), drop = FALSE]
  V0_p01 <- matrix(0, nrow = G_obs, ncol = K)
  V1_p01 <- matrix(0, nrow = G_obs, ncol = K)
  for (ki in seq_len(K)) {
    c0 <- which(lin == lin_levels[ki] & tm == "t0")
    c1 <- which(lin == lin_levels[ki] & tm == "t1")
    mu0_m <- outer(exp(eta0_raw[, ki]), lib[c0])
    mu1_m <- outer(exp(eta1_raw[, ki]), lib[c1])
    V0_p01[, ki] <- s2_post / pmax(rowSums(mu0_m / (1 + disp_g * mu0_m)), 1e-6)
    V1_p01[, ki] <- s2_post / pmax(rowSums(mu1_m / (1 + disp_g * mu1_m)), 1e-6)
  }

  run_ash_stratum <- function(eta_mat, V_mat) {
    invV <- 1 / pmax(V_mat, 1e-8)
    mu_g <- rowSums(eta_mat * invV) / rowSums(invV)
    dev <- eta_mat - mu_g
    se_mat <- sqrt(pmax(V_mat, 1e-8))
    ash_fit <- suppressWarnings(ashr::ash(
      betahat = as.vector(dev),
      sebetahat = as.vector(se_mat),
      mixcompdist = "normal",
      mode = 0
    ))
    pm <- matrix(ashr::get_pm(ash_fit), nrow = G_obs, ncol = K)
    psd <- matrix(ashr::get_psd(ash_fit), nrow = G_obs, ncol = K)
    list(rates = exp(mu_g + pm), post_var = psd^2)
  }
  ash0 <- run_ash_stratum(eta0_raw, V0_p01)
  ash1 <- run_ash_stratum(eta1_raw, V1_p01)
  m3_tau0 <- yanai_tau_mat(ash0$rates)
  m3_tau1 <- yanai_tau_mat(ash1$rates)
  m3_dtau <- m3_tau1 - m3_tau0
  m3_mech <- classify_4way_R(ash0$rates, ash1$rates)
  m3_inf <- frechet_delta_se_and_p(ash0$rates, ash1$rates, V0_p01, V1_p01, df_tot)
  # M3b changes only the variance input, using marginal posterior log-rate variances.
  m3b_inf <- frechet_delta_se_and_p(ash0$rates, ash1$rates, ash0$post_var, ash1$post_var, df_tot)

  # --- M4c: donor-blocked limma-voom interaction, separate cell means for tau ---
  t_voom <- proc.time()[3]
  v <- limma::voom(Y_obs, design_blk, lib.size = lib, plot = FALSE)
  fit_v <- limma::lmFit(v, design_blk)
  efit_int <- limma::eBayes(limma::contrasts.fit(fit_v, coefficients = idx_blk_int), robust = TRUE)
  m4c_pval <- efit_int$F.p.value
  fit_v_cell <- limma::lmFit(v, design_cell)
  R0_v <- 2^(fit_v_cell$coefficients[, seq_len(K), drop = FALSE])
  R1_v <- 2^(fit_v_cell$coefficients[, (K + 1L):(2L * K), drop = FALSE])
  m4c_tau0 <- yanai_tau_mat(R0_v)
  m4c_tau1 <- yanai_tau_mat(R1_v)
  m4c_dtau <- m4c_tau1 - m4c_tau0
  voom_seconds <- proc.time()[3] - t_voom

  # --- M4d: same blocked interaction, omitting only interaction columns under H0 ---
  m4d_pval <- rep(NA_real_, G_obs)
  deseq_seconds <- NA_real_
  if (run_deseq2 == 1L) {
    t_deseq <- proc.time()[3]
    coldata <- data.frame(don = don, lin = lin, tm = tm, row.names = meta$sample_id)
    stopifnot(identical(colnames(Y_obs), rownames(coldata)),
              identical(rownames(design_blk), rownames(coldata)))
    dds <- suppressMessages(DESeq2::DESeqDataSetFromMatrix(
      countData = Y_obs, colData = coldata, design = design_blk
    ))
    DESeq2::sizeFactors(dds) <- lib / exp(mean(log(lib)))
    dds <- suppressMessages(DESeq2::DESeq(
      dds, test = "LRT", full = design_blk, reduced = cbind(M_don, M_lin), quiet = TRUE
    ))
    res_d <- DESeq2::results(dds)
    stopifnot(identical(rownames(res_d), rownames(Y_obs)))
    m4d_pval <- as.numeric(res_d$pvalue)
    deseq_seconds <- proc.time()[3] - t_deseq
  }

  # Scatter back to full G genes
  out <- data.frame(
    gene = gene_ids,
    observable = obs_mask,
    m2_tau0 = NA_real_, m2_tau1 = NA_real_, m2_dtau = NA_real_,
    m2a_pval = NA_real_, m2a_qval = NA_real_, m2a_ci_lo = NA_real_, m2a_ci_hi = NA_real_,
    m2b_pval = NA_real_, m2b_qval = NA_real_, m2b_ci_lo = NA_real_, m2b_ci_hi = NA_real_,
    m2c_pval = NA_real_, m2c_qval = NA_real_, m2c_ci_lo = NA_real_, m2c_ci_hi = NA_real_,
    m2_mech = "NA",
    m3_tau0 = NA_real_, m3_tau1 = NA_real_, m3_dtau = NA_real_,
    m3_pval = NA_real_, m3_qval = NA_real_, m3_ci_lo = NA_real_, m3_ci_hi = NA_real_,
    m3b_pval = NA_real_, m3b_qval = NA_real_, m3b_ci_lo = NA_real_, m3b_ci_hi = NA_real_,
    m3_mech = "NA",
    m4a_pval = NA_real_, m4a_qval = NA_real_,
    m4b_pval = NA_real_, m4b_qval = NA_real_,
    m4c_pval = NA_real_, m4c_qval = NA_real_, m4c_tau0 = NA_real_, m4c_tau1 = NA_real_, m4c_dtau = NA_real_,
    m4d_pval = NA_real_, m4d_qval = NA_real_,
    stringsAsFactors = FALSE
  )

  idx <- which(obs_mask)
  out$m2_tau0[idx] <- m2_tau0
  out$m2_tau1[idx] <- m2_tau1
  out$m2_dtau[idx] <- m2_dtau
  out$m2a_pval[idx] <- m2a_inf$pval
  out$m2a_qval[idx] <- p.adjust(m2a_inf$pval, method = "BH")
  out$m2a_ci_lo[idx] <- m2a_inf$ci_lo
  out$m2a_ci_hi[idx] <- m2a_inf$ci_hi
  out$m2b_pval[idx] <- m2b_pval
  out$m2b_qval[idx] <- p.adjust(m2b_pval, method = "BH")
  out$m2b_ci_lo[idx] <- m2b_ci_lo
  out$m2b_ci_hi[idx] <- m2b_ci_hi
  out$m2c_pval[idx] <- m2c_inf$pval
  out$m2c_qval[idx] <- p.adjust(m2c_inf$pval, method = "BH")
  out$m2c_ci_lo[idx] <- m2c_inf$ci_lo
  out$m2c_ci_hi[idx] <- m2c_inf$ci_hi
  out$m2_mech[idx] <- m2_mech

  out$m3_tau0[idx] <- m3_tau0
  out$m3_tau1[idx] <- m3_tau1
  out$m3_dtau[idx] <- m3_dtau
  out$m3_pval[idx] <- m3_inf$pval
  out$m3_qval[idx] <- p.adjust(m3_inf$pval, method = "BH")
  out$m3_ci_lo[idx] <- m3_inf$ci_lo
  out$m3_ci_hi[idx] <- m3_inf$ci_hi
  out$m3b_pval[idx] <- m3b_inf$pval
  out$m3b_qval[idx] <- p.adjust(m3b_inf$pval, method = "BH")
  out$m3b_ci_lo[idx] <- m3b_inf$ci_lo
  out$m3b_ci_hi[idx] <- m3b_inf$ci_hi
  out$m3_mech[idx] <- m3_mech

  out$m4a_pval[idx] <- m4a_pval
  out$m4a_qval[idx] <- p.adjust(m4a_pval, method = "BH")
  out$m4b_pval[idx] <- m4b_pval
  out$m4b_qval[idx] <- p.adjust(m4b_pval, method = "BH")
  out$m4c_pval[idx] <- m4c_pval
  out$m4c_qval[idx] <- p.adjust(m4c_pval, method = "BH")
  out$m4c_tau0[idx] <- m4c_tau0
  out$m4c_tau1[idx] <- m4c_tau1
  out$m4c_dtau[idx] <- m4c_dtau
  out$m4d_pval[idx] <- m4d_pval
  if (any(is.finite(m4d_pval))) {
    out$m4d_qval[idx] <- p.adjust(m4d_pval, method = "BH")
  }

  write.csv(out, out_csv, row.names = FALSE)
  cat(sprintf("[R] %s | obs=%d/%d | M4c=%.2fs M4d=%.2fs | total=%.2fs\n",
              basename(out_csv), G_obs, G, voom_seconds, deseq_seconds, proc.time()[3] - t0_wall))
}

for (i in seq_len(nrow(manifest))) {
  run_one_dataset(
    counts_csv = manifest$counts_csv[i],
    meta_csv = manifest$meta_csv[i],
    out_csv = manifest$out_csv[i],
    run_deseq2 = manifest$run_deseq2[i],
    mode = manifest$mode[i]
  )
}
cat(sprintf("[R] Completed all %d datasets cleanly.\n", nrow(manifest)))
