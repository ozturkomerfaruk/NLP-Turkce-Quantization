# EuroLLM-9B: prespecified, pair-weighted CR2 inference for 16 TurBLiMP categories.
suppressPackageStartupMessages(library(clubSandwich))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript analyze_eurollm_9b.R pair_input.csv output_dir")
d <- read.csv(args[1], stringsAsFactors = FALSE, check.names = FALSE)
out <- args[2]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
stopifnot(nrow(d) == 15150L, !anyDuplicated(d$pair_id), length(unique(d$category)) == 16L,
          sum(d$in_previous_four) == 3662L)
methods <- c("mean", "total")
precisions <- c("fp16", "int8", "nf4")
categories <- unique(d$category)
margin <- .01

decision <- function(p, m, data = d) data[[paste(p, m, "decision", sep = "_")]]
correct <- function(p, m, data = d) as.integer(decision(p, m, data) == 1L)
effect <- function(p, m, data = d) correct(p, m, data) - correct("fp16", m, data)
macro <- function(y, cat) mean(tapply(y, cat, mean))

scalar <- function(y, cluster, level = .95) {
  estimate <- mean(y)
  empty <- data.frame(estimate_pp = 100 * estimate, se_pp = NA_real_, df = NA_real_,
                      lo_pp = NA_real_, hi_pp = NA_real_, p_raw = NA_real_)
  if (all(y == y[1])) return(empty)
  fit <- lm(y ~ 1)
  vc <- tryCatch(vcovCR(fit, cluster = cluster, type = "CR2"), error = function(e) NULL)
  if (is.null(vc)) return(empty)
  ct <- tryCatch(coef_test(fit, vcov = vc, test = "Satterthwaite"), error = function(e) NULL)
  if (is.null(ct) || !is.finite(ct$SE[1]) || ct$SE[1] <= 0 ||
      !is.finite(ct$df_Satt[1]) || ct$df_Satt[1] <= 0) return(empty)
  se <- ct$SE[1]; df <- ct$df_Satt[1]
  radius <- qt((1 + level) / 2, df) * se
  data.frame(estimate_pp = 100 * estimate, se_pp = 100 * se, df = df,
             lo_pp = 100 * (estimate - radius), hi_pp = 100 * (estimate + radius),
             p_raw = ct$p_Satt[1])
}

accuracy <- list(); category_accuracy <- list(); transitions <- list()
length_rows <- list(); predicate <- list(); tests <- list(); heterogeneity <- list()
add <- function(name, row) {
  values <- get(name, envir = .GlobalEnv)
  assign(name, c(values, list(row)), envir = .GlobalEnv)
  if (name == "tests")
    write.csv(do.call(rbind, get(name, envir = .GlobalEnv)),
              file.path(out, "cluster_robust_results_partial.csv"), row.names = FALSE, na = "")
}
progress <- function(label) {
  cat(format(Sys.time(), "%Y-%m-%d %H:%M:%S"), label, "\n")
  flush.console()
}
for (sample in c("full", "previous_four", "new_twelve")) {
  sub <- switch(sample, full = d, previous_four = d[d$in_previous_four == 1L, ],
                new_twelve = d[d$in_previous_four == 0L, ])
  for (p in precisions) for (m in methods) {
    y <- correct(p, m, sub)
    add("accuracy", data.frame(sample, precision = p, method = m, n = nrow(sub),
                                correct = sum(y), ties = sum(decision(p, m, sub) == 0L),
                                micro_pct = 100 * mean(y), macro_pct = 100 * macro(y, sub$category)))
    for (cat in unique(sub$category)) {
      ix <- sub$category == cat
      add("category_accuracy", data.frame(sample, precision = p, method = m, category = cat,
                                           n = sum(ix), correct = sum(y[ix]), accuracy_pct = 100 * mean(y[ix])))
    }
    if (p != "fp16") {
      delta <- effect(p, m, sub)
      loss <- sum(delta == -1L); gain <- sum(delta == 1L)
      add("transitions", data.frame(sample, precision = p, method = m, n = nrow(sub),
                                    stable_correct = sum(y == 1L & correct("fp16", m, sub) == 1L),
                                    stable_incorrect = sum(y == 0L & correct("fp16", m, sub) == 0L),
                                    new_errors = loss, corrections = gain,
                                    changed_preferences = sum(decision(p, m, sub) != decision("fp16", m, sub)),
                                    decision_agreement_pct = 100 * mean(decision(p, m, sub) == decision("fp16", m, sub)),
                                    micro_delta_pp = 100 * mean(delta), macro_delta_pp = 100 * macro(delta, sub$category),
                                    mcnemar_exact_p = if (loss + gain == 0L) 1 else binom.test(gain, loss + gain)$p.value))
    }
  }
  for (p in precisions) for (direction in c(-1L, 0L, 1L)) {
    ix <- sign(sub$length_difference) == direction
    if (!any(ix)) next
    add("length_rows", data.frame(sample, precision = p,
                                  preferred_length = c("shorter", "equal", "longer")[direction + 2L],
                                  n = sum(ix), mean_accuracy_pct = 100 * mean(correct(p, "mean", sub)[ix]),
                                  total_accuracy_pct = 100 * mean(correct(p, "total", sub)[ix]),
                                  mean_total_preference_changes = sum(decision(p, "mean", sub)[ix] != decision(p, "total", sub)[ix])))
  }
  for (m in methods) for (p in c("int8", "nf4")) {
    for (flagged in c(FALSE, TRUE)) {
      ix <- if (flagged) sub$predicate_flag == 0L else rep(TRUE, nrow(sub))
      add("predicate", data.frame(sample, precision = p, method = m,
                                  predicate_pairs_excluded = if (flagged) sum(!ix) else 0L,
                                  n = sum(ix), delta_pp = 100 * mean(effect(p, m, sub)[ix])))
    }
  }
}
for (name in c("overall_accuracy", "category_accuracy", "decision_transitions",
               "token_length_analysis", "predicate_sensitivity")) {
  rows <- switch(name, overall_accuracy = accuracy, category_accuracy = category_accuracy,
                 decision_transitions = transitions, token_length_analysis = length_rows,
                 predicate_sensitivity = predicate)
  write.csv(do.call(rbind, rows), file.path(out, paste0(name, ".csv")), row.names = FALSE, na = "")
}
progress("Descriptive tables saved")

full_rank <- function(v) {
  if (any(!is.finite(v))) return(FALSE)
  eig <- eigen(v, symmetric = TRUE, only.values = TRUE)$values
  min(eig) > max(eig) * .Machine$double.eps * nrow(v)
}
for (dependence in c("template", "independent_pairs")) {
  cluster <- if (dependence == "template") d$cluster else seq_len(nrow(d))
  for (p in c("int8", "nf4")) for (m in methods) {
    progress(paste("Starting precision effect", dependence, p, m))
    s <- scalar(effect(p, m), cluster)
    add("tests", data.frame(dependence, family = "precision_effects", precision = p, method = m,
                             contrast = "vs_fp16", s))
    if (p == "int8") {
      estimate <- s$estimate_pp / 100; se <- s$se_pp / 100; df <- s$df
      if (is.finite(se) && se > 0 && is.finite(df) && df > 0) {
        p1 <- pt((estimate + margin) / se, df, lower.tail = FALSE)
        p2 <- pt((estimate - margin) / se, df)
        radius <- qt(.95, df) * se
        eq <- data.frame(estimate_pp = s$estimate_pp, se_pp = s$se_pp, df = df,
                         lo_pp = 100 * (estimate - radius), hi_pp = 100 * (estimate + radius), p_raw = max(p1, p2))
      } else eq <- data.frame(estimate_pp = s$estimate_pp, se_pp = NA_real_, df = NA_real_,
                              lo_pp = NA_real_, hi_pp = NA_real_, p_raw = NA_real_)
      add("tests", data.frame(dependence, family = "int8_equivalence", precision = p, method = m,
                               contrast = "equivalence_pm_1pp", eq))
    }
  }
  for (p in precisions) {
    progress(paste("Starting scoring comparison", dependence, p))
    s <- scalar(correct(p, "total") - correct(p, "mean"), cluster)
    add("tests", data.frame(dependence, family = "scoring_comparisons", precision = p,
                             method = "total_minus_mean", contrast = "accuracy", s))
    if (p != "fp16") {
      s <- scalar(effect(p, "total") - effect(p, "mean"), cluster)
      add("tests", data.frame(dependence, family = "scoring_comparisons", precision = p,
                               method = "total_minus_mean", contrast = "quantization_effect", s))
    }
  }
  for (m in methods) {
    progress(paste("Starting NF4 category heterogeneity", dependence, m))
    y <- effect("nf4", m)
    result <- data.frame(estimate_pp = NA_real_, se_pp = NA_real_, df = NA_real_,
                         lo_pp = NA_real_, hi_pp = NA_real_, p_raw = NA_real_)
    category_variable <- vapply(categories, function(cat) {
      values <- y[d$category == cat]
      any(values != values[1])
    }, logical(1))
    for (cat in categories) {
      ix <- d$category == cat
      s <- scalar(y[ix], cluster[ix])
      add("heterogeneity", data.frame(dependence, method = m, category = cat,
                                       n = sum(ix), delta_pp = s$estimate_pp,
                                       lo_pp = s$lo_pp, hi_pp = s$hi_pp))
    }
    # Categories with no observed effect variation give zero covariance columns.
    # The prespecified 15-contrast HTZ test then has a singular covariance and
    # is unestimable; check this before fitting a large, dense global model.
    if (all(category_variable)) {
      cat <- factor(d$category, levels = categories)
      fit <- lm(y ~ 0 + cat)
      vc <- tryCatch(vcovCR(fit, cluster = cluster, type = "CR2"), error = function(e) NULL)
      if (!is.null(vc)) {
        constraints <- cbind(-1, diag(length(categories) - 1L))
        contrast_vc <- constraints %*% vc %*% t(constraints)
        if (full_rank(vc) && full_rank(contrast_vc)) {
          wt <- tryCatch(Wald_test(fit, constraints, vcov = vc, test = "HTZ"), error = function(e) NULL)
          if (!is.null(wt) && is.finite(wt$p_val) && is.finite(wt$df_denom) && wt$df_denom > 0)
            result$p_raw <- wt$p_val
        }
      }
    } else {
      progress(paste("HTZ unestimable: zero within-category effect variance in",
                     paste(categories[!category_variable], collapse = ", ")))
    }
    add("tests", data.frame(dependence, family = "nf4_category_heterogeneity", precision = "nf4",
                             method = m, contrast = "15_equal_category_contrasts_HTZ", result))
  }
}

tests <- do.call(rbind, tests)
family_sizes <- c(precision_effects = 4L, int8_equivalence = 2L,
                  nf4_category_heterogeneity = 2L, scoring_comparisons = 5L)
tests$p_holm <- NA_real_
for (ids in split(seq_len(nrow(tests)), interaction(tests$dependence, tests$family, drop = TRUE))) {
  family <- tests$family[ids[1]]
  stopifnot(length(ids) == family_sizes[[family]])
  tests$p_holm[ids] <- p.adjust(tests$p_raw[ids], method = "holm", n = family_sizes[[family]])
}
tests$decision <- ifelse(is.na(tests$p_holm), "unestimable",
                         ifelse(tests$family == "int8_equivalence",
                                ifelse(tests$p_holm < .05, "equivalent", "equivalence_not_demonstrated"),
                                ifelse(tests$p_holm < .05, "difference_detected", "difference_not_detected")))

tables <- list(overall_accuracy = accuracy, category_accuracy = category_accuracy,
               decision_transitions = transitions, token_length_analysis = length_rows,
               predicate_sensitivity = predicate, cluster_robust_results = list(tests),
               category_effect_intervals = heterogeneity)
for (name in names(tables)) {
  rows <- tables[[name]]
  if (length(rows)) write.csv(do.call(rbind, rows), file.path(out, paste0(name, ".csv")), row.names = FALSE, na = "")
}
sizes <- as.integer(table(d$cluster))
write.csv(data.frame(cluster_size = as.integer(names(table(sizes))),
                     clusters = as.integer(table(sizes))), file.path(out, "cluster_sizes.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(out, "session_info.txt"))
if (file.exists(file.path(out, "cluster_robust_results_partial.csv")))
  file.remove(file.path(out, "cluster_robust_results_partial.csv"))
cat("Analyzed", nrow(d), "pairs across", length(unique(d$cluster)), "clusters\n")
