# Independent R reference for tests/test_b4_r_reference.py.
#
#   Rscript --vanilla tests/b4_reference/reference.R
#
# Inputs (written by make_inputs.py): ipd.csv, stc_target.csv, boot_idx.csv.
# Output: reference.json (same folder).
#
# maicplus is NOT used (not installed on the machine that produced the committed
# reference.json). The references are base R:
#   * MAIC weights: method of moments / exponential tilting (Signorovitch 2010;
#     NICE DSU TSD 18). The convex objective Q(a) = sum(exp(Xc a)), Xc = X - target,
#     is minimised with optim(method = "BFGS", analytic gradient), then polished with
#     Newton steps on the same objective until the step is < 1e-14. Weights = exp(Xc a),
#     rescaled to sum to n.
#   * Calibration MAIC: linear (chi-square distance) calibration of uniform design
#     weights (Deville and Sarndal 1992) on Z = (1, age, male):
#     g = 1 + Z lambda with lambda = solve(Z'Z, n * (1, target) - colSums(Z)).
#     For a farther target the same calibration with the package's 0.1 weight floor
#     (truncated linear calibration), solved on its convex dual by optim(BFGS) and a
#     semismooth Newton polish.
#   * STC: glm(y ~ (age + male) * trt, family = binomial) (unpenalised maximum
#     likelihood), g-computation over the target pseudo-IPD: mean(p1) - mean(p0).
#   * Bootstrap SE: the identical 500 resamples in boot_idx.csv, re-weighted to the
#     same target, weighted risk difference per resample; SE = population SD
#     sqrt(mean((t - mean(t))^2)), which is the package's convention (numpy std,
#     ddof = 0). sd() (ddof = 1) is also written for reference.

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))

ipd <- read.csv(file.path(here, "ipd.csv"))
stc_target <- read.csv(file.path(here, "stc_target.csv"))
boot_idx <- as.matrix(read.csv(file.path(here, "boot_idx.csv"), header = FALSE)) + 1L  # 1-based

covs <- c("age", "male")
target <- c(age = 52.5, male = 0.48)

maic_weights <- function(X, target) {
  Xc <- sweep(X, 2, target)
  s <- apply(Xc, 2, sd)                       # conditioning only; weights are invariant
  Z <- sweep(Xc, 2, s, "/")
  Q <- function(a) sum(exp(Z %*% a))
  G <- function(a) as.vector(t(Z) %*% exp(Z %*% a))
  a <- optim(rep(0, ncol(Z)), Q, G, method = "BFGS",
             control = list(reltol = 1e-15, maxit = 1000))$par
  for (i in 1:100) {
    w <- as.vector(exp(Z %*% a))
    step <- solve(t(Z * w) %*% Z, as.vector(t(Z) %*% w))
    a <- a - step
    if (max(abs(step)) < 1e-14) break
  }
  w <- as.vector(exp(Z %*% a))
  w / sum(w) * length(w)
}

weighted_rd <- function(y, t, w) {
  sum(w * y * t) / sum(w * t) - sum(w * y * (1 - t)) / sum(w * (1 - t))
}

balance <- function(X, w, target) max(abs(colSums(X * w) / sum(w) - target))

X <- as.matrix(ipd[, covs])

# --- MAIC (standard) on the full IPD -----------------------------------------
w_std <- maic_weights(X, target)

# --- Bootstrap SE on the identical resamples ----------------------------------
boot_rd <- numeric(0)
n_unbalanced <- 0L
for (b in seq_len(nrow(boot_idx))) {
  i <- boot_idx[b, ]
  Xb <- X[i, , drop = FALSE]
  wb <- tryCatch(maic_weights(Xb, target), error = function(e) NULL)
  if (is.null(wb) || any(!is.finite(wb)) || balance(Xb, wb, target) > 1e-8) {
    n_unbalanced <- n_unbalanced + 1L
    next
  }
  boot_rd <- c(boot_rd, weighted_rd(ipd$y[i], ipd$trt[i], wb))
}
se_pop <- sqrt(mean((boot_rd - mean(boot_rd))^2))

# --- Calibration MAIC ---------------------------------------------------------
Zc <- cbind(1, X)
n <- nrow(X)
lambda <- solve(crossprod(Zc), n * c(1, target) - colSums(Zc))
w_cal <- as.vector(1 + Zc %*% lambda)

# --- Calibration MAIC with the 0.1 weight floor binding ------------------------
# Truncated linear calibration: min sum((w - 1)^2) s.t. Z'w = n (1, target), w >= 0.1.
# Solved on the convex dual D(lam) = sum(psi(Z lam)) - lam'b, psi'(u) = max(L, 1 + u),
# with optim(BFGS), then semismooth Newton polish; w = pmax(L, 1 + Z lam).
floor_L <- 0.1
bounded_calibration <- function(X, target, L = floor_L) {
  Z <- cbind(1, X)
  b <- nrow(X) * c(1, target)
  u0 <- L - 1
  D <- function(lam) {
    u <- as.vector(Z %*% lam)
    sum(ifelse(u >= u0, 0.5 * (1 + u)^2, L * u + 0.5 * L^2 - L * u0)) - sum(lam * b)
  }
  G <- function(lam) as.vector(t(Z) %*% pmax(L, 1 + as.vector(Z %*% lam))) - b
  lam <- optim(rep(0, ncol(Z)), D, G, method = "BFGS",
               control = list(reltol = 1e-16, maxit = 5000))$par
  for (i in 1:50) {
    act <- as.vector(1 + Z %*% lam) > L
    g <- G(lam)
    if (max(abs(g)) < 1e-12 * max(abs(b))) break
    lam <- lam - solve(crossprod(Z[act, , drop = FALSE]), g)
  }
  w <- pmax(L, as.vector(1 + Z %*% lam))
  list(weights = w, residual = max(abs(colSums(Z * w) - b)))
}
target_far <- c(age = unname(quantile(ipd$age, 0.97)), male = 0.48)
lin_far <- as.vector(1 + Zc %*% solve(crossprod(Zc), n * c(1, target_far) - colSums(Zc)))
bc <- bounded_calibration(X, target_far)

# A target inside the IPD range that no weights >= 0.1 can reach:
# with sum(w) = n and w >= 0.1, the weighted mean age is at most max_reachable_age
# (0.1 on everyone except the oldest patient, the rest on the oldest), ignoring the
# male constraint, so a target above it is unreachable. The test asserts this holds.
target_unreachable <- c(age = max(ipd$age) - 0.01, male = 0.48)
age_sorted <- sort(ipd$age, decreasing = TRUE)
max_reachable_age <- (floor_L * sum(age_sorted[-1]) + (n - floor_L * (n - 1)) * age_sorted[1]) / n

# --- STC: unpenalised logistic regression + g-computation ----------------------
fit <- glm(y ~ (age + male) * trt, family = binomial, data = ipd,
           control = glm.control(epsilon = 1e-14, maxit = 100))
p1 <- predict(fit, newdata = transform(stc_target, trt = 1), type = "response")
p0 <- predict(fit, newdata = transform(stc_target, trt = 0), type = "response")

out <- list(
  provenance = list(
    R = R.version.string,
    jsonlite = as.character(packageVersion("jsonlite")),
    maicplus = "not installed; base-R references (see header)",
    script = "tests/b4_reference/reference.R"
  ),
  covariates = covs,
  maic_target = as.list(target),
  maic_standard = list(
    weights = w_std,
    ess = sum(w_std)^2 / sum(w_std^2),
    rd = weighted_rd(ipd$y, ipd$trt, w_std),
    balance = balance(X, w_std, target)
  ),
  bootstrap = list(
    n_resamples = nrow(boot_idx),
    n_unbalanced = n_unbalanced,
    se_population_sd = se_pop,
    se_sample_sd = sd(boot_rd)
  ),
  maic_calibration = list(
    weights = w_cal,
    min_weight = min(w_cal),
    weighted_means = as.list(colSums(X * w_cal) / sum(w_cal)),
    rd = weighted_rd(ipd$y, ipd$trt, w_cal)
  ),
  maic_calibration_floor = list(
    floor = floor_L,
    target = as.list(target_far),
    linear_min_weight = min(lin_far),
    weights = bc$weights,
    n_at_floor = sum(bc$weights <= floor_L + 1e-12),
    residual = bc$residual
  ),
  maic_calibration_unreachable = list(
    target = as.list(target_unreachable),
    max_reachable_age = max_reachable_age
  ),
  stc_logistic = list(
    coefficients = as.list(coef(fit)),
    converged = fit$converged,
    effect_rd = mean(p1 - p0)
  )
)

write_json(out, file.path(here, "reference.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
cat("wrote", file.path(here, "reference.json"), "\n")
cat("bootstrap: unbalanced", n_unbalanced, "of", nrow(boot_idx), " SE", format(se_pop, digits = 15), "\n")
cat("calibration min weight", min(w_cal), "\n")
