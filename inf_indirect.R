# ============================================================
# File: inf_indirect.R
# Purpose: Inference for indirect effect (IE)
# ============================================================

parallel <- function(
    exp, var, lam,
    length_direct, width_direct, dropout_direct,
    length_total, width_total, dropout_total
) {
  library(keras)
  library(tensorflow)
  library(reticulate)
  use_python(paste(Sys.getenv("CONDA_PREFIX"), "bin/python", sep="/"))
  
  # load data
  dt <- readRDS(file.path("data/directory", paste0(exp, "_SIS.rds")))
  dt$Z <- as.data.frame(dt$Z)
  # one-hot encoding
  edu <- dt$Z[,"edu"]
  dt$Z <- cbind(dt$Z,
                as.numeric(edu==1), 
                as.numeric(edu==2),
                as.numeric(edu==3), 
                as.numeric(edu==4), 
                as.numeric(edu==5))
  season <- dt$Z[,"season"]
  dt$Z <- cbind(dt$Z,
                as.numeric(season==1), as.numeric(season==2),
                as.numeric(season==3), as.numeric(season==4))
  dt$Z$edu <- NULL
  dt$Z$season <- NULL
  # scale covariates
  columns_to_scale <- c("VS_TMMSCORE", "VSAGE1", "Z_BMI")
  dt$Z[columns_to_scale] <- scale(dt$Z[columns_to_scale])
  
  # matrices
  x = dt$X; y = matrix(dt$Y, nrow = length(dt$Y))
  M = dt$M_SIS; z = as.matrix(dt$Z)
  if (!is.matrix(x)) x = matrix(x, nrow = length(x))
  p = dim(M)[2]; r = dim(z)[2]; n = dim(M)[1]; q = 1
  
  #####################################################
  # Outcome-mediator model (Direct)
  #####################################################
  direct_file <- file.path(
    "output/directory",
    paste0("rss1_", exp, "_direct_70000_32_", var, "_", lam,
           "_length_", length_direct, "width_", width_direct, "dropout_", dropout_direct, ".RData")
  )
  load(direct_file)                     # -> val (from direct_rss1.R)
  indices <- val$indices
  M.new <- as.matrix(M[, indices])
  p.new <- length(indices)
  RSS1  <- val$RSS1
  DE.est <- val$DE.est
  sig1 <- RSS1 / (n - p.new - q)
  
  #####################################################
  # Total model
  #####################################################
  total_file <- file.path(
    "output/directory",
    paste0(exp, "_final_totalCV_70000_32_", length_total, "_", width_total, "_", dropout_total, ".RData")
  )
  load(total_file)                      # -> val (from total_final.R)
  ttl.est <- val$ttl.est
  initial.weights <- val$weights[-5]    # keep original indexing
  sig <- val$sig
  
  IE.est <- ttl.est - DE.est
  sig2 <- sig - sig1
  if (sig2 < 0) sig2 <- 0
  
  #############################################################
  # Asymptotic covariance and test statistic
  #############################################################
  model <- keras_model_sequential()
  model %>% layer_dense(units = width_total, activation = "relu",
                        input_shape = c(r), kernel_initializer = "normal",
                        keras::constraint_maxnorm(max_value = 1, axis = 0))
  model %>% layer_dropout(rate = dropout_total)
  for (xx in 1:(length_total - 1)) {
    model %>% layer_dense(units = width_total, activation = "relu",
                          kernel_initializer = "normal",
                          keras::constraint_maxnorm(max_value = 1, axis = 0))
    model %>% layer_dropout(rate = dropout_total)
  }
  model %>% layer_dense(units = 1)
  model %>% compile(loss = "mse", optimizer = optimizer_adam(learning_rate = 0.002), metrics = "mse")
  
  if (p.new != 0) {
    est <- list()
    for (kk in 1:p.new) {
      set_weights(model, initial.weights)
      model %>% fit(z, M.new[, kk], epochs = 70000, batch_size = 32, verbose = 0)
      est[[kk]] <- model %>% predict(z) - c(M.new[, kk])
    }
    model %>% fit(z, x, epochs = 70000, batch_size = 32, verbose = 0)
    est[[p.new + 1]] <- model %>% predict(z) - c(x)
    Omega <- matrix(NA_real_, p.new + 1, p.new + 1)
    for (ii in 1:(p.new + 1)) for (jj in 1:(p.new + 1)) Omega[ii, jj] <- mean(est[[ii]] * est[[jj]])
    stat <- n * (IE.est)^2 * ( sig2 * (Omega[p.new+1, p.new+1])^(-1)
                               + sig1 * (solve(Omega)[p.new+1, p.new+1] - (Omega[p.new+1, p.new+1])^(-1)) )^(-1)
  } else {
    model %>% fit(z, x, epochs = 70000, batch_size = 32, verbose = 0)
    est <- model %>% predict(z) - c(x)
    Omega <- mean((est)^2)
    stat <- n * (IE.est)^2 * ( sig2 * (Omega)^(-1) )^(-1)
  }
  
  p.value <- pchisq(stat, q, lower.tail = FALSE)
  
  record <- list(
    DE.est = DE.est, IE.est = IE.est, ttl.est = ttl.est,
    stat = stat, p.value = p.value,
    sig = sig, sig1 = sig1, sig2 = sig2
  )
  return(record)
}

# ============================================================
# Command line entry
# ============================================================
args <- commandArgs(trailingOnly = TRUE)
varname <- args[1]
lam_val <- as.integer(args[2])

param_table <- list(
  pseudoF = list(length_direct=2, width_direct=8, dropout_direct=0.3,
                 length_total=2, width_total=8, dropout_total=0.3),
  IS      = list(length_direct=2, width_direct=8, dropout_direct=0.1,
                 length_total=2, width_total=8, dropout_total=0.1),
  IV      = list(length_direct=2, width_direct=8, dropout_direct=0.3,
                 length_total=2, width_total=8, dropout_total=0.3),
  RA      = list(length_direct=2, width_direct=8, dropout_direct=0.3,
                 length_total=2, width_total=8, dropout_total=0.3)
)

p <- param_table[[varname]]

res <- parallel(
  exp = varname, var = "Lipid", lam = lam_val,
  length_direct = p$length_direct, width_direct = p$width_direct, dropout_direct = p$dropout_direct,
  length_total  = p$length_total,  width_total  = p$width_total,  dropout_total  = p$dropout_total
)

outdir <- file.path("output/directory", paste0("Result_", varname))
if (!dir.exists(outdir)) dir.create(outdir, recursive = TRUE)
save(res, file = file.path(outdir, paste0("inf_indirect_", varname, "_lam", lam_val, ".RData")))
