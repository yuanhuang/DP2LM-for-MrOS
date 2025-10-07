# ============================================================
# File: direct_rss0.R
# Purpose: Reduced outcome model (without exposure) with SCAD
# ============================================================

parallel <- function(m, exp, var, lstlambda, length, width, dropout) {
  
  library(reticulate)
  library(keras)
  library(tensorflow)
  use_python(paste(Sys.getenv("CONDA_PREFIX"), "bin/python", sep="/"))
  
  a = 3.7
  sink(paste0("scad/scad", m, ".R"))
  cat("scad=function(weights){\n")
  cat(paste0("lam=", lstlambda[m], "\n"))
  cat("out1=(lam * tf$reduce_sum(tf$math$abs(weights)))*tf$reduce_sum(tf$cast(tf$less_equal(tf$abs(weights), lam),tf$float32))\n")
  cat(paste0("out2=(2*",a,"*lam*tf$reduce_sum(tf$math$abs(weights)) - tf$reduce_sum(tf$math$square(weights)) - (lam)^2)/(2*(",a,"-1))*tf$reduce_sum(tf$cast(tf$greater(tf$abs(weights), lam), tf$float32))*tf$reduce_sum(tf$cast(tf$less_equal(tf$abs(weights),",a,"*lam), tf$float32))\n"))
  cat(paste0("out3=lam^2*(",a,"+1)/2*tf$reduce_sum(tf$cast(tf$greater(tf$abs(weights),",a,"*lam), tf$float32))\n"))
  cat("return(out1+out2+out3)\n}\n")
  sink()
  
  # input data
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
                as.numeric(season==1),
                as.numeric(season==2),
                as.numeric(season==3),
                as.numeric(season==4))
  dt$Z$edu <- NULL
  dt$Z$season <- NULL
  
  # scale covariates
  cols_to_scale <- c("VS_TMMSCORE", "VSAGE1", "Z_BMI")
  dt$Z[cols_to_scale] <- scale(dt$Z[cols_to_scale])
  
  # matrices
  x <- dt$X
  y <- matrix(dt$Y, nrow=length(dt$Y))
  M <- dt$M_SIS
  z <- as.matrix(dt$Z)
  if (!is.matrix(x)) x <- matrix(x, nrow=length(x))
  
  p <- dim(M)[2]   # mediators
  r <- dim(z)[2]   # confounders
  n <- dim(M)[1]   # sample size
  q <- 1           # exposure dim
  
  # training inputs (reduced form: no exposure input)
  x.train1 <- list()
  for(j in 1:p) x.train1[[j]] <- M[,j]
  x.train1[[p+1]] <- z
  y.train1 <- y
  
  # load weights from total model
  total_file <- file.path("output/directory", paste0(exp, "_final_totalCV_70000_32_", length, "_", width, "_", dropout, ".RData"))
  load(total_file)
  initial.weights <- val$weights
  
  source(paste0("scad/scad", m, ".R"))
  
  # build model (exposure layer is defined but effectively replaced by z to form reduced model)
  inputs1 <- outputs1 <- list()
  for(i in 1:p){
    inputs1[[i]] <- layer_input(shape = shape(1), name = paste0("mediator",i))
    outputs1[[i]] <- layer_dense(inputs1[[i]], units = 1, use_bias = FALSE,
                                 activation = NULL, kernel_regularizer = scad,
                                 kernel_initializer = "zero")
  }
  for(i in 1:q){
    inputs1[[i+p]] <- layer_input(shape = shape(1), name = paste0("exposure",i+p))
    outputs1[[i+p]] <- layer_dense(inputs1[[i+p]], units = 1, use_bias = FALSE,
                                   activation = NULL, kernel_initializer = "normal")
  }
  if(length==2){
    input.z <- layer_input(shape = shape(r), name = "confounder")
    z1 <- layer_dense(input.z, width, activation = "relu", constraint_maxnorm(1,0))
    z1.drop <- layer_dropout(z1, rate=dropout)
    z2 <- layer_dense(z1.drop, width, activation = "relu", constraint_maxnorm(1,0))
    z2.drop <- layer_dropout(z2, rate=dropout)
    inputs1[[p+1]] <- input.z                  # overwrite exposure slot with z (reduced form)
    outputs1[[p+1]] <- layer_dense(z2.drop, 1)
  } else if(length==3){
    input.z <- layer_input(shape = shape(r), name = "confounder")
    z1 <- layer_dense(input.z, width, activation = "relu", constraint_maxnorm(1,0))
    z1.drop <- layer_dropout(z1, rate=dropout)
    z2 <- layer_dense(z1.drop, width, activation = "relu", constraint_maxnorm(1,0))
    z2.drop <- layer_dropout(z2, rate=dropout)
    z3 <- layer_dense(z2.drop, width, activation = "relu", constraint_maxnorm(1,0))
    z3.drop <- layer_dropout(z3, rate=dropout)
    inputs1[[p+1]] <- input.z                  # overwrite exposure slot with z (reduced form)
    outputs1[[p+1]] <- layer_dense(z3.drop, 1)
  }
  
  layer.out1 <- layer_add(outputs1)
  model.all1 <- keras_model(inputs = inputs1, outputs = layer.out1)
  model.all1 %>% compile(
    loss = "mse",
    optimizer = optimizer_adam(learning_rate = 0.002),
    metrics = "mse"
  )
  
  # initialize weights (no exposure weight set; mediators zero; confounder from total)
  dm_weights <- get_weights(model.all1)
  for(i in 5:(p+4)) dm_weights[[i]] <- matrix(0, nrow=1, ncol=1)   
  dm_weights[1:4] <- initial.weights[1:4]                         
  dm_weights[(p+5):(p+6)] <- initial.weights[6:7]                 
  set_weights(model.all1, dm_weights)
  
  # train model
  history <- model.all1 %>% fit(
    x = x.train1, y = y.train1,
    epochs = 70000, batch_size = 32,
    verbose = 0
  )
  
  # results
  var.weights1 <- get_weights(model.all1)
  weights.all <- if(length==2) unlist(var.weights1[5:(p+4)]) else unlist(var.weights1[7:(p+6)])
  y.predict <- c(predict(model.all1, x.train1))
  
  df <- sum(abs(weights.all) >= 1e-2)
  indices <- which(abs(weights.all) > 1e-2)
  weights_list <- weights.all[indices]
  
  HBIC  <- log(sum((c(y.train1) - y.predict)^2)) + 2*df*log(log(n))*log(p+q)/n
  HBIC1 <- log(sum((c(y.train1) - y.predict)^2))
  HBIC2 <- df*log(log(n))*log(p+q)/n
  RSS0  <- sum((y.predict - c(y.train1))^2)
  
  record <- list(weights_list = weights_list,
                 HBIC = HBIC, HBIC1 = HBIC1, HBIC2 = HBIC2,
                 RSS0 = RSS0, indices = indices,
                 y.predict = y.predict)
  return(record)
}

# ============================================================
# Command line entry
# ============================================================
library(pracma)
args <- commandArgs(TRUE)
var     <- args[1]
length  <- eval(parse(text=args[2]))
width   <- eval(parse(text=args[3]))
dropout <- eval(parse(text=args[4]))
m       <- eval(parse(text=args[5]))
exp     <- args[6]

lstlambda <- seq(0.01, 3, length.out = 10)
val <- parallel(m, exp, var, lstlambda, length, width, dropout)

outdir <- file.path("output/directory", paste0("Result_", exp))
if (!dir.exists(outdir)) dir.create(outdir, recursive = TRUE)
save(val, file = file.path(outdir, paste0("rss0_", exp, "_", var,
                                          "_m", m,
                                          "_length_", length,
                                          "_width_", width,
                                          "_dropout_", dropout, ".RData")))
