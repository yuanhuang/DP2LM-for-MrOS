# ============================================================
# File: total_CV.R
# Purpose: Cross-validation for total effect model architectures
# ============================================================

parallel = function(exp, l, w, d) {
  library(keras)
  library(tensorflow)
  library(reticulate)
  use_python(paste(Sys.getenv("CONDA_PREFIX"), "bin/python", sep = "/"))
  
  outdir <- file.path("output/directory", paste0("Result_", exp))   # main directory
  if (!dir.exists(outdir)) dir.create(outdir, recursive = TRUE)
  
  dt <- readRDS(file.path("data/directory", paste0(exp, "_SIS.rds")))  # input data
  dt$Z_less <- as.data.frame(dt$Z)
  
  # one-hot encode categorical covariates
  edu <- dt$Z[,"edu"]
  dt$Z <- cbind(dt$Z,
                as.numeric(edu == 1),
                as.numeric(edu == 2),
                as.numeric(edu == 3),
                as.numeric(edu == 4),
                as.numeric(edu == 5))
  season <- dt$Z[,"season"]
  dt$Z <- cbind(dt$Z,
                as.numeric(season == 1),
                as.numeric(season == 2),
                as.numeric(season == 3),
                as.numeric(season == 4))
  dt$Z$edu <- NULL
  dt$Z$season <- NULL
  
  # scale selected continuous covariates
  cols_to_scale <- c("VS_TMMSCORE", "VSAGE1", "Z_BMI")
  dt$Z[cols_to_scale] <- scale(dt$Z[cols_to_scale])
  
  # matrices
  x <- dt$X
  y <- matrix(dt$Y, nrow = length(dt$Y))
  M <- dt$M_SIS
  z <- as.matrix(dt$Z)
  if (!is.matrix(x)) x <- matrix(x, nrow = length(x))
  
  p <- dim(M)[2]   # number of mediators
  r <- dim(z)[2]   # number of confounders
  n <- dim(M)[1]   # sample size
  q <- 1           # dimension of exposure
  
  all_mse_values <- list() 
  set.seed(123)  
  folds <- sample(1:5, n, replace = TRUE)
  t1 <- Sys.time()
  
  val_loss0 <- array(NA, c(5))
  ttl0 <- array(NA, c(5))
  
  for(ii in 1:5){
    # training / validation split
    x.train2 <- list()
    x.train2.train <- list()
    x.train2.test <- list()
    
    x.train2[[1]] <- x[,1]
    x.train2.train[[1]] <- x[folds != ii, 1]
    x.train2.test[[1]] <- x[folds == ii, 1]
    
    x.train2[[2]] <- z
    x.train2.train[[2]] <- z[folds != ii, ]
    x.train2.test[[2]] <- z[folds == ii, ]
    
    y.train2 <- y
    y.train2.train <- y[folds != ii, ]
    y.train2.test <- y[folds == ii, ]
    
    # network: linear x + nonlinear z
    inputs2 <- outputs2 <- list()
    for(i in 1:q){
      inputs2[[i]] <- layer_input(shape = shape(1), name = paste0("exposure", i))
      outputs2[[i]] <- layer_dense(inputs2[[i]], units = 1, use_bias = FALSE,
                                   activation = NULL, kernel_initializer = "normal")
    }
    if(l == 2){
      input.z <- layer_input(shape = shape(r), name = "confounder")
      z1 <- layer_dense(input.z, w, activation = "relu", name = "layer_1")
      z1.drop <- layer_dropout(z1, rate = d)
      z2 <- layer_dense(z1.drop, w, activation = "relu", name = "layer_2")
      z2.drop <- layer_dropout(z2, rate = d)
      inputs2[[q+1]] <- input.z
      outputs2[[q+1]] <- layer_dense(z2.drop, 1, name = "output1")
    } else if(l == 3){
      input.z <- layer_input(shape = shape(r), name = "confounder")
      z1 <- layer_dense(input.z, w, activation = "relu", name = "layer_1")
      z1.drop <- layer_dropout(z1, rate = d)
      z2 <- layer_dense(z1.drop, w, activation = "relu", name = "layer_2")
      z2.drop <- layer_dropout(z2, rate = d)
      z3 <- layer_dense(z2.drop, w, activation = "relu", name = "layer_3")
      z3.drop <- layer_dropout(z3, rate = d)
      inputs2[[q+1]] <- input.z
      outputs2[[q+1]] <- layer_dense(z3.drop, 1, name = "output1")
    }
    
    layer.out2 <- layer_add(outputs2)
    model.all2 <- keras_model(inputs = inputs2, outputs = layer.out2)
    model.all2 %>% compile(
      loss = "mse",
      optimizer = optimizer_adam(learning_rate = 0.002),
      metrics = c("mse")
    )
    
    # train model
    history <- model.all2 %>% fit(
      x = x.train2.train,
      y = y.train2.train,
      epochs = 70000, batch_size = 32,
      validation_data = list(x.train2.test, y.train2.test),
      callbacks = list(save_mse_callback),
      verbose = 0
    )
    
    # validation MSE for this fold
    var.weights2 <- get_weights(model.all2)
    y.predict <- c(predict(model.all2, x.train2.test))
    val_loss0[ii] <- mean((c(y.train2.test) - c(y.predict))^2)
    
    if(l == 2){
      ttl0[ii] <- var.weights2[[5]]
    } else if(l == 3){
      ttl0[ii] <- var.weights2[[7]]
    }
  }
  
  loss <- mean(val_loss0)
  ttl <- mean(ttl0)
  
  t2 <- Sys.time()
  t3 <- t2 - t1
  
  record <- list(weights = var.weights2,
                 loss = loss,
                 val_loss0 = val_loss0,
                 ttl0 = ttl0,
                 ttl = ttl,
                 t3 = t3)
  return(record)
}

# ============================================================
# Command line entry
# ============================================================
args <- commandArgs(TRUE)
exp <- args[1]
m <- c(eval(parse(text = args[2]))) 

# candidate architectures: (length, width, dropout)
lst <- list(c(2,16,0), c(2,8,0), c(2,16,0.1), c(2,8,0.1), c(2,16,0.3), c(2,8,0.3))

l <- lst[[m]][1]
w <- lst[[m]][2]
d <- lst[[m]][3]

outdir <- file.path("output/directory", paste0("CogImp1_", exp))
if (!dir.exists(outdir)) dir.create(outdir, recursive = TRUE)

val <- parallel(exp, l, w, d)

save(val, file = file.path(outdir, paste0(exp, "_CV_70000_32_", l, "_", w, "_", d, ".RData")))
