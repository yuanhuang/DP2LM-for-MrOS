# ============================================================
# file: total_final.R
# Purpose: Total effect model
# ============================================================
parallel = function(exp, l, w, d) {
  
  library(reticulate)
  library(keras)
  library(tensorflow)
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
  season <- dt$Z[,'season']
  dt$Z <- cbind(dt$Z,
                as.numeric(season==1),
                as.numeric(season==2),
                as.numeric(season==3),
                as.numeric(season==4))
  dt$Z$edu <- NULL
  dt$Z$season <- NULL
  
  # scale covariates
  columns_to_scale <- c('VS_TMMSCORE', 'VSAGE1', 'Z_BMI')
  dt$Z[columns_to_scale] <- scale(dt$Z[columns_to_scale])
  
  # matrices
  x <- dt$X
  y <- matrix(dt$Y, nrow=length(dt$Y))
  M <- dt$M_SIS
  z <- as.matrix(dt$Z)
  if (!is.matrix(x)) x <- matrix(x, nrow=length(x))
  
  p <- dim(M)[2]   # number of mediators
  r <- dim(z)[2]   # number of confounders
  n <- dim(M)[1]   # sample size
  q <- 1           # dimension of exposure
  
  t1 <- Sys.time()
  
  l.best <- l
  p.best <- w
  s.best <- d
  
  # build network: linear x + nonlinear z
  inputs2 <- outputs2 <- list()
  for(i in 1:q){
    inputs2[[i]] <- layer_input(shape = shape(1), name = paste0("exposure",i))
    outputs2[[i]] <- layer_dense(inputs2[[i]], units = 1, use_bias = FALSE,
                                 activation = NULL, kernel_initializer = "normal")
  }
  if(l.best==2){
    input.z <- layer_input(shape = shape(r), name = "confounder")
    z1 <- layer_dense(input.z, p.best, activation = "relu")
    z1.drop <- layer_dropout(z1, rate=s.best)
    z2 <- layer_dense(z1.drop, p.best, activation = "relu")
    z2.drop <- layer_dropout(z2, rate=s.best)
    inputs2[[q+1]] <- input.z
    outputs2[[q+1]] <- layer_dense(z2.drop, 1)
  } else if(l.best==3){
    input.z <- layer_input(shape = shape(r), name = "confounder")
    z1 <- layer_dense(input.z, p.best, activation = "relu")
    z1.drop <- layer_dropout(z1, rate=s.best)
    z2 <- layer_dense(z1.drop, p.best, activation = "relu")
    z2.drop <- layer_dropout(z2, rate=s.best)
    z3 <- layer_dense(z2.drop, p.best, activation = "relu")
    z3.drop <- layer_dropout(z3, rate=s.best)
    inputs2[[q+1]] <- input.z
    outputs2[[q+1]] <- layer_dense(z3.drop, 1)
  }
  
  layer.out2 <- layer_add(outputs2)
  model.all2 <- keras_model(inputs = inputs2, outputs = layer.out2)
  model.all2 %>% compile(
    loss = 'mse',
    optimizer = optimizer_adam(),
    metrics = c('mse')
  )
  
  # training
  x.train2 <- list()
  x.train2[[1]] <- x[,1]
  x.train2[[2]] <- z
  y.train2 <- y
  
  history <- model.all2 %>% fit(
    x = x.train2,
    y = y.train2,
    epochs = 70000, batch_size = 32
  )
  
  var.weights2 <- get_weights(model.all2)
  
  t2 <- Sys.time()
  t3 <- t2 - t1
  
  if(l.best==2){
    ttl.est <- var.weights2[[5]]
  } else if(l.best==3){
    ttl.est <- var.weights2[[7]]
  }
  
  y.predict <- c(predict(model.all2, x.train2))
  loss1 <- mean((c(y.train2) - c(y.predict))^2)
  sig <- sum((c(y.predict) - c(y.train2))^2)/(n-1)
  
  record <- list(ttl.est=ttl.est,
                 weights=var.weights2,
                 sig=sig,
                 loss1=loss1,
                 l.best=l.best,
                 p.best=p.best,
                 s.best=s.best,
                 y.pred=y.predict,
                 t3=t3)
  
  return(record)
}

# ============================================================
# Command line entry
# ============================================================
args <- commandArgs(TRUE)
exp <- args[1]
l <- c(eval(parse(text=args[2])))
w <- c(eval(parse(text=args[3])))
d <- c(eval(parse(text=args[4])))

val <- parallel(exp,l,w,d)

outdir <- file.path("your/output/directory", paste0("Result_", exp))
if (!dir.exists(outdir)) dir.create(outdir, recursive = TRUE)

save(val, file = file.path(outdir, paste0(exp,"_final_total_CV_70000_32_",l,"_",w,"_",d,".RData")))
