# DP2LM-for-MrOS

This repository contains scripts for estimation and inference used in the publication *Uncovering the Mediating Role of Metabolomics in the Circadian Disruption–Cognition Pathway Among Individuals with Subsequent Cognitive Impairment: A Case Study Using Deep Learning to Address Complex Confounding*.


## Function descriptions
- **`direct_rss1.R`**: Fit outcome-mediator model (with exposure) and compute RSS1, DE estimate  
- **`direct_rss0.R`**: Fit reduced outcome model (without exposure) and compute RSS0  
- **`total_CV.R`**: Cross-validation to select optimal neural network structure for total effect model  
- **`total_final.R`**: Fit total effect model with selected structure and compute total effect estimate  
- **`inf_indirect.R`**: Inference for indirect effect based on difference of total and direct estimates  



## Estimation via deep neural networks
- **Total effect estimation**: 
  - `total_CV.R` Cross-validation for neural network structure
  - `total_final.R`Final model fit for total effect estimation
- **Direct effect estimation**: 
  - Run `direct_rss1.R` and `direct_rss0.R` with pre-specified tuning grid and obtain HBIC from each file.
  - Use the sum of HBIC criterion for choosing the tuning parameter λ 
  - Based on selected λ, the corresponding estimates from `direct_rss1.R` is DE.
- **Indirect effect estimation**: 
  - Obtain the difference between total and direct effect estimates


## Inference via deep neural networks
- **Direct effect inference**:
  - Based on comparing RSS of outcome model (from `direct_rss1.R` based on the selected λ) and reduced model (from `direct_rss0.R` based on the selected λ) 
  - RSS of outcome model is obtained from `direct_rss1.R` based on the selected λ
  -  and `direct_rss0.R`
- **Indirect effect inference**:
  - Wald-type test using asymptotic covariance
  - Implemented in `inf_indirect.R`


## Deep neural network hyperparameters and structures
- **L**: number of hidden layers  
- **p**: number of neurons per layer (uniform)  
- **s**: dropout rate (data dependent)  
- **Loss function**: Mean squared error  
- **Batch size**: fixed at 32  
- **Epochs**: up to 70,000 for stability  
- **Activation function**: ReLU  
- **Optimizer**: Adam (learning rate = 0.002)  
- **Regularizer**: SCAD penalty for mediator selection  



## Examples
- Data should be preprocessed into `.rds` format containing exposure, outcome, mediators, and covariates.  
- Example workflow:
  1. Run `total_CV.R` to select optimal NN structure  
  2. Run `total_final.R` to obtain total effect estimate  
  3. Provide pre-specified tuning and the total effect weight as the initial weight to run `direct_rss1.R` and `direct_rss0.R` to obtain DE estimate and RSS values  
  4. Run `inf_indirect.R` to conduct inference for IE  



