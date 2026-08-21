# Generalization study

We make a generalization study on how models adapt to a new environment.

## Experiments - UniBwM

<s>- Retrain the new INR at x4 and x2 on the UniBwM dataset</s>

## Experiments - Storkow
<s>- Change the train/validation splits of the Storkow dataset to split by region instead of randomly split
    - Then subsample every region randomly</s>

- Perform a inference test from models trained on UniBwM on the new Storkow split dataset

- Retrain models on Storkow X4 and X2 and infer over it.

# Real system study

We make a study on the impact of a real system. We take the actual panchromatic image instead of doing the wald protocol on the Cubert-X20 image.

- Train all models on UniBwM on X4 and X2 then evaluate on UniBwM
- Evaluate UniBwm Models on Storkow X4 and X2
- Train the same models on Storkow and test on Storkow X4 and X2.

# Full resolution super-resolution

Finally, make a study of the best solution (with QNR) when trying to upsample to 800 pixels.
- Train all the models and report QNR
- Accomodate for the memory requirements and explain in the paper
