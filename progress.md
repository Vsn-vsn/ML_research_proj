
### SMOTE
- In many real world classification problems, the dataset may be imbalanced. It divides classes into majority class(class with more samples) and minority class(class with few samples)
    - This can lead to the classifier predicting the majority class always as it domainates the dataset.
    - The imbalance can lead to the accuracy paradox wherein the model achieves high accuracy by simply predicting the majority class.

- Naive solutions
    * We can undersample the majority class &rarr; throw away the data. But by doing this, there is a risk of losing important information.
    * We can also oversample minority class &rarr; by duplicating the minority data. But doing this causes overfitting as this will not allow in generalizing.
- Hence we rely on `Synthetic Minority Oversampling Technique` (SMOTE).
- Algorithm :
    * For each minority sample:
        1) Find its k-nearest neighbors (only among minority class). Default: k=5.
        2) Randomly pick one neighbor.
        3) Interpolate between the sample and the neighbor to generate a new synthetic sample.
        4) Repeat until the desired oversampling level is reached.
- SMOTE :
    - Suppose there are two data points from the minority class- x and x<sub>nn</sub> . 
    - For each minority sample x<sub>i</sub> ,we compute the set of its k-nearest neighbors in the minority class
    - Then `SMOTE` generates a new point between x and x<sub>nn</sub>
        <p style="text-align:center;">x<sub>new</sub> = x + δ. (x<sub>nn</sub> - x)&ensp;, &ensp; &ensp; &ensp;δ∈[0,1]</p> 

        * where δ∼U(0,1): a random number from a uniform distribution between 0 and 1, which ensures that x<sub>new</sub> lies between x<sub>i</sub> and x<sub>nn</sub> 

        * (x<sub>nn</sub> - x) gives us a direction vector pointing from x to x<sub>nn</sub> which tells us how far and in which direction to move from x toward x<sub>nn</sub> 
        * multiplying δ sclaes that direction vector, as in how much should it move toward x<sub>nn</sub>


### Grid Search
- Hyperparameters are configuration settings that are set before the learning process begins. They are used to control the training process. They are distinct from model parameters (ex: weights and biases), that are learned when the model is training.
- Hyperparameters significantly affect how the model learns, its complexity, and its ability to generalize to unseen data. 
- Grid Search is a method for finding the optimal hyperparameters for a machine learning model.
- Grid is the `grid` of all hyperparameters that we provide, i.e, it is the set of all hyperparameters provided by the user, of which the best combination of hyperparameters are chosen.
- Hyperparameters of my random forest model :
    - <span style="color:red;">n_estimators</span> - The number of decision trees in the model.More trees generally lead to a more powerful and stable model, as the collective decision becomes stronger. However, after a point adding more trees doesn't significantly improve the performance.
    - <span style="color:red;">max_depth</span> - The maximum number of levels each tree is allowed to have. Deeper trees can learn very complex patterns but are at high risk of overfitting(memorizing the training data, including its noise). Shallower trees are more general but might underfit (fail to capture important patterns in the data).
    -  <span style="color:red;">max_features</span> - It is the maximum number of features that each tree is allowed to consider while making a split. Limiting the features forces the trees to find different  patterns making the model robust.
    - <span style="color:redN;">min_samples_split</span> - The minimum number of data points (here, patients) required to be in a node before that node can be split further. Helps to control overfitting by setting a minimum threshold for the number of samples required to split an internal node in a decision tree.This is another way to control overfitting by ensuring that every final decision is based on a reasonably sized group of patients.
    - <span style="color:red;">min_impurity_decrease</span> - A node will be split if this split induces a decrease of the impurity greater than or equal to this value. It sets a threshold for the impurity decrease a split must achieve in order to be considered. 

### Bayesian Search
- Bayesian search, also known as Bayesian Optimization, is a probabilistic model-based optimization method.
- It builds a model that describes the relationship between hyper parameters and performance with these hyperparameters. This model is then used to guide the search.
- We do not search every combination blindly but use the previous observations to predict which combination is optimal.
- Here we find `P(model_score | hyperparameters)` using the Bayes theorem.
- In this process we treat the hyperparameter tuning as an black-box optimization problem (the process of optimizing an objective function where the underlying function is unknown).
    - <p style="text-align:center;">θ* = argmax(f(θ))&ensp; &ensp; &ensp;θ ∈ H </p>


        - f(θ) is the objective function (such as accuracy after model is trained on hyperparameters `θ`)
        - H is the hyperparameter search space.
    - Instead of evaluating *f(θ)* everywhere, we approximate it with a probabilistic model (surrogate model).
        - We normally use the Gaussian Process(GP) to develop this model. A stochastic process defined as a collection of random variables, any finite number of which have a joint Gaussian (normal) distribution
        - So for any candidate θ, the surrogate model estimates 
             <p style="text-align:center;"> f(θ) ~ N(μ(θ),σ<sup>2</sup>(θ)) </p>
        - We don’t just predict "what is the score we expect", but also "how uncertain we are abut it".
        - 

- When it comes to using Bayesian principles in hyperparameter tuning the following steps are generally followed:
    - Pick a combination of hyperparameter values (our belief) and train the machine learning model.
    - Get the evidence (i.e., the score of the model)
    - Update our belief that can lead to model improvement.
    - Terminate when a stopping criteria is met (generally when a loss a quantity is minimized or classification accuracy is maximized).

### Random Search
- Grid search wastes time if only a few hyperparameters matter a lot — because it exhaustively checks every combination, even unimportant ones.
- With the same number of trials, random search, it is more likely to find near-optimal values because it explores a wider variety of points.
- Steps: 
    - Define the search space (grid of hyperparameter).
    - Decide the number of random samples to be drawn.
    - For each sample:
        - Train the model with that hyperparameter set.
        - Evaluate performance (validation accuracy, loss, etc.).
        - Select the best-performing set.   


# TRANSFORMERS
- Transformer is a revolutionary deep-learning model architechture with a key innovation of `self-attention mechanism`.
- Imagine reading a sentence that says: 
> "The animal did't cross the street because it was too tired."
- Attention here decides which words to focus on when processing the sentence.
- The transformer learns to automatically how much attention each word should pay to every other word in the sentence.
- The goal of self-attention is to allow our model to weigh the importance of other features, when we are looking at one feature.

#### Architechture
1) Encoder: It processes the input
2) Decoder: It generates the output

- Inside each encode/decoder block there is: 
    - A Self-Attention layer &rarr; It computes relationships between features and helps the model understand context.  
    &rarr; Each feature's representation is built by looking at other features
    - Feed-Forward Network &rarr; It is a small neural network that processes each feature representation.
    &rarr; Processes each feature independently and refines its meaning.
    - Add and Normalise &rarr; Each sub-layer is wrapped with a residual connection and layer normalisation.
    &rarr; In Residual connection input of the layer is added to its output preventing vanishing gradients and stabilising the training.
    &rarr; Layer Normalisation is applied to keep activations(of neurons) stable and improve convergence.kv


# TABNET 
- A deep learning model made by google, designed specifically to handle tabular data.
- Most deep learning models work great on images, text, and speech, but not tabular data. TabNet was created in order to create a neural network that works greatly on data in tabular form and gives the efficency of traditional models like RandomForest and Decision trees.
- TabNet uses attention to decide which feature (column) is important at each stage of prediction.
- Notations used: 
    - Let x ∈ R^{B×F} be the batch of raw features (B = batch size, F = number of features).
    - Nsteps = T is the number of decision steps.
    - M_t ∈ R^{B×F} = feature mask at step t (per sample, values in [0,1], sparse). (A feature mask is essentially a soft selection (attention) mechanism that assigns weights to input features at each decision ste)
    - p_t ∈ R^{B×F} = prior / feature availability at step t (starts as ones).
    - FeatureTransformer(·) = the small network that turns these masked features into a decision vector.
    - sparsemax(·) = sparse normalization (like softmax but produces exact zeros)
        - Softmax outputs values that are all strictly positive and sum to 1. So, it always gives a weight to every input, even if some inputs are unimportant.
        - Sparsemax, on the other hand, can assign exact zeros to unimportant inputs, leading to sparser, more interpretable attention distributions.   


- Feature Transformer: Learns complex feature representations through multiple layers of nonlinear transformations.
- Attentive Transformer: Uses a sparse attention mechanism to select the most relevant features for the next decision step.
- Decision Steps: The model processes data through multiple sequential steps, where each step focuses on different subsets of features.
- Shared & Step-specific Layers: Some layers share weights (for generalization), while others are step-specific (for flexibility).
- Interpretability: The attention masks show which features influence each prediction, providing clear model explanations.

- Accssible through `from pytorch_tabnet.tab_model import TabNetClassifier`.
- Parameter Exlpanation:
    - `n_d` is the decision step dimension. Output dimension of fetaure transformer. It can be thought as the no.of neurons used to reprsent processed features.   
    - `n_a` is the attention step dimension. Used in the attentive transformer and used to compute the feature mask for the next step. As recommeded in the paper it was introduced TabNet, n_a=n_d is a good choice.
    - `n_steps` is the number of decision steps in TabNet. Each step chooses which features to focus on, extracts useful information, passes itto the next step. More steps&rarr;deep reasoning but high computational cost.
    - `gamma` controls the relaxation of feature reuse constraint. Larger $\gamma$ &rarr;allows model to reuse features between steps, but lower $\gamma$ &rarr;each step forced to look at different features (columns).
    - `n_indeepndent` tells how many independent layers must be there in each feature transformer block.
    - `n_shared` Number of shared layers across decision steps. Shared layers help in learning common transformations across all step.
    - `optimizer_fn` tells us which optimizer we can use. TabNet uses Adam optimizer.
        - Adam extends Stochastic Gradient Descent(SGD) by using adaptive learning rates for each parameter. It uses mean(1st moment) and variance(2nd moment).
    - `optimizer_params` is the argument(s) for the optimizer, such as learning rate(lr).
    - `scheduler_params` is the paramter(s) for the learning rate scheduler; as we use Adam we need to reduce the lr(adaptive reduction) hence we specify the reduction step size and the reduction rate.
    - `scheduler_fn` Learning rate scheduler function, it gradually decreases learning rate to improve convergence.
    - `mask_type` tells the type of masking used in attention. generally sparsemax or entmax is used.
 
# EXPLAINABLE AI
- Explainable AI (XAI) is a field of artificial intelligence that focuses on creating systems and models that can explain their decisions in a way that humans can understand.
- Traditional AI models just gives it output with no explanation of its reasoning( can be understood as black box), but XAI explains all the factors that led to the decision taken.
- Due to the explanation given by XAI models debugging becomes relatively easier, we can ensure fairness by identifying the biases in the model, and meet regulations such as General Data Protection Regulation.

#### Types of Explainability
1) Global:
    - Understanding how the entire model works overall.
    -  XAI models provide a high-level understanding of how our AI model is making predictions. 
    - They normally summarize the relationship between inputs and predictions.
    - eg: “Which features are generally most important in predicting diabetes?”
2) Local:
    - Understanding why a specific prediction was made.
    - Models provide specific, instance-level explanations for individual predictions. 
    - They show the exact contribution of each feature for a given prediction. 
    - eg: “Why did the model classify this specific patient's glycemic control as bad?”

#### Techiniques in Exlpainable AI
1) Modesl-specific methods(intrinsic):
    - They are inherently interpretable models whose strucutre is easy to