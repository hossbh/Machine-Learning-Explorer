/* =====================================================================
   The history of each box of the family tree (Fig. 4) and of each topic (Fig. 5):
   one milestone = box, year, who, the work, the idea, and the topics it belongs to
   ===================================================================== */
const HIST = [];
const hm = (n, y, who, work, idea, t) => HIST.push({ n, y, who, work, idea, t: t || [], k: +(/\d{3,4}/.exec(y) || [0])[0], id: 'h' + HIST.length });

/* least squares and robust lines */
hm('ls', '1757', 'Roger Joseph Boscovich', 'on the shape of the Earth, with Christopher Maire', 'Fit a line to five arc measurements by making the sum of absolute deviations as small as possible, with the residuals summing to zero: the first robust fitting rule.', ['linreg']);
hm('ls', '1805', 'Adrien-Marie Legendre', 'Nouvelles méthodes pour la détermination des orbites des comètes', 'An appendix names and publishes the method of least squares: choose the unknowns that make the sum of squared errors smallest, which leads to linear normal equations.', ['linreg']);
hm('ls', '1809', 'Carl Friedrich Gauss', 'Theoria motus corporum coelestium', 'Justifies least squares by assuming normally distributed errors, and says he had used it since 1795, when he located the lost asteroid Ceres.', ['linreg']);
hm('ls', '1823', 'Carl Friedrich Gauss', 'Theoria combinationis observationum erroribus minimis obnoxiae', 'Among all unbiased linear estimates, least squares has the smallest variance, whatever the error distribution: the Gauss–Markov theorem.', ['linreg']);
hm('ls', '1886', 'Francis Galton', '“Regression towards mediocrity in hereditary stature”', 'Children of tall parents are tall, but less so: the slope of child on mid-parent height is about two thirds. The word regression comes from this paper.', ['linreg']);
hm('ls', '1896', 'Karl Pearson', '“Regression, heredity and panmixia”', 'The product-moment correlation coefficient r, and the regression slope written as r times the ratio of the standard deviations.', ['linreg']);
hm('ls', '1925', 'Ronald A. Fisher', 'Statistical Methods for Research Workers', 'Standard errors, t-tests and analysis of variance for regression coefficients: least squares becomes a tool of inference.', ['linreg']);
hm('ls', '1964', 'Peter J. Huber', '“Robust estimation of a location parameter”', 'A loss that is squared near zero and linear far out: nearly as efficient as least squares for normal errors and far less sensitive to outliers.', ['linreg']);

/* polynomials */
hm('poly', '1815', 'Joseph Diez Gergonne', 'on the application of least squares to the interpolation of sequences', 'The first study of how to fit polynomials by least squares and where to place the observations: the start of the design of experiments for regression.', ['poly']);
hm('poly', '1901', 'Carl Runge', '“Über empirische Funktionen und die Interpolation zwischen äquidistanten Ordinaten”', 'Interpolating 1/(1 + 25x²) at equally spaced points with ever higher degree makes the error at the ends grow without bound: Runge’s phenomenon.', ['poly']);
hm('poly', '1946', 'Isaac J. Schoenberg', '“Contributions to the problem of approximation of equidistant data by analytic functions”', 'Splines: join low-degree pieces smoothly instead of raising the degree of one polynomial.', ['poly']);
hm('poly', '1974', 'Hirotugu Akaike', '“A new look at the statistical model identification”', 'AIC: training fit minus a penalty for the number of parameters, an estimate of how well a model of each size will predict.', ['poly', 'cv']);

/* ridge and shrinkage */
hm('ridge', '1943', 'Andrey Tikhonov', '“On the stability of inverse problems”', 'Stabilise an ill-posed problem by adding a penalty on the size of the solution: Tikhonov regularisation, ridge regression in another field.', ['ridgelasso', 'regpath']);
hm('ridge', '1956', 'Charles Stein', '“Inadmissibility of the usual estimator for the mean of a multivariate normal distribution”', 'In three or more dimensions the sample mean can be beaten everywhere by shrinking it: a little bias can buy a large drop in variance.', ['ridgelasso', 'biasvar']);
hm('ridge', '1961', 'Willard James and Charles Stein', '“Estimation with quadratic loss”', 'The James–Stein estimator, an explicit shrinkage rule that dominates the sample mean.', ['biasvar']);
hm('ridge', '1970', 'Arthur E. Hoerl and Robert W. Kennard', '“Ridge regression: biased estimation for nonorthogonal problems”', 'Add λ to the diagonal of XᵀX: coefficients shrink, correlated columns stop fighting, and the prediction error can drop.', ['ridgelasso', 'regpath']);

/* lasso and paths */
hm('lasso', '1986', 'Fadil Santosa and William W. Symes', '“Linear inversion of band-limited reflection seismograms”', 'An L1 penalty recovers sparse spikes in seismic records: the idea of the lasso, in geophysics.', ['regpath']);
hm('lasso', '1996', 'Robert Tibshirani', '“Regression shrinkage and selection via the lasso”', 'Penalise the sum of absolute coefficients: the diamond-shaped constraint makes some coefficients exactly zero, so the lasso shrinks and selects at once.', ['ridgelasso', 'regpath']);
hm('lasso', '2004', 'Bradley Efron, Trevor Hastie, Iain Johnstone and Robert Tibshirani', '“Least angle regression”', 'LARS traces the whole piecewise-linear lasso path for the cost of one least-squares fit.', ['regpath']);
hm('lasso', '2005', 'Hui Zou and Trevor Hastie', '“Regularization and variable selection via the elastic net”', 'Mix the L1 and L2 penalties: sparse like the lasso, but correlated columns enter together.', ['ridgelasso', 'regpath']);
hm('lasso', '2006', 'David Donoho; Emmanuel Candès, Justin Romberg and Terence Tao', 'compressed sensing', 'Under conditions on the design, L1 minimisation recovers a sparse signal exactly from far fewer measurements than unknowns.', ['ridgelasso']);
hm('lasso', '2010', 'Jerome Friedman, Trevor Hastie and Robert Tibshirani', '“Regularization paths for generalized linear models via coordinate descent”', 'glmnet: cycle through the coefficients with soft thresholding and warm starts along a grid of λ. The method used on this page.', ['regpath', 'ridgelasso']);

/* logistic regression */
hm('logistic', '1838', 'Pierre-François Verhulst', '“Notice sur la loi que la population suit dans son accroissement”', 'The logistic curve, for a population whose growth slows as it approaches a ceiling.', ['logistic']);
hm('logistic', '1934', 'Chester Bliss', '“The method of probits”', 'Model the share of insects killed by a dose with a normal curve: regression for a yes-or-no outcome.', ['logistic']);
hm('logistic', '1944', 'Joseph Berkson', '“Application of the logistic function to bio-assay”', 'The logistic in place of the normal curve; Berkson coins the word logit.', ['logistic']);
hm('logistic', '1958', 'David R. Cox', '“The regression analysis of binary sequences”', 'Logistic regression on several explanatory variables, fitted by maximum likelihood.', ['logistic']);
hm('logistic', '1972', 'John Nelder and Robert Wedderburn', '“Generalized linear models”', 'Linear, logistic and Poisson regression as one family, all fitted by iteratively reweighted least squares.', ['logistic']);

/* support vector machines */
hm('svm', '1909', 'James Mercer', '“Functions of positive and negative type”', 'Mercer’s theorem: a positive-definite kernel is an inner product in some feature space, the fact behind the kernel trick.', ['svm']);
hm('svm', '1963', 'Vladimir Vapnik and Alexander Lerner', '“Pattern recognition using generalized portrait method”', 'The optimal separating hyperplane: of all lines that separate two classes, take the one farthest from both.', ['svm']);
hm('svm', '1964', 'Mark Aizerman, Emmanuel Braverman and Lev Rozonoer', 'the method of potential functions', 'Learning with a kernel: compare a new point with the training points through a similarity function.', ['svm']);
hm('svm', '1971', 'Vladimir Vapnik and Alexey Chervonenkis', '“On the uniform convergence of relative frequencies of events to their probabilities”', 'The VC dimension measures a model class’s capacity and bounds the gap between training and test error.', ['svm', 'biasvar']);
hm('svm', '1992', 'Bernhard Boser, Isabelle Guyon and Vladimir Vapnik', '“A training algorithm for optimal margin classifiers”', 'Maximum-margin separation in a kernel’s feature space: curved boundaries from a convex problem.', ['svm']);
hm('svm', '1995', 'Corinna Cortes and Vladimir Vapnik', '“Support-vector networks”', 'The soft margin: allow some points inside the margin or on the wrong side, at a cost C each.', ['svm']);
hm('svm', '1998', 'John Platt', 'sequential minimal optimization', 'SMO trains an SVM by solving tiny two-variable problems in turn, making SVMs practical on large data.', ['svm']);

/* Bayes and naive Bayes */
hm('bayes', '1763', 'Thomas Bayes (published by Richard Price)', '“An essay towards solving a problem in the doctrine of chances”', 'How to reason from an observed frequency back to the unknown probability that produced it.', ['nbayes']);
hm('bayes', '1774', 'Pierre-Simon Laplace', '“Mémoire sur la probabilité des causes par les événements”', 'The probability of a cause is proportional to the probability it gives to what was seen: Bayes’ rule in its modern form.', ['nbayes']);
hm('bayes', '1812', 'Pierre-Simon Laplace', 'Théorie analytique des probabilités', 'Inverse probability applied to astronomy, demography and juries; the rule of succession, (k + 1)/(n + 2), an early smoothed estimate.', ['nbayes']);
hm('nb', '1961', 'M. E. Maron', '“Automatic indexing: an experimental inquiry”', 'Assign documents to subject categories from their words by Bayes’ rule, treating the words as independent: naive Bayes for text.', ['nbayes']);
hm('nb', '1997', 'Pedro Domingos and Michael Pazzani', '“On the optimality of the simple Bayesian classifier under zero-one loss”', 'Why naive Bayes classifies well even when its independence assumption is badly wrong: only the ranking of the classes has to be right.', ['nbayes']);
hm('nb', '1998', 'Mehran Sahami, Susan Dumais, David Heckerman and Eric Horvitz', '“A Bayesian approach to filtering junk e-mail”', 'Naive Bayes on the words of a message separates spam from legitimate mail.', ['nbayes']);
hm('nb', '2002', 'Paul Graham', '“A plan for spam”', 'A widely read essay that made Bayesian spam filters standard in mail software.', ['nbayes']);

/* discriminant analysis */
hm('lda', '1936', 'Ronald A. Fisher', '“The use of multiple measurements in taxonomic problems”', 'The linear combination of measurements that best separates two species of iris, relative to the spread within each: linear discriminant analysis, and the iris data.', ['lda']);
hm('lda', '1936', 'Prasanta Chandra Mahalanobis', '“On the generalised distance in statistics”', 'A distance that accounts for the correlation of the variables: the yardstick of Gaussian classifiers.', ['lda', 'gmm']);
hm('lda', '1948', 'C. R. Rao', '“The utilization of multiple measurements in problems of biological classification”', 'Discriminant analysis for more than two groups.', ['lda']);
hm('lda', '1989', 'Jerome Friedman', '“Regularized discriminant analysis”', 'Shrink each class’s covariance toward a shared one: between LDA and QDA, chosen by cross-validation.', ['lda']);

/* nearest neighbours */
hm('knn', '1951', 'Evelyn Fix and Joseph Hodges', '“Discriminatory analysis: nonparametric discrimination”', 'Classify a point by the majority among its nearest training points, with no model of the classes at all.', ['knn']);
hm('knn', '1964', 'Elizbar Nadaraya; Geoffrey Watson', 'kernel regression', 'Predict a number as a weighted average of the training targets, weights falling with distance.', ['knn']);
hm('knn', '1967', 'Thomas Cover and Peter Hart', '“Nearest neighbor pattern classification”', 'With enough data the one-nearest-neighbour rule errs at most twice as often as the best possible classifier.', ['knn']);
hm('knn', '1975', 'Jon Louis Bentley', '“Multidimensional binary search trees used for associative searching”', 'k-d trees find nearest neighbours without comparing against every point.', ['knn']);

/* ROC and metrics */
hm('roc', '1947', 'Jacob Yerushalmy', '“Statistical problems in assessing methods of medical diagnosis”', 'Sensitivity and specificity, for reading chest X-rays for tuberculosis.', ['metrics']);
hm('roc', '1950', 'W. J. Youden', '“Index for rating diagnostic tests”', 'J = sensitivity + specificity − 1: one number for a test, and a way to choose its threshold.', ['metrics', 'roc']);
hm('roc', '1954', 'W. W. Peterson, T. G. Birdsall and W. C. Fox', '“The theory of signal detectability”', 'Radar detection as a trade-off between hits and false alarms, drawn as the receiver operating characteristic.', ['roc']);
hm('roc', '1954', 'Wilson P. Tanner and John A. Swets', '“A decision-making theory of visual detection”', 'Signal detection theory moves into psychology: the ROC separates what an observer can see from how cautious they are.', ['roc']);
hm('roc', '1955', 'Allen Kent, Madeline Berry, Fred Luehrs and J. W. Perry', '“Machine literature searching VIII: operational criteria for designing information retrieval systems”', 'Measures of how much of what is retrieved is relevant and how much of what is relevant is retrieved: precision and recall.', ['metrics']);
hm('roc', '1960', 'Jacob Cohen', '“A coefficient of agreement for nominal scales”', 'Kappa: agreement corrected for what chance alone would give.', ['metrics']);
hm('roc', '1975', 'Brian W. Matthews', '“Comparison of the predicted and observed secondary structure of T4 phage lysozyme”', 'A correlation between predicted and true classes from the four cells of the confusion matrix: the Matthews correlation coefficient.', ['metrics']);
hm('roc', '1979', 'C. J. van Rijsbergen', 'Information Retrieval, 2nd edition', 'The effectiveness measure behind F1, the harmonic mean of precision and recall.', ['metrics']);
hm('roc', '1982', 'James Hanley and Barbara McNeil', '“The meaning and use of the area under a receiver operating characteristic (ROC) curve”', 'The AUC equals the probability that a random diseased case scores higher than a random healthy one (the Mann–Whitney statistic).', ['roc']);
hm('roc', '1997', 'Andrew P. Bradley', '“The use of the area under the ROC curve in the evaluation of machine learning algorithms”', 'AUC as a threshold-free way to compare classifiers.', ['roc']);
hm('roc', '2006', 'Jesse Davis and Mark Goadrich', '“The relationship between precision–recall and ROC curves”', 'A curve dominates in ROC space exactly when it dominates in precision–recall space, but PR curves show more when positives are rare.', ['roc', 'metrics']);
hm('roc', '2006', 'Tom Fawcett', '“An introduction to ROC analysis”', 'The standard tutorial on ROC curves for machine learning.', ['roc']);

/* cross-validation */
hm('cv', '1931', 'S. C. Larson', '“The shrinkage of the coefficient of multiple correlation”', 'A regression fitted on one half of the data predicts the other half less well than it fits its own: the first hold-out check.', ['cv']);
hm('cv', '1968', 'Peter Lachenbruch and M. Ray Mickey', '“Estimation of error rates in discriminant analysis”', 'Leave each case out in turn, classify it with a rule fitted to the rest: leave-one-out.', ['cv']);
hm('cv', '1974', 'Mervyn Stone', '“Cross-validatory choice and assessment of statistical predictions”', 'Use cross-validation both to choose a model and to assess it.', ['cv']);
hm('cv', '1975', 'Seymour Geisser', '“The predictive sample reuse method with applications”', 'Repeatedly split the sample, predict the held-out part, and judge models by predictive accuracy.', ['cv']);
hm('cv', '1979', 'Bradley Efron', '“Bootstrap methods: another look at the jackknife”', 'Resample the data with replacement to see how an estimate would vary: the bootstrap.', ['cv']);
hm('cv', '1984', 'Leo Breiman, Jerome Friedman, Richard Olshen and Charles Stone', 'Classification and Regression Trees', 'Prune trees by cross-validation, and prefer the simplest tree within one standard error of the best.', ['cv', 'dtree']);
hm('cv', '1995', 'Ron Kohavi', '“A study of cross-validation and bootstrap for accuracy estimation and model selection”', 'Ten-fold stratified cross-validation recommended as the practical default.', ['cv']);

/* bias and variance */
hm('bv', '1984', 'Leslie Valiant', '“A theory of the learnable”', 'Probably approximately correct learning: how much data a class of rules needs before it generalises.', ['biasvar']);
hm('bv', '1992', 'Stuart Geman, Elie Bienenstock and René Doursat', '“Neural networks and the bias/variance dilemma”', 'Expected error = bias² + variance + noise: flexible models trade bias for variance.', ['biasvar']);
hm('bv', '1996', 'Leo Breiman', '“Bagging predictors”', 'Average models fitted to bootstrap samples: the variance falls, the bias stays.', ['biasvar', 'forest']);
hm('bv', '2019', 'Mikhail Belkin, Daniel Hsu, Siyuan Ma and Soumik Mandal', '“Reconciling modern machine-learning practice and the classical bias–variance trade-off”', 'Double descent: past the point of fitting the training data exactly, the test error can fall again.', ['biasvar']);

/* gradient descent */
hm('gd', '1847', 'Augustin-Louis Cauchy', '“Méthode générale pour la résolution des systèmes d’équations simultanées”', 'Move the unknowns a small step against the gradient of a sum of squares, again and again: gradient descent.', ['gd']);
hm('gd', '1960', 'Howard H. Rosenbrock', '“An automatic method for finding the greatest or least value of a function”', 'A curved valley, (1 − x)² + 100(y − x²)², that has tested optimisers ever since.', ['gd']);
hm('gd', '1964', 'Boris Polyak', '“Some methods of speeding up the convergence of iteration methods”', 'The heavy ball: add a fraction of the previous step, momentum.', ['gd']);
hm('gd', '1983', 'Yurii Nesterov', '“A method for solving the convex programming problem with convergence rate O(1/k²)”', 'Take the gradient at the look-ahead point: accelerated gradient descent, optimal among first-order methods.', ['gd']);
hm('gd', '2011', 'John Duchi, Elad Hazan and Yoram Singer', '“Adaptive subgradient methods for online learning and stochastic optimization”', 'AdaGrad: divide each coordinate’s step by the root of its summed squared gradients.', ['gd']);
hm('gd', '2012', 'Geoffrey Hinton (with Tijmen Tieleman)', 'Neural Networks for Machine Learning, lecture 6.5', 'RMSProp: like AdaGrad, but with a moving average, so the steps do not shrink forever.', ['gd']);
hm('gd', '2014', 'Yann Dauphin, Razvan Pascanu, Caglar Gulcehre, Kyunghyun Cho, Surya Ganguli and Yoshua Bengio', '“Identifying and attacking the saddle point problem in high-dimensional non-convex optimization”', 'In high dimensions saddle points, not poor local minima, are what slows training down.', ['gd']);
hm('gd', '2014', 'Diederik Kingma and Jimmy Ba', '“Adam: a method for stochastic optimization”', 'Momentum and RMSProp combined, with bias correction: the default optimiser for neural networks.', ['gd']);

/* stochastic gradient */
hm('sgd', '1951', 'Herbert Robbins and Sutton Monro', '“A stochastic approximation method”', 'Find a root from noisy measurements by steps that shrink like 1/t: the basis of stochastic gradient descent.', ['gd']);
hm('sgd', '1952', 'Jack Kiefer and Jacob Wolfowitz', '“Stochastic estimation of the maximum of a regression function”', 'Climb toward a maximum using only noisy function values.', ['gd']);
hm('sgd', '1960', 'Bernard Widrow and Marcian Hoff', '“Adaptive switching circuits”', 'The least-mean-squares rule: update the weights after every example by the error times the input.', ['gd', 'perceptron']);
hm('sgd', '2010', 'Léon Bottou', '“Large-scale machine learning with stochastic gradient descent”', 'With huge data, many cheap noisy steps beat a few exact ones.', ['gd']);

/* perceptron */
hm('perc', '1943', 'Warren McCulloch and Walter Pitts', '“A logical calculus of the ideas immanent in nervous activity”', 'A neuron as a threshold unit: fire if the weighted sum of inputs exceeds a threshold. Networks of them compute logic.', ['perceptron']);
hm('perc', '1949', 'Donald Hebb', 'The Organization of Behavior', 'Cells that fire together wire together: learning by strengthening connections.', ['perceptron']);
hm('perc', '1958', 'Frank Rosenblatt', '“The perceptron: a probabilistic model for information storage and organization in the brain”', 'A threshold unit that learns its weights from mistakes, built as the Mark I machine.', ['perceptron']);
hm('perc', '1962', 'Albert Novikoff', '“On convergence proofs on perceptrons”', 'If the classes can be separated with a margin, the perceptron makes a bounded number of mistakes.', ['perceptron']);
hm('perc', '1969', 'Marvin Minsky and Seymour Papert', 'Perceptrons', 'A single-layer perceptron cannot compute XOR or connectedness; funding for neural networks dried up for a decade.', ['perceptron', 'mlp']);

/* backpropagation and deep networks */
hm('bp', '1967', 'Shun-ichi Amari', '“A theory of adaptive pattern classifiers”', 'Stochastic gradient descent to train a network with a hidden layer.', ['mlp']);
hm('bp', '1970', 'Seppo Linnainmaa', 'master’s thesis, University of Helsinki', 'Reverse-mode automatic differentiation: the gradient of any program at the cost of a few evaluations.', ['mlp']);
hm('bp', '1974', 'Paul Werbos', 'Beyond Regression (PhD thesis, Harvard)', 'Back-propagating derivatives through a network of functions to train it.', ['mlp']);
hm('bp', '1986', 'David Rumelhart, Geoffrey Hinton and Ronald Williams', '“Learning representations by back-propagating errors”', 'Backpropagation trains hidden units that discover useful features; multilayer networks return.', ['mlp', 'autoenc']);
hm('bp', '1989', 'George Cybenko; Kurt Hornik, Maxwell Stinchcombe and Halbert White', 'universal approximation theorems', 'One hidden layer with enough units can approximate any continuous function on a bounded region.', ['mlp']);
hm('bp', '2010', 'Xavier Glorot and Yoshua Bengio', '“Understanding the difficulty of training deep feedforward neural networks”', 'Scale the initial weights by the layer widths so signals neither vanish nor explode.', ['mlp']);
hm('bp', '2010', 'Vinod Nair and Geoffrey Hinton', '“Rectified linear units improve restricted Boltzmann machines”', 'ReLU, max(0, z): simple, and its gradient does not vanish for positive inputs.', ['mlp']);
hm('bp', '2014', 'Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov', '“Dropout: a simple way to prevent neural networks from overfitting”', 'Switch off random units during training: a cheap ensemble.', ['mlp']);
hm('bp', '2015', 'Sergey Ioffe and Christian Szegedy', '“Batch normalization”', 'Normalise each layer’s inputs over the mini-batch: deeper networks train faster.', ['mlp']);

/* convolutional networks */
hm('cnn', '1959', 'David Hubel and Torsten Wiesel', '“Receptive fields of single neurones in the cat’s striate cortex”', 'Cells in the visual cortex respond to edges at particular orientations in small patches of the visual field.', ['cnn']);
hm('cnn', '1968', 'Irwin Sobel and Gary Feldman', 'an isotropic 3×3 image gradient operator', 'The Sobel filter: a 3×3 convolution that finds edges, the kind of filter a CNN learns in its first layer.', ['cnn']);
hm('cnn', '1980', 'Kunihiko Fukushima', '“Neocognitron”', 'Layers of local feature detectors with shared weights, alternating with pooling: the architecture of the CNN, trained without backpropagation.', ['cnn']);
hm('cnn', '1989', 'Yann LeCun and colleagues', '“Backpropagation applied to handwritten zip code recognition”', 'A convolutional network trained end to end by backpropagation reads digits on US mail.', ['cnn']);
hm('cnn', '1998', 'Yann LeCun, Léon Bottou, Yoshua Bengio and Patrick Haffner', '“Gradient-based learning applied to document recognition”', 'LeNet-5 and the MNIST digits; deployed to read cheques.', ['cnn']);
hm('cnn', '2009', 'Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li and Li Fei-Fei', '“ImageNet: a large-scale hierarchical image database”', 'Millions of labelled photographs in thousands of classes, and a yearly challenge.', ['cnn']);
hm('cnn', '2012', 'Alex Krizhevsky, Ilya Sutskever and Geoffrey Hinton', '“ImageNet classification with deep convolutional neural networks”', 'AlexNet, trained on GPUs with ReLU and dropout, cuts the ImageNet error by a third: the deep-learning era begins.', ['cnn']);
hm('cnn', '2014', 'Matthew Zeiler and Rob Fergus', '“Visualizing and understanding convolutional networks”', 'Early layers learn edges and colour blobs, later ones textures, parts and objects.', ['cnn']);
hm('cnn', '2016', 'Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun', '“Deep residual learning for image recognition”', 'Skip connections let networks of a hundred layers and more train.', ['cnn']);

/* autoencoders */
hm('ae', '1987', 'Dana Ballard', '“Modular learning in neural networks”', 'Train a network to reproduce its input through a narrow hidden layer: the autoencoder.', ['autoenc']);
hm('ae', '1989', 'Pierre Baldi and Kurt Hornik', '“Neural networks and principal component analysis”', 'A linear autoencoder learns the same subspace as PCA, and its error surface has no bad local minima.', ['autoenc', 'pca']);
hm('ae', '2006', 'Geoffrey Hinton and Ruslan Salakhutdinov', '“Reducing the dimensionality of data with neural networks”', 'Deep autoencoders, pre-trained layer by layer, give far better codes than PCA.', ['autoenc']);
hm('ae', '2008', 'Pascal Vincent, Hugo Larochelle, Yoshua Bengio and Pierre-Antoine Manzagol', '“Extracting and composing robust features with denoising autoencoders”', 'Corrupt the input and train to restore it: the code must capture structure, not copy pixels.', ['autoenc']);
hm('ae', '2013', 'Diederik Kingma and Max Welling', '“Auto-encoding variational Bayes”', 'The variational autoencoder: codes become distributions, and decoding random codes generates new data.', ['autoenc']);

/* recurrent networks */
hm('rnn', '1982', 'John Hopfield', '“Neural networks and physical systems with emergent collective computational abilities”', 'A network with feedback settles into stored patterns: associative memory.', ['rnn']);
hm('rnn', '1986', 'Michael I. Jordan', '“Serial order: a parallel distributed processing approach”', 'Feed a network’s output back as input to produce sequences.', ['rnn']);
hm('rnn', '1990', 'Jeffrey Elman', '“Finding structure in time”', 'A simple recurrent network whose hidden state is copied back each step learns word boundaries and grammatical categories.', ['rnn']);
hm('rnn', '1990', 'Paul Werbos', '“Backpropagation through time: what it does and how to do it”', 'Unroll the recurrence in time and backpropagate through the copies.', ['rnn']);
hm('rnn', '1991', 'Sepp Hochreiter', 'diploma thesis, Technical University of Munich', 'Gradients through many time steps shrink or blow up exponentially: the vanishing-gradient problem.', ['rnn']);
hm('rnn', '1994', 'Yoshua Bengio, Patrice Simard and Paolo Frasconi', '“Learning long-term dependencies with gradient descent is difficult”', 'Storing information robustly and learning it by gradient descent pull in opposite directions.', ['rnn']);

/* LSTM */
hm('lstm', '1997', 'Sepp Hochreiter and Jürgen Schmidhuber', '“Long short-term memory”', 'A memory cell with gated input and output, whose error flows back unchanged: long-range dependencies become learnable.', ['rnn']);
hm('lstm', '2000', 'Felix Gers, Jürgen Schmidhuber and Fred Cummins', '“Learning to forget: continual prediction with LSTM”', 'The forget gate, so the cell can reset itself.', ['rnn']);
hm('lstm', '2013', 'Alex Graves, Abdel-rahman Mohamed and Geoffrey Hinton', '“Speech recognition with deep recurrent neural networks”', 'Deep bidirectional LSTMs set a record on the TIMIT speech benchmark.', ['rnn']);
hm('lstm', '2014', 'Kyunghyun Cho and colleagues', '“Learning phrase representations using RNN encoder–decoder for statistical machine translation”', 'The gated recurrent unit (GRU), a lighter LSTM.', ['rnn']);
hm('lstm', '2014', 'Ilya Sutskever, Oriol Vinyals and Quoc Le', '“Sequence to sequence learning with neural networks”', 'One LSTM reads a sentence into a vector, another writes the translation.', ['rnn', 'attention']);

/* attention and transformers */
hm('attn', '2014', 'Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio', '“Neural machine translation by jointly learning to align and translate”', 'Attention: at each output word, look back over all input words with learned weights, instead of squeezing the sentence into one vector.', ['attention']);
hm('attn', '2015', 'Minh-Thang Luong, Hieu Pham and Christopher Manning', '“Effective approaches to attention-based neural machine translation”', 'Dot-product attention scores, simpler and faster.', ['attention']);
hm('attn', '2017', 'Ashish Vaswani and colleagues', '“Attention is all you need”', 'The transformer: self-attention with queries, keys and values, several heads, positional encodings and no recurrence.', ['attention']);
hm('attn', '2018', 'Alec Radford, Karthik Narasimhan, Tim Salimans and Ilya Sutskever', '“Improving language understanding by generative pre-training”', 'GPT: pre-train a transformer to predict the next word, then fine-tune it.', ['attention']);
hm('attn', '2018', 'Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova', '“BERT: pre-training of deep bidirectional transformers for language understanding”', 'Pre-train by filling in masked words; one model fine-tunes to many tasks.', ['attention']);
hm('attn', '2020', 'Tom Brown and colleagues', '“Language models are few-shot learners”', 'GPT-3: a 175-billion-parameter transformer performs new tasks from a few examples in its prompt.', ['attention']);
hm('attn', '2020', 'Alexey Dosovitskiy and colleagues', '“An image is worth 16x16 words”', 'The vision transformer: attention over image patches rivals convolutional networks.', ['attention', 'cnn']);

/* decision trees */
hm('dtree', '1912', 'Corrado Gini', 'Variabilità e mutabilità', 'A measure of inequality whose form, 1 − Σ p², became the Gini impurity used to split trees.', ['dtree']);
hm('dtree', '1948', 'Claude Shannon', '“A mathematical theory of communication”', 'Entropy, −Σ p log p, the information criterion of ID3 and C4.5.', ['dtree']);
hm('dtree', '1963', 'James Morgan and John Sonquist', '“Problems in the analysis of survey data, and a proposal”', 'AID: split a survey sample in two again and again to explain a response, the first regression tree.', ['dtree']);
hm('dtree', '1966', 'Earl Hunt, Janet Marin and Philip Stone', 'Experiments in Induction', 'The concept learning system: grow a decision tree from examples.', ['dtree']);
hm('dtree', '1984', 'Leo Breiman, Jerome Friedman, Richard Olshen and Charles Stone', 'Classification and Regression Trees', 'CART: binary splits by Gini impurity or squared error, grow large, then prune back by cost-complexity and cross-validation.', ['dtree', 'gboost']);
hm('dtree', '1986', 'J. Ross Quinlan', '“Induction of decision trees”', 'ID3: choose the split with the largest information gain.', ['dtree']);
hm('dtree', '1993', 'J. Ross Quinlan', 'C4.5: Programs for Machine Learning', 'Gain ratio, numeric attributes, missing values and pruning; long the most used tree learner.', ['dtree']);

/* random forests */
hm('rf', '1995', 'Tin Kam Ho', '“Random decision forests”', 'Grow many trees on random subsets of the features and let them vote.', ['forest']);
hm('rf', '1997', 'Yali Amit and Donald Geman', '“Shape quantization and recognition with randomized trees”', 'Randomised trees for recognising handwritten shapes.', ['forest']);
hm('rf', '1998', 'Tin Kam Ho', '“The random subspace method for constructing decision forests”', 'Each tree sees a random subspace of the features, so the trees disagree usefully.', ['forest']);
hm('rf', '2001', 'Leo Breiman', '“Random forests”', 'Bootstrap samples plus a random subset of features at every split, out-of-bag error and variable importance: a strong default on tables.', ['forest']);
hm('rf', '2006', 'Pierre Geurts, Damien Ernst and Louis Wehenkel', '“Extremely randomized trees”', 'Choose the split thresholds at random too: faster, and often as accurate.', ['forest']);

/* AdaBoost */
hm('ada', '1989', 'Michael Kearns and Leslie Valiant', 'the weak-learning question', 'Can learners that are only slightly better than chance be combined into one that is arbitrarily accurate?', ['adaboost']);
hm('ada', '1990', 'Robert Schapire', '“The strength of weak learnability”', 'Yes: the first boosting algorithm.', ['adaboost']);
hm('ada', '1997', 'Yoav Freund and Robert Schapire', '“A decision-theoretic generalization of on-line learning and an application to boosting”', 'AdaBoost: reweight the training points toward the mistakes and weight each round’s vote by its accuracy.', ['adaboost']);
hm('ada', '2000', 'Jerome Friedman, Trevor Hastie and Robert Tibshirani', '“Additive logistic regression: a statistical view of boosting”', 'AdaBoost is stagewise fitting of an additive model under exponential loss.', ['adaboost', 'gboost']);
hm('ada', '2001', 'Paul Viola and Michael Jones', '“Rapid object detection using a boosted cascade of simple features”', 'Boosted rectangle features find faces in real time; the detector shipped in cameras.', ['adaboost']);
hm('ada', '2003', 'Yoav Freund and Robert Schapire', 'the Gödel Prize', 'Awarded for AdaBoost.', ['adaboost']);

/* gradient boosting */
hm('gb', '2000', 'Llew Mason, Jonathan Baxter, Peter Bartlett and Marcus Frean', '“Boosting algorithms as gradient descent”', 'Boosting is gradient descent in the space of functions.', ['gboost']);
hm('gb', '2001', 'Jerome Friedman', '“Greedy function approximation: a gradient boosting machine”', 'Fit each new tree to the negative gradient of any differentiable loss, and add it with a small learning rate.', ['gboost']);
hm('gb', '2002', 'Jerome Friedman', '“Stochastic gradient boosting”', 'Fit each tree on a random half of the data: faster and more accurate.', ['gboost']);
hm('gb', '2016', 'Tianqi Chen and Carlos Guestrin', '“XGBoost: a scalable tree boosting system”', 'Second-order steps, regularised leaves and fast sparse-aware splitting; dominant in data-science competitions.', ['gboost']);
hm('gb', '2017', 'Guolin Ke and colleagues', '“LightGBM: a highly efficient gradient boosting decision tree”', 'Histogram splits and leaf-wise growth for very large data.', ['gboost']);
hm('gb', '2018', 'Liudmila Prokhorenkova and colleagues', '“CatBoost: unbiased boosting with categorical features”', 'Ordered boosting and target statistics for categorical columns.', ['gboost']);

/* k-means */
hm('km', '1956', 'Hugo Steinhaus', '“Sur la division des corps matériels en parties”', 'Divide a body into parts that minimise the moment of inertia about their centres: the k-means objective.', ['kmeans']);
hm('km', '1957', 'Stuart Lloyd', 'Bell Labs memo on PCM quantisation, published 1982', 'Alternate: assign each value to the nearest level, move each level to the mean of its values. Lloyd’s algorithm.', ['kmeans']);
hm('km', '1965', 'Edward Forgy', '“Cluster analysis of multivariate data: efficiency versus interpretability of classifications”', 'The same alternating algorithm for clustering data.', ['kmeans']);
hm('km', '1967', 'James MacQueen', '“Some methods for classification and analysis of multivariate observations”', 'Coins the name k-means.', ['kmeans']);
hm('km', '1985', 'Lawrence Hubert and Phipps Arabie', '“Comparing partitions”', 'The adjusted Rand index: agreement between two clusterings, corrected for chance.', ['kmeans', 'hier', 'dbscan', 'gmm']);
hm('km', '1987', 'Peter Rousseeuw', '“Silhouettes: a graphical aid to the interpretation and validation of cluster analysis”', 'How much closer each point is to its own cluster than to the next one; a guide to the number of clusters.', ['kmeans']);
hm('km', '2007', 'David Arthur and Sergei Vassilvitskii', '“k-means++: the advantages of careful seeding”', 'Spread the starting centres out at random by squared distance: provably near the best clustering.', ['kmeans']);

/* Gaussian mixtures and EM */
hm('em', '1894', 'Karl Pearson', '“Contributions to the mathematical theory of evolution”', 'Splits the forehead measurements of Naples crabs into a mixture of two normal curves by the method of moments.', ['gmm']);
hm('em', '1977', 'Arthur Dempster, Nan Laird and Donald Rubin', '“Maximum likelihood from incomplete data via the EM algorithm”', 'Alternate expectation and maximisation; each round cannot lower the likelihood.', ['gmm']);
hm('em', '1978', 'Gideon Schwarz', '“Estimating the dimension of a model”', 'BIC: log-likelihood minus half the number of parameters times log n, used to choose the number of components.', ['gmm']);
hm('em', '1983', 'C. F. Jeff Wu', '“On the convergence properties of the EM algorithm”', 'When and to what EM converges, including the cases of local maxima.', ['gmm']);
hm('em', '2002', 'Chris Fraley and Adrian Raftery', '“Model-based clustering, discriminant analysis, and density estimation”', 'Gaussian mixtures with constrained covariances, chosen by BIC: the mclust approach.', ['gmm']);

/* hierarchical clustering */
hm('hier', '1951', 'Kazimierz Florek, Jan Łukaszewicz, Julian Perkal, Hugo Steinhaus and Stefan Zubrzycki', '“Sur la liaison et la division des points d’un ensemble fini”', 'Join points through their shortest links: single linkage, and the minimum spanning tree.', ['hier']);
hm('hier', '1958', 'Robert Sokal and Charles Michener', '“A statistical method for evaluating systematic relationships”', 'Average linkage (UPGMA) to build trees of species from their traits.', ['hier']);
hm('hier', '1963', 'Joe H. Ward', '“Hierarchical grouping to optimize an objective function”', 'Merge the two clusters whose union increases the within-cluster sum of squares least.', ['hier']);
hm('hier', '1963', 'Robert Sokal and Peter Sneath', 'Principles of Numerical Taxonomy', 'Classify organisms by many equally weighted traits and clustering: numerical taxonomy.', ['hier']);
hm('hier', '1967', 'G. N. Lance and W. T. Williams', '“A general theory of classificatory sorting strategies”', 'One update formula covers single, complete, average and Ward linkage.', ['hier']);
hm('hier', '1969', 'John Gower and Gavin Ross', '“Minimum spanning trees and single linkage cluster analysis”', 'Single-linkage clusters are the pieces left by cutting the longest edges of the minimum spanning tree.', ['hier']);

/* density clustering */
hm('dbscan', '1975', 'Keinosuke Fukunaga and Larry Hostetler', '“The estimation of the gradient of a density function”', 'Mean shift: move each point uphill on the estimated density; clusters are the hills.', ['dbscan']);
hm('dbscan', '1975', 'John Hartigan', 'Clustering Algorithms', 'Clusters as connected regions where the density is above a level.', ['dbscan']);
hm('dbscan', '1996', 'Martin Ester, Hans-Peter Kriegel, Jörg Sander and Xiaowei Xu', '“A density-based algorithm for discovering clusters in large spatial databases with noise”', 'DBSCAN: core points have at least minPts neighbours within ε; clusters are chains of core points; the rest is noise.', ['dbscan']);
hm('dbscan', '1999', 'Mihael Ankerst, Markus Breunig, Hans-Peter Kriegel and Jörg Sander', '“OPTICS: ordering points to identify the clustering structure”', 'One ordering of the points shows the clusters for every ε at once.', ['dbscan']);
hm('dbscan', '2013', 'Ricardo Campello, Davoud Moulavi and Jörg Sander', '“Density-based clustering based on hierarchical density estimates”', 'HDBSCAN: a hierarchy over all densities, cut where clusters are most stable.', ['dbscan']);
hm('dbscan', '2014', 'ACM SIGKDD', 'Test of Time Award', 'Awarded to the 1996 DBSCAN paper.', ['dbscan']);

/* PCA */
hm('pca', '1901', 'Karl Pearson', '“On lines and planes of closest fit to systems of points in space”', 'The line or plane that minimises the perpendicular distances to the points: principal components.', ['pca']);
hm('pca', '1904', 'Charles Spearman', '“General intelligence, objectively determined and measured”', 'One common factor explains the correlations among test scores: factor analysis.', ['pca']);
hm('pca', '1929', 'Richard von Mises and Hilda Pollaczek-Geiringer', '“Praktische Verfahren der Gleichungsauflösung”', 'Power iteration: multiply by the matrix again and again to find its dominant eigenvector, as this page does.', ['pca']);
hm('pca', '1933', 'Harold Hotelling', '“Analysis of a complex of statistical variables into principal components”', 'Principal components as the eigenvectors of the correlation matrix, ordered by variance.', ['pca']);
hm('pca', '1936', 'Carl Eckart and Gale Young', '“The approximation of one matrix by another of lower rank”', 'The truncated singular value decomposition is the best low-rank approximation.', ['pca']);
hm('pca', '1965', 'Gene Golub and William Kahan', '“Calculating the singular values and pseudo-inverse of a matrix”', 'A stable algorithm for the SVD, the way PCA is computed in practice.', ['pca']);
hm('pca', '1991', 'Matthew Turk and Alex Pentland', '“Eigenfaces for recognition”', 'Faces as combinations of principal components of face images.', ['pca']);
hm('pca', '1998', 'Bernhard Schölkopf, Alexander Smola and Klaus-Robert Müller', '“Nonlinear component analysis as a kernel eigenvalue problem”', 'Kernel PCA: principal components in a kernel’s feature space.', ['pca']);

/* embeddings */
hm('tsne', '1952', 'Warren Torgerson', '“Multidimensional scaling: I. Theory and method”', 'Place points in a plane so their distances match a table of dissimilarities.', ['tsne']);
hm('tsne', '1964', 'Joseph Kruskal', '“Multidimensional scaling by optimizing goodness of fit to a nonmetric hypothesis”', 'Only the order of the dissimilarities must be kept; minimise the stress by gradient descent.', ['tsne']);
hm('tsne', '1969', 'John Sammon', '“A nonlinear mapping for data structure analysis”', 'Weight small distances more, so local structure survives the map.', ['tsne']);
hm('tsne', '1982', 'Teuvo Kohonen', '“Self-organized formation of topologically correct feature maps”', 'A grid of units that learns to map similar inputs to nearby units.', ['tsne']);
hm('tsne', '2000', 'Joshua Tenenbaum, Vin de Silva and John Langford; Sam Roweis and Lawrence Saul', 'Isomap and locally linear embedding', 'Unroll a curved manifold such as the Swiss roll by keeping neighbourhood distances or local linear fits.', ['tsne']);
hm('tsne', '2002', 'Geoffrey Hinton and Sam Roweis', '“Stochastic neighbor embedding”', 'Match neighbour probabilities in high and low dimensions by minimising their KL divergence.', ['tsne']);
hm('tsne', '2008', 'Laurens van der Maaten and Geoffrey Hinton', '“Visualizing data using t-SNE”', 'A heavy-tailed Student t kernel in the map relieves crowding: clean, separated clusters.', ['tsne']);
hm('tsne', '2014', 'Laurens van der Maaten', '“Accelerating t-SNE using tree-based algorithms”', 'Barnes–Hut t-SNE, for hundreds of thousands of points.', ['tsne']);
hm('tsne', '2016', 'Martin Wattenberg, Fernanda Viégas and Ian Johnson', '“How to use t-SNE effectively”', 'Cluster sizes and distances between clusters in a t-SNE map can mean nothing; perplexity matters.', ['tsne']);
hm('tsne', '2018', 'Leland McInnes, John Healy and James Melville', '“UMAP: uniform manifold approximation and projection”', 'A fuzzy neighbour graph laid out with attraction and repulsion: faster than t-SNE, with more of the global layout kept.', ['tsne']);

/* bandits */
hm('bandit', '1933', 'William R. Thompson', '“On the likelihood that one unknown probability exceeds another in view of the evidence of two samples”', 'Choose each treatment with the probability that it is the best: Thompson sampling, for clinical trials.', ['bandit']);
hm('bandit', '1952', 'Herbert Robbins', '“Some aspects of the sequential design of experiments”', 'The multi-armed bandit problem stated: how to sample two populations to maximise the total gain.', ['bandit']);
hm('bandit', '1979', 'John Gittins', '“Bandit processes and dynamic allocation indices”', 'With discounting, the optimal policy plays the arm with the highest index, computed for each arm alone.', ['bandit']);
hm('bandit', '1985', 'Tze Leung Lai and Herbert Robbins', '“Asymptotically efficient adaptive allocation rules”', 'Regret must grow at least like log T; upper confidence bounds achieve it.', ['bandit']);
hm('bandit', '2002', 'Peter Auer, Nicolò Cesa-Bianchi and Paul Fischer', '“Finite-time analysis of the multiarmed bandit problem”', 'UCB1: play the arm with the highest mean plus √(2 ln t / n): logarithmic regret at every time, not only in the limit.', ['bandit']);
hm('bandit', '2010', 'Lihong Li, Wei Chu, John Langford and Robert Schapire', '“A contextual-bandit approach to personalized news article recommendation”', 'Bandits with features choose the news on Yahoo’s front page.', ['bandit']);
hm('bandit', '2011', 'Olivier Chapelle and Lihong Li', '“An empirical evaluation of Thompson sampling”', 'Thompson sampling, long neglected, matches or beats UCB in practice, including ad placement.', ['bandit']);

/* value-based reinforcement learning */
hm('td', '1957', 'Richard Bellman', 'Dynamic Programming', 'The value of a state is the best immediate reward plus the discounted value of the next state: the Bellman equation.', ['qlearn', 'pgrad']);
hm('td', '1959', 'Arthur Samuel', '“Some studies in machine learning using the game of checkers”', 'A program that improves its board evaluation from its own play, and the phrase machine learning.', ['qlearn']);
hm('td', '1960', 'Ronald Howard', 'Dynamic Programming and Markov Processes', 'Policy iteration: evaluate the policy, improve it greedily, repeat.', ['qlearn']);
hm('td', '1988', 'Richard Sutton', '“Learning to predict by the methods of temporal differences”', 'Update a prediction toward the next prediction, not the final outcome: TD learning.', ['qlearn']);
hm('td', '1989', 'Christopher Watkins', 'Learning from Delayed Rewards (PhD thesis, Cambridge)', 'Q-learning: learn the value of each action in each state from experience, off-policy.', ['qlearn']);
hm('td', '1992', 'Christopher Watkins and Peter Dayan', '“Q-learning”', 'Q-learning converges to the optimal values if every action is tried often enough.', ['qlearn']);
hm('td', '1994', 'Gavin Rummery and Mahesan Niranjan', '“On-line Q-learning using connectionist systems”', 'Update toward the action actually taken next: on-policy learning, later named SARSA.', ['qlearn']);
hm('td', '1995', 'Gerald Tesauro', '“Temporal difference learning and TD-Gammon”', 'A network trained by TD on self-play reaches master level at backgammon.', ['qlearn']);
hm('td', '1998', 'Richard Sutton and Andrew Barto', 'Reinforcement Learning: An Introduction', 'The textbook of the field; its cliff-walking and windy grid-world examples appear on this page.', ['qlearn', 'bandit', 'pgrad']);
hm('td', '2009', 'Harm van Seijen, Hado van Hasselt, Shimon Whiteson and Marco Wiering', '“A theoretical and empirical analysis of Expected Sarsa”', 'Average over the next action instead of sampling it: lower variance than SARSA.', ['qlearn']);
hm('td', '2015', 'Volodymyr Mnih and colleagues', '“Human-level control through deep reinforcement learning”', 'Deep Q-networks learn dozens of Atari games from pixels.', ['qlearn']);

/* policy gradient */
hm('pg', '1983', 'Andrew Barto, Richard Sutton and Charles Anderson', '“Neuronlike adaptive elements that can solve difficult learning control problems”', 'An actor that chooses and a critic that evaluates balance a pole on a cart.', ['pgrad']);
hm('pg', '1992', 'Ronald J. Williams', '“Simple statistical gradient-following algorithms for connectionist reinforcement learning”', 'REINFORCE: nudge the log-probability of each action by the return that followed, minus a baseline.', ['pgrad']);
hm('pg', '2000', 'Richard Sutton, David McAllester, Satinder Singh and Yishay Mansour', '“Policy gradient methods for reinforcement learning with function approximation”', 'The policy gradient theorem: the gradient needs no derivative of the state distribution.', ['pgrad']);
hm('pg', '2000', 'Vijay Konda and John Tsitsiklis', '“Actor-critic algorithms”', 'Two time scales: a critic learns values, an actor follows the policy gradient they imply.', ['pgrad']);
hm('pg', '2015', 'John Schulman, Sergey Levine, Philipp Moritz, Michael Jordan and Pieter Abbeel', '“Trust region policy optimization”', 'Limit how far each update moves the policy, so learning does not collapse.', ['pgrad']);
hm('pg', '2016', 'David Silver and colleagues', '“Mastering the game of Go with deep neural networks and tree search”', 'AlphaGo: policy and value networks trained by supervised learning and policy gradient, combined with tree search, beat a top professional.', ['pgrad']);
hm('pg', '2017', 'John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov', '“Proximal policy optimization algorithms”', 'PPO: a clipped objective that keeps updates small, simple enough to become the default.', ['pgrad']);
hm('pg', '2022', 'Long Ouyang and colleagues', '“Training language models to follow instructions with human feedback”', 'Reinforcement learning from human preferences, with PPO, tunes a language model to be helpful.', ['pgrad', 'attention']);

const HM = Object.fromEntries(HIST.map((m) => [m.id, m]));
