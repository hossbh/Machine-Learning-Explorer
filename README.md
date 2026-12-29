<h1 align="center">Machine Learning Explorer</h1>

<p align="center">
  <a href="https://hossbh.github.io/Machine-Learning-Explorer/"><img src="assets/open-explorer.svg" alt="Try the Explorer in your browser" width="480"></a>
</p>

<p align="center">
  <b>Live:</b> <a href="https://hossbh.github.io/Machine-Learning-Explorer/"><b>hossbh.github.io/Machine-Learning-Explorer</b></a><br>
  Runs in your browser. Nothing to install or download.
</p>

<p align="center">
  <a href="https://hossbh.github.io/Machine-Learning-Explorer/"><img src="assets/explorer-banner.jpg" alt="Six views from the Explorer: Adam, momentum and four other optimisers racing down the Rosenbrock valley, polynomials of rising degree stacked and coloured by their held-out error, naive Bayes class densities built from one-dimensional curves, a neural network’s probability terrain folding around two moons, DBSCAN’s core-point pillars on a smiley face, and the action values Q-learning finds on the cliff walk" width="100%"></a>
  <br><sub>Click the picture or the button to open the live Explorer.</sub>
</p>

An interactive explorer of machine learning, built for learning by doing. Every method runs live in the page on data you can see and change: click points into the plane, draw a digit, edit a table, build a grid world, and watch the models train. Gradient descent and five faster optimisers race across loss surfaces; the bias–variance trade-off, cross-validation, confusion matrices, ROC curves and regularisation paths are computed on the spot; least squares, robust losses, polynomials, ridge and the lasso fit regression data; logistic regression, nearest neighbours, naive Bayes, LDA and QDA and kernel SVMs draw their decision boundaries; trees grow split by split and forests and boosting add them up; perceptrons, multilayer networks, convolutions, recurrent networks and attention learn by back-propagation; k-means, hierarchical clustering, DBSCAN and Gaussian mixtures find groups; PCA, t-SNE, a UMAP-style layout and autoencoders map high-dimensional data; bandits, Q-learning, SARSA and policy gradients learn to act. Every topic has a 3-D picture you can rotate and animate, the algorithm checked and worked through on your own numbers, and its history and applications. A family tree of methods ties the topics together and tells their history box by box, from Boscovich’s line fit (1757) and Bayes’ rule (1763) to transformers and learning from human feedback (2017–2022).

It is the companion to the [Decision Support Explorer](https://github.com/hossbh/Decision-Support-Explorer), the [Logic Explorer](https://github.com/hossbh/Logic-Explorer), the [Mathematical Spaces Explorer](https://github.com/hossbh/Mathematical-Spaces-Explorer), the [Optimization Explorer](https://github.com/hossbh/Optimization-Explorer), the [Agent-Based Modeling Explorer](https://github.com/hossbh/Agent-Based-Modeling-Explorer) and the [Cellular Automata Explorer](https://github.com/hossbh/Cellular-Automata-Explorer), and uses the same layout.

## Eight families, 33 topics

| Family | Topics | What you see |
|---|---|---|
| **Foundations** | gradient descent, bias and variance, cross-validation, the confusion matrix and its metrics, ROC and precision–recall curves, regularisation paths | plain gradient descent, momentum, Nesterov, AdaGrad, RMSProp and Adam racing on a ravine, the Rosenbrock valley, a saddle, Himmelblau’s four minima and a bumpy surface, with noisy gradients; dozens of fits to fresh training sets, split into bias², variance and noise as complexity grows; k-fold and leave-one-out errors per fold, with the minimum and the one-standard-error choice; the four cells of the confusion matrix as a threshold sweeps, with precision, recall, F1 and MCC; the ROC curve lifted by threshold, AUC and Youden’s point; lasso, ridge and elastic-net coefficients entering one by one as λ falls, with cross-validation along the path |
| **Regression** | linear regression, polynomial regression, ridge and lasso | the loss bowl over intercept and slope with gradient descent rolling to the bottom; residuals drawn as squares; squared, absolute and Huber losses against outliers; polynomials of degree 0 to 15 stacked and coloured by held-out error; the error bowl meeting the ridge disc and the lasso diamond, so you see why the lasso sets coefficients to zero |
| **Classification** | logistic regression, k nearest neighbours, naive Bayes, LDA and QDA, support vector machines | the probability surface rising from 50 per cent as cross-entropy falls, with gradient descent or Newton’s method, extra features and softmax for several classes; neighbour votes around a query point you drag; class densities built from one-dimensional curves; Gaussian clouds with shared or separate covariances and regularised discriminant analysis between them; the widest margin, the support vectors and linear, polynomial and RBF kernels |
| **Trees · ensembles** | decision tree, random forest, AdaBoost, gradient boosting | the plane cut box by box as CART grows its tree, with Gini or entropy and the tree drawn beside it; bootstrap samples, many trees and their averaged vote with out-of-bag error; points swelling as AdaBoost reweights the mistakes of each stump; gradient boosting fitting small trees to residuals, with shrinkage and overfitting |
| **Neural networks** | perceptron, multilayer perceptron, convolution, RNN and LSTM, attention | Rosenblatt’s rule settling on separable data and failing on XOR; a network’s decision surface, hidden units and weights as it trains by back-propagation, with tanh or ReLU, depth and width; 3 × 3 filters sliding over images you draw, with feature maps, stride and pooling; a recurrent net and an LSTM remembering across a gap, and the vanishing gradient that defeats the plain one; a one-layer transformer learning to reverse, sort or find the largest of a sequence, its attention weights shown as it learns |
| **Clustering** | k-means, hierarchical clustering, DBSCAN, Gaussian mixtures | assign and move steps with the falling cost, random and k-means++ starts; the dendrogram growing merge by merge under single, complete, average and Ward linkage, cut at any height; core, border and noise points spreading through dense regions; EM fitting elliptical clouds with soft memberships and a rising likelihood |
| **Embeddings** | PCA, t-SNE and UMAP, autoencoder | principal axes found live by power iteration, with the share of variance each explains; neighbour embeddings of handwritten digits and a Swiss roll settling iteration by iteration, with perplexity; an autoencoder squeezing 8 × 8 digits through a two- or three-number code, linear (as PCA) or non-linear |
| **Reinforcement** | multi-armed bandits, Q-learning and SARSA, policy gradient | greedy, ε-greedy, optimistic, UCB and Thompson sampling pulling arms, with regret and posteriors; action values rising over the cliff walk, a maze, pits and a windy grid, the safe SARSA path against the bold Q-learning one; REINFORCE with and without a baseline, and the short corridor where the best policy must be random |

The case library has 102 ready-made cases on about 40 data sets (two moons, spirals, Galton’s heights, house prices, cars, body measurements, a Swiss roll, handwritten digits, grid worlds, slot machines); 48 of them are guided experiments in the Learn section. The page opens on a small neural network learning to separate two interleaved moons. Each case is explained in three short parts (what it is, why it happens, what to keep in mind), and each topic gives its mathematics and its assumptions. A Sources line under each case links what was looked up and lists what was recomputed.

## What you can do

- **Use your own data:** Fig. 2 edits every kind of data the methods need: points in the plane with their classes, (x, y) pairs, tables of features, 16 × 16 pictures, grid worlds and slot machines. Click points into the picture, draw a digit, generate a new set, edit any number, or paste a table from a spreadsheet; every model recomputes at once.
- **Change anything and watch:** every setting is a control, and the picture, the numbers and the algorithm update as you move it. Rotate the 3-D views and zoom with Ctrl (⌘) + scroll; *Reset view* brings the camera back.
- **Watch it learn:** play, step or run to the end: optimisers rolling downhill, networks training, trees growing, clusters moving, embeddings settling, agents exploring.
- **Follow the algorithm:** Fig. 3 gives each method’s definition, checks that the numbers on screen obey it, and works through the steps with your data.
- **See the big picture:** Fig. 4 is a family tree of 35 methods (least squares → polynomials, ridge, lasso, and logistic regression → SVMs; Bayes’ rule → naive Bayes, LDA and QDA; the perceptron → back-propagation → convolutions, autoencoders, recurrent nets → LSTM → transformers; trees → forests and boosting; k-means → mixtures; bandits → Q-learning → policy gradients) with the current method and its ancestors highlighted. Each box carries the year the method took shape; click it for its history: 222 dated milestones from 1757 to 2022, each linked to the topics it concerns.
- **History and applications:** Fig. 5 tells the story of each topic: a dated timeline, why the method was created, the problems it solves and where it is used today.
- **Learn:** Fig. 6 has short explanations of the ideas that run through the field (loss, overfitting, bias and variance, features and scaling, thresholds and costs, ensembles, networks, structure without labels, learning to act), a guide to which method suits which job, a glossary, the guided experiments and further reading.
- **Share:** *Copy link* stores the topic, its settings and your data in the URL. Cases also open directly, e.g. `…/Machine-Learning-Explorer/#case=gd-adam` or `#case=ql-cliff`.

Keyboard: <kbd>Space</kbd> play or pause · <kbd>→</kbd> one step · <kbd>R</kbd> restart · <kbd>E</kbd> run to the end.

## Run it locally

The Explorer is a single HTML file. Download `index.html` and open it in any modern browser with an internet connection (three.js and the fonts load from CDNs).

The page is built from the parts in `src/`: run `node src/build.mjs` (Node 18 or later) to rebuild `index.html` after editing them. The explanations are in `src/explain.js`.

## How it works

- Every topic is a scene object: its parameters, its state, a step function for the animation, its 3-D picture (three.js), a 2-D map, a side panel, its measurements and charts, and a `theory` function that writes the definition, the checks and the derivation with the current numbers. One controller drives all 33.
- Nothing is precomputed. Least squares, ridge and the elastic net (by coordinate descent), logistic regression, naive Bayes, discriminant analysis, SVMs (by sequential minimal optimisation), CART, forests, AdaBoost, gradient boosting, the networks (forward and backward passes written out, trained by gradient descent or Adam), k-means, linkage clustering, DBSCAN, EM, PCA (by power iteration), t-SNE, the UMAP-style layout, the bandit rules, Q-learning, SARSA and REINFORCE all run in plain JavaScript in the page.
- Random numbers are seeded, so the same settings always give the same picture. Light and dark themes follow the system setting or the toggle in the top bar.

## Further reading

- T. Hastie, R. Tibshirani and J. Friedman, *The Elements of Statistical Learning*, 2nd ed. Springer, 2009.
- G. James, D. Witten, T. Hastie and R. Tibshirani, *An Introduction to Statistical Learning*, 2nd ed. Springer, 2021.
- C. M. Bishop, *Pattern Recognition and Machine Learning*. Springer, 2006.
- K. P. Murphy, *Probabilistic Machine Learning: An Introduction*. MIT Press, 2022.
- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning*. MIT Press, 2016.
- R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.
- T. Lattimore and C. Szepesvári, *Bandit Algorithms*. Cambridge University Press, 2020.

The full list of 42 references, each with a DOI or library link, is in the Learn section of the Explorer.

## Credits

3-D rendering by [three.js](https://threejs.org/) (MIT licence). Fonts: Archivo and STIX Two Text from Google Fonts. All methods are independent implementations of the published methods cited above; the example data are illustrative or simulated.

© 2026 Hossein Basereh. All rights reserved.
