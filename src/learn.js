/* =====================================================================
   Fig. 6: learn: how machines learn from data
   ===================================================================== */
const LEARN = [
  ['What “learning” means here', '<p>A learning algorithm is given <b>examples</b> and returns a <b>model</b>: a function with adjustable <b>parameters</b> that maps an input to a prediction. Learning means choosing the parameters so the model does well on the examples and, what really matters, on new cases it has never seen.</p><p>Three kinds of problem recur. In <b>supervised</b> learning every example comes with the right answer (a number for regression, a class for classification). In <b>unsupervised</b> learning there are no answers, and the task is to find structure: groups, directions, a map. In <b>reinforcement</b> learning an agent acts and is told only how good the outcome was.</p>'],
  ['Loss, and the parameters that minimise it', '<p>A <b>loss</b> scores how wrong a prediction is: the squared error for numbers, the cross-entropy (minus the log of the probability given to the right class) for classes. Training is minimising the average loss over the examples, often plus a penalty on the size of the parameters.</p><p>A few models have a formula for the minimum (least squares, ridge). The rest are fitted by <b>gradient descent</b>: start somewhere, compute the slope of the loss for every parameter, step downhill, repeat. See the Gradient descent topic for what goes wrong and the optimisers that fix it.</p>'],
  ['Training error is optimistic', '<p>A flexible enough model can drive its training error to zero by memorising the examples, noise included. Its error on new data then rises: <b>overfitting</b>. A model too rigid to follow the signal has high error everywhere: <b>underfitting</b>.</p><p>So never judge a model on the data it was fitted to. Hold out a <b>test set</b>, or use <b>cross-validation</b>, which gives every example a turn as test data. Choose settings (degree, depth, λ, k) on validation data, and keep a final test set untouched until the end.</p>'],
  ['Bias, variance and capacity', '<p>The expected error on a new point splits into <b>bias²</b> (how far the average model is from the truth), <b>variance</b> (how much the model changes with the training sample) and <b>noise</b>. Simple models have high bias; flexible ones high variance. The best model balances the two, and the balance moves with the amount of data: more data lowers the variance, so it pays for more flexibility.</p><p><b>Regularisation</b> (ridge, lasso, weight decay, dropout, early stopping, pruning) and <b>averaging</b> (bagging, forests) are ways of buying lower variance with a little bias.</p>'],
  ['Features and scaling', '<p>A model sees only the columns it is given. Many failures are failures of the <b>features</b>: the information is not there, or not in a form the model can use. Adding x² lets a linear model draw a curve; a kernel or a hidden layer builds such features automatically.</p><p>Methods that use distances or penalties (k nearest neighbours, SVMs, ridge, lasso, k-means, PCA, neural networks) depend on the <b>scale</b> of each column: a column in millimetres outweighs one in metres. Standardise them first (subtract the mean, divide by the standard deviation). Trees do not care.</p>'],
  ['Decision boundaries', '<p>A classifier splits the input space into regions, one per class; the lines between them are the <b>decision boundaries</b>. Their shape tells you what the method can learn: straight for logistic regression, LDA and the perceptron; conics for QDA; boxes for trees; any shape for nearest neighbours, kernel SVMs and neural networks.</p><p>The Picture figure shades the boundaries of every classifier live, so you can watch them form, wrap around new points you click in, and overfit when the model is too flexible.</p>'],
  ['Probabilities, thresholds and costs', '<p>Most classifiers give a <b>score</b> or probability, and a <b>threshold</b> turns it into a decision. Changing the threshold trades one error for the other: more true positives, but also more false alarms. The <b>confusion matrix</b> counts the four outcomes; precision, recall, specificity, F1 and the Matthews correlation are ratios of its cells.</p><p>The <b>ROC curve</b> shows every threshold at once. Choose the threshold from the costs of the two errors, not by habit at 0.5.</p>'],
  ['Ensembles', '<p>Many weak or unstable models, combined, can beat one strong one. <b>Bagging</b> and <b>random forests</b> average trees grown on resampled data and random features: the errors of different trees partly cancel. <b>Boosting</b> builds models in sequence, each one aimed at what the previous ones got wrong (AdaBoost by reweighting the points, gradient boosting by fitting the residuals).</p><p>On tables of numbers, gradient-boosted trees are usually the most accurate method; forests are the most forgiving.</p>'],
  ['Neural networks in one card', '<p>A neuron computes a weighted sum of its inputs and passes it through a non-linear <b>activation</b> (tanh, ReLU). Layers of neurons, each feeding the next, can approximate any function. <b>Backpropagation</b> applies the chain rule backwards through the layers to get the gradient for every weight, and gradient descent updates them.</p><p>Architectures build in what is known about the data: <b>convolutions</b> share filters across an image, <b>recurrence</b> shares weights across time, <b>attention</b> lets every position of a sequence look at every other.</p>'],
  ['Finding structure without labels', '<p><b>Clustering</b> groups similar points: k-means by distance to centres, hierarchical clustering by repeated merging, DBSCAN by density, Gaussian mixtures by probability. Each has its own idea of a cluster, so they disagree, and none is right in general: check against what the groups are for.</p><p><b>Dimensionality reduction</b> finds a few coordinates that keep most of the information: PCA keeps variance along straight directions, t-SNE and UMAP keep neighbourhoods, autoencoders learn a non-linear code.</p>'],
  ['Learning to act', '<p>In reinforcement learning an agent chooses actions, the world responds, and a <b>reward</b> says how good that was, often only much later. A <b>policy</b> maps situations to actions; a <b>value</b> is the expected total discounted reward from a situation.</p><p>Two tensions run through the topic. <b>Exploration</b> against exploitation: try something new or use what seems best (bandits). <b>Credit assignment</b>: which earlier actions earned a late reward (Q-learning, SARSA, policy gradients).</p>'],
  ['Using the Explorer', '<p>Pick a family and a topic in the setup sheet, or open a guided case below. The <b>Picture</b> (Fig. 1) shows the method at work in 3-D and on a 2-D map; press Play to watch it train. <b>Your data</b> (Fig. 2) holds the data set: pick one, generate one, click points into the picture or edit the table, and everything recomputes. <b>Algorithm</b> (Fig. 3) lists the definitions, checks that the computed numbers obey them, and works through the steps.</p><p>The <b>Family tree</b> (Fig. 4) shows how the methods grew from one another; <b>History</b> (Fig. 5) gives each topic’s timeline. Copy link saves the whole state, data included, in the address.</p>'],
];

const GUIDE = [
  ['predict a number from a few inputs, and explain the effect of each', 'Linear regression (least squares)', 'Coefficients you can read; exact solution; the baseline to beat.'],
  ['predict a number when the relation is curved', 'Polynomial features, a tree ensemble, or a neural network', 'Polynomials are fine for gentle curves; trees and networks for complex ones.'],
  ['fit a line that outliers cannot drag', 'Absolute-error or Huber regression', 'Big misses count linearly, not squared.'],
  ['regress on many correlated columns', 'Ridge regression', 'Shrinks the coefficients together and stabilises them.'],
  ['pick out the few columns that matter', 'Lasso or elastic net, with λ chosen by cross-validation', 'Sets the coefficients of useless columns exactly to zero.'],
  ['predict a yes-or-no outcome with probabilities you can explain', 'Logistic regression', 'Calibrated probabilities and odds ratios.'],
  ['classify with very little data or many word-count features', 'Naive Bayes', 'Few parameters; robust to its own wrong assumptions.'],
  ['classify when each class looks like a Gaussian cloud', 'LDA (shared shape) or QDA (own shape)', 'Closed form; QDA draws curved boundaries.'],
  ['classify with no assumptions and a good distance measure', 'k nearest neighbours', 'No training; any boundary shape.'],
  ['classify with a curved boundary and a clean margin', 'Kernel SVM', 'Convex training; depends only on the support vectors.'],
  ['get readable rules', 'A single decision tree, kept shallow', 'Anyone can follow the if-then questions.'],
  ['get the best accuracy on a table of numbers', 'Gradient boosting (or a random forest)', 'Strongest on tabular data; forests need less tuning.'],
  ['learn from images, sound or text', 'Convolutional networks, recurrent networks, transformers', 'Architectures built for grids and sequences.'],
  ['find groups of similar items', 'k-means (round groups), DBSCAN (any shape, noise), Gaussian mixtures (soft, elliptical), hierarchical (every scale)', 'Each defines a cluster differently: pick the definition that fits the use.'],
  ['look at high-dimensional data in 2-D', 'PCA first; then t-SNE or UMAP for clusters', 'PCA keeps global variance; neighbour embeddings keep local structure.'],
  ['compress data or find anomalies without labels', 'PCA or an autoencoder', 'Points that reconstruct badly are unusual.'],
  ['test options while earning from the best', 'A bandit algorithm (Thompson sampling, UCB)', 'Shifts trials toward the winner as evidence comes in.'],
  ['learn to act through a sequence of decisions', 'Q-learning or SARSA (small worlds), policy gradients (continuous or large)', 'Learns from rewards without a model of the world.'],
  ['choose a model or a hyper-parameter', 'k-fold cross-validation, with the one-standard-error rule', 'Honest error estimates without wasting data.'],
  ['judge a classifier', 'The confusion matrix, precision–recall or ROC curves, at a threshold chosen by cost', 'Accuracy alone misleads with rare classes.'],
];

const SYMS = [
  ['Example, sample', 'one row of data: an input x and, in supervised learning, its answer y', 'Fig. 2'],
  ['Feature', 'one input column; also a derived column such as x²', 'Fig. 2, every topic'],
  ['Label, target', 'the answer to be predicted: a class or a number', 'Supervised topics'],
  ['Model', 'a function with parameters that maps inputs to predictions', 'Every topic'],
  ['Parameters, weights', 'the numbers training adjusts (w, b, coefficients, filter values)', 'Fig. 3'],
  ['Hyper-parameter', 'a setting chosen before training (degree, k, λ, depth, learning rate)', 'Setup sheet'],
  ['Loss L', 'how wrong a prediction is; training minimises its average', 'Regression, neural networks, Foundations'],
  ['∇L, gradient', 'the vector of slopes of the loss for every parameter; it points uphill', 'Gradient descent, Backpropagation'],
  ['η, learning rate', 'the step size of gradient descent', 'Gradient descent, neural networks, Q-learning'],
  ['λ', 'the strength of a penalty on the size of the parameters', 'Ridge and lasso, SVM, Regularisation paths'],
  ['Overfitting', 'fitting the noise of the training data, so new data are predicted worse', 'Polynomial regression, Bias and variance'],
  ['Bias², variance', 'the error of the average model, and the spread of models across training sets', 'Bias and variance'],
  ['Fold', 'one of the k parts of the data in cross-validation', 'Cross-validation'],
  ['TP, FP, FN, TN', 'true positives, false positives, false negatives, true negatives', 'Confusion matrix, ROC'],
  ['Precision, recall', 'TP/(TP + FP): how many flagged are right; TP/(TP + FN): how many positives are found', 'Confusion matrix, ROC'],
  ['AUC', 'area under the ROC curve: the chance a random positive outscores a random negative', 'ROC and PR curves'],
  ['Decision boundary', 'where the predicted class changes', 'Classification topics'],
  ['Margin', 'the distance from the boundary to the nearest points', 'SVM, Perceptron'],
  ['Kernel k(x, x′)', 'a similarity that acts as an inner product in a feature space', 'SVM'],
  ['Impurity (Gini, entropy)', 'how mixed the classes in a tree node are', 'Decision trees'],
  ['Activation', 'the non-linear function of a neuron: tanh, ReLU, sigmoid', 'Neural networks'],
  ['Epoch', 'one pass of training over all the examples', 'Neural networks, Autoencoder'],
  ['Q, K, V', 'queries, keys and values: attention weights are softmax(QKᵀ/√d), applied to V', 'Attention'],
  ['Centroid', 'the mean of a cluster’s points', 'k-means'],
  ['ε, minPts', 'the neighbourhood radius and the neighbour count that make a core point', 'DBSCAN'],
  ['Responsibility', 'the probability that a point belongs to a mixture component', 'Gaussian mixtures'],
  ['Principal component', 'a direction of greatest remaining variance', 'PCA'],
  ['Perplexity', 'roughly the number of neighbours t-SNE pays attention to', 't-SNE and UMAP'],
  ['Reward r, return G', 'the feedback from one step; the discounted sum of future rewards', 'Reinforcement learning'],
  ['γ, discount', 'how much a reward one step later is worth now', 'Q-learning, Policy gradient'],
  ['ε-greedy', 'act at random with probability ε, otherwise take the best-looking action', 'Bandits, Q-learning'],
  ['Q(s, a)', 'the expected return of taking action a in state s and acting well afterwards', 'Q-learning'],
  ['Policy π', 'the rule (or probabilities) for choosing actions', 'Policy gradient'],
  ['Regret', 'the reward lost by not always playing the best arm', 'Bandits'],
];

const rl = (label, url, title) => `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer" title="${esc(title || url)}">${esc(label)} ↗</a>`;
const doi = (d, who) => rl(`${who ? who + ': ' : ''}DOI ${d}`, `https://doi.org/${d}`);
const wc = (ti, au) => rl('find in a library', `https://search.worldcat.org/search?q=${encodeURIComponent('ti:' + ti + ' au:' + au)}`, 'Search WorldCat, the catalogue of the world’s libraries');
const gs = (q) => rl('Google Scholar', `https://scholar.google.com/scholar?q=${encodeURIComponent(q)}`, 'Search for this paper on Google Scholar');
const arx = (id) => rl(`arXiv ${id}`, `https://arxiv.org/abs/${id}`);
const web = (label, url) => rl(label, url);

const REFS = [
  ['T. Hastie, R. Tibshirani and J. Friedman, <i>The Elements of Statistical Learning</i>, 2nd ed. Springer, 2009.', [doi('10.1007/978-0-387-84858-7'), web('free PDF from the authors', 'https://hastie.su.domains/ElemStatLearn/')]],
  ['G. James, D. Witten, T. Hastie and R. Tibshirani, <i>An Introduction to Statistical Learning</i>, 2nd ed. Springer, 2021.', [doi('10.1007/978-1-0716-1418-1'), web('book site', 'https://www.statlearning.com/')]],
  ['C. M. Bishop, <i>Pattern Recognition and Machine Learning</i>. Springer, 2006.', [wc('Pattern Recognition and Machine Learning', 'Bishop')]],
  ['K. P. Murphy, <i>Probabilistic Machine Learning: An Introduction</i>. MIT Press, 2022.', [web('book site', 'https://probml.github.io/pml-book/book1.html')]],
  ['I. Goodfellow, Y. Bengio and A. Courville, <i>Deep Learning</i>. MIT Press, 2016.', [web('book site', 'https://www.deeplearningbook.org/')]],
  ['R. S. Sutton and A. G. Barto, <i>Reinforcement Learning: An Introduction</i>, 2nd ed. MIT Press, 2018.', [web('book site', 'http://incompleteideas.net/book/the-book-2nd.html')]],
  ['T. Lattimore and C. Szepesvári, <i>Bandit Algorithms</i>. Cambridge University Press, 2020.', [doi('10.1017/9781108571401')]],
  ['A. E. Hoerl and R. W. Kennard, “Ridge regression: biased estimation for nonorthogonal problems”. <i>Technometrics</i> 12 (1970).', [doi('10.1080/00401706.1970.10488634')]],
  ['R. Tibshirani, “Regression shrinkage and selection via the lasso”. <i>Journal of the Royal Statistical Society B</i> 58 (1996).', [doi('10.1111/j.2517-6161.1996.tb02080.x')]],
  ['J. Friedman, T. Hastie and R. Tibshirani, “Regularization paths for generalized linear models via coordinate descent”. <i>Journal of Statistical Software</i> 33 (2010).', [doi('10.18637/jss.v033.i01')]],
  ['M. Stone, “Cross-validatory choice and assessment of statistical predictions”. <i>Journal of the Royal Statistical Society B</i> 36 (1974).', [doi('10.1111/j.2517-6161.1974.tb00994.x')]],
  ['S. Geman, E. Bienenstock and R. Doursat, “Neural networks and the bias/variance dilemma”. <i>Neural Computation</i> 4 (1992).', [doi('10.1162/neco.1992.4.1.1')]],
  ['T. Fawcett, “An introduction to ROC analysis”. <i>Pattern Recognition Letters</i> 27 (2006).', [doi('10.1016/j.patrec.2005.10.010')]],
  ['D. P. Kingma and J. Ba, “Adam: a method for stochastic optimization” (2014).', [arx('1412.6980')]],
  ['S. Ruder, “An overview of gradient descent optimization algorithms” (2016).', [arx('1609.04747')]],
  ['D. R. Cox, “The regression analysis of binary sequences”. <i>Journal of the Royal Statistical Society B</i> 20 (1958).', [doi('10.1111/j.2517-6161.1958.tb00292.x')]],
  ['T. Cover and P. Hart, “Nearest neighbor pattern classification”. <i>IEEE Transactions on Information Theory</i> 13 (1967).', [doi('10.1109/TIT.1967.1053964')]],
  ['R. A. Fisher, “The use of multiple measurements in taxonomic problems”. <i>Annals of Eugenics</i> 7 (1936).', [doi('10.1111/j.1469-1809.1936.tb02137.x')]],
  ['C. Cortes and V. Vapnik, “Support-vector networks”. <i>Machine Learning</i> 20 (1995).', [doi('10.1007/BF00994018')]],
  ['L. Breiman, J. Friedman, R. Olshen and C. Stone, <i>Classification and Regression Trees</i>. Wadsworth, 1984.', [wc('Classification and Regression Trees', 'Breiman')]],
  ['L. Breiman, “Random forests”. <i>Machine Learning</i> 45 (2001).', [doi('10.1023/A:1010933404324')]],
  ['Y. Freund and R. E. Schapire, “A decision-theoretic generalization of on-line learning and an application to boosting”. <i>Journal of Computer and System Sciences</i> 55 (1997).', [doi('10.1006/jcss.1997.1504')]],
  ['J. H. Friedman, “Greedy function approximation: a gradient boosting machine”. <i>Annals of Statistics</i> 29 (2001).', [doi('10.1214/aos/1013203451')]],
  ['F. Rosenblatt, “The perceptron: a probabilistic model for information storage and organization in the brain”. <i>Psychological Review</i> 65 (1958).', [doi('10.1037/h0042519')]],
  ['D. E. Rumelhart, G. E. Hinton and R. J. Williams, “Learning representations by back-propagating errors”. <i>Nature</i> 323 (1986).', [doi('10.1038/323533a0')]],
  ['Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, “Gradient-based learning applied to document recognition”. <i>Proceedings of the IEEE</i> 86 (1998).', [doi('10.1109/5.726791')]],
  ['S. Hochreiter and J. Schmidhuber, “Long short-term memory”. <i>Neural Computation</i> 9 (1997).', [doi('10.1162/neco.1997.9.8.1735')]],
  ['A. Vaswani and colleagues, “Attention is all you need”. <i>Advances in Neural Information Processing Systems</i> 30 (2017).', [arx('1706.03762')]],
  ['D. Bahdanau, K. Cho and Y. Bengio, “Neural machine translation by jointly learning to align and translate” (2014).', [arx('1409.0473')]],
  ['S. P. Lloyd, “Least squares quantization in PCM”. <i>IEEE Transactions on Information Theory</i> 28 (1982).', [doi('10.1109/TIT.1982.1056489')]],
  ['D. Arthur and S. Vassilvitskii, “k-means++: the advantages of careful seeding”. <i>Proceedings of SODA</i> (2007).', [gs('k-means++ the advantages of careful seeding')]],
  ['J. H. Ward, “Hierarchical grouping to optimize an objective function”. <i>Journal of the American Statistical Association</i> 58 (1963).', [doi('10.1080/01621459.1963.10500845')]],
  ['M. Ester, H.-P. Kriegel, J. Sander and X. Xu, “A density-based algorithm for discovering clusters in large spatial databases with noise”. <i>Proceedings of KDD</i> (1996).', [gs('A density-based algorithm for discovering clusters in large spatial databases with noise')]],
  ['A. P. Dempster, N. M. Laird and D. B. Rubin, “Maximum likelihood from incomplete data via the EM algorithm”. <i>Journal of the Royal Statistical Society B</i> 39 (1977).', [doi('10.1111/j.2517-6161.1977.tb01600.x')]],
  ['I. T. Jolliffe and J. Cadima, “Principal component analysis: a review and recent developments”. <i>Philosophical Transactions of the Royal Society A</i> 374 (2016).', [doi('10.1098/rsta.2015.0202')]],
  ['L. van der Maaten and G. Hinton, “Visualizing data using t-SNE”. <i>Journal of Machine Learning Research</i> 9 (2008).', [web('JMLR', 'https://www.jmlr.org/papers/v9/vandermaaten08a.html')]],
  ['L. McInnes, J. Healy and J. Melville, “UMAP: uniform manifold approximation and projection for dimension reduction” (2018).', [arx('1802.03426')]],
  ['M. Wattenberg, F. Viégas and I. Johnson, “How to use t-SNE effectively”. <i>Distill</i> (2016).', [doi('10.23915/distill.00002')]],
  ['G. E. Hinton and R. R. Salakhutdinov, “Reducing the dimensionality of data with neural networks”. <i>Science</i> 313 (2006).', [doi('10.1126/science.1127647')]],
  ['P. Auer, N. Cesa-Bianchi and P. Fischer, “Finite-time analysis of the multiarmed bandit problem”. <i>Machine Learning</i> 47 (2002).', [doi('10.1023/A:1013689704352')]],
  ['C. J. C. H. Watkins and P. Dayan, “Q-learning”. <i>Machine Learning</i> 8 (1992).', [doi('10.1007/BF00992698')]],
  ['R. J. Williams, “Simple statistical gradient-following algorithms for connectionist reinforcement learning”. <i>Machine Learning</i> 8 (1992).', [doi('10.1007/BF00992696')]],
];

function buildLearn() {
  $('learnLead').innerHTML = 'Machine learning fits models to data so they can predict, group or act on cases they have not seen. The Explorer covers the field in eight families: the foundations of training and evaluation, regression, classification, trees and ensembles, neural networks, clustering, dimensionality reduction and embeddings, and reinforcement learning. Every method runs live on small data you can edit, and every figure updates as you change the data or the settings. The cards below give the ideas that run through all of them.';
  $('learn').innerHTML = LEARN.map(([h, b]) => `<div class="lc"><h3>${h}</h3>${b}</div>`).join('');
  $('guide').innerHTML = '<tr><th>If you need to…</th><th>Use</th><th>Why</th></tr>' + GUIDE.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('');
  $('symtab').innerHTML = '<tr><th>Word or symbol</th><th>Meaning</th><th>Where</th></tr>' + SYMS.map((r) => `<tr><td class="sym">${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('');
  $('xps').innerHTML = CASES.filter((c) => c.xp && SCN[c.sid]).map((c) => `<div class="xp"><h4>${esc(c.title)}</h4><p>${c.note}</p><div class="row"><span class="chip info">${esc(FAM[SCN[c.sid].fam].name)}</span><button class="btn sm" data-case="${c.id}">Open</button></div></div>`).join('');
  $('xps').onclick = (e) => { const b = e.target.closest('[data-case]'); if (b) { applyCase(CASES.find((c) => c.id === b.dataset.case)); $('fig1').scrollIntoView({ behavior: 'smooth' }); } };
  $('refs').innerHTML = REFS.map(([t, links]) => `<li>${t} <span class="rlinks">${links.join('')}</span></li>`).join('');
}
