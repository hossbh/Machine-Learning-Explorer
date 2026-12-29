/* =====================================================================
   Explanations: every case answers three questions (what it is, why it
   happens, what to keep in mind) and every topic gives its mathematics and
   its assumptions. Text between backticks is mathematics: _ and ^ start a
   subscript or superscript, with {} around more than one character.
   ===================================================================== */
const XPL_ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const xplEsc = (s) => String(s).replace(/[&<>"]/g, (c) => XPL_ESC[c]);
function xplMath(s) {
  let h = '';
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if ((c === '_' || c === '^') && i + 1 < s.length) {
      const tag = c === '_' ? 'sub' : 'sup';
      let body;
      if (s[i + 1] === '{') {
        let d = 1, j = i + 2;
        while (j < s.length && d) { if (s[j] === '{') d++; else if (s[j] === '}') d--; j++; }
        body = s.slice(i + 2, j - 1); i = j - 1;
      } else { body = s[i + 1]; i++; }
      h += `<${tag}>${xplMath(body)}</${tag}>`;
    } else if (/[A-Za-z]/.test(c)) {
      let j = i; while (j < s.length && /[A-Za-z]/.test(s[j])) j++;
      const w = s.slice(i, j); h += w.length === 1 ? `<i>${w}</i>` : w; i = j - 1;
    } else h += xplEsc(c);
  }
  return h;
}
const xplText = (s) => s.split('`').map((t, i) => (i % 2 ? `<span class="xpl-m">${xplMath(t)}</span>` : xplEsc(t))).join('');
const xplCols = (heads, texts) => `<div class="xpl">${heads.map((t, i) => `<div><b class="xpl-h">${t}</b><p>${xplText(texts[i])}</p></div>`).join('')}</div>`;
const xplTopicCols = (id, head = 'The math') => (XPL_TOPICS[id] ? xplCols([head, 'Assumptions and limits'], XPL_TOPICS[id]) : '');
// The background of a topic, folded away: name and blurb come from the page, the rest from XPL_TOPICS.
const xplFold = (id, title, blurb, head) => (XPL_TOPICS[id] ? `<details class="xpl-t"><summary>${xplEsc(title)}</summary>${blurb ? `<p>${blurb}</p>` : ''}${xplTopicCols(id, head)}</details>` : '');
const xplCase = (id) => (XPL_CASES[id] ? xplCols(['What it is', 'Why it happens', 'Keep in mind'], XPL_CASES[id]) : '');
const XPL_CASES = {
  'gd-ravine': [
    'A valley 100 times steeper across than along, the simplest model of a badly conditioned loss.',
    'The steep direction limits the step size, and with that step the flat direction hardly moves. Momentum averages successive steps: the zig-zags cancel and the motion along the floor adds up.',
    'Adam’s advantage depends on the axes. It rescales each coordinate separately, so a ravine that runs diagonally would help it much less.',
  ],
  'gd-adam': [
    'The Rosenbrock function `(1 − x)² + 100(y − x²)²`, a curved valley used to test optimisers since 1960.',
    'Finding the valley is easy, following its bend is hard: the downhill direction points almost entirely at the walls. Methods that remember earlier steps can keep moving along the floor.',
    'The ranking depends on the learning rates chosen here. A race between optimisers is only fair if each one is tuned, which many published comparisons neglect.',
  ],
  'gd-saddle': [
    'A point where the gradient is zero but which is a minimum in one direction and a maximum in another.',
    'The push away from the ridge is proportional to the distance from it. Starting very close, the distance grows exponentially but from almost nothing, so there is a long wait.',
    'In practice gradient noise knocks the method off the ridge. The exact ridge would trap noise-free gradient descent forever, but almost no starting point lies on it.',
  ],
  'gd-lr': [
    'Plain gradient descent just beyond its stability limit.',
    'Across the ravine each step multiplies the error by `1 − 0.0205 × 100 = −1.05`. The sign flips every time and the size grows by 5%, so the path swings out.',
    'The limit depends on the steepest curvature, which is unknown in real problems. That is why people start with a rate that is slightly too large and lower it.',
  ],
  'gd-noise': [
    'A bumpy surface where each gradient carries random error, as when it is computed from a small batch of data.',
    'Noise makes the point jitter. A shallow dip is easy to jump out of and a deep valley is not, so the point tends to end up in the deeper one.',
    'It is a tendency, not a guarantee: other seeds stay trapped. With a constant step the noise also prevents exact convergence, so the learning rate is normally lowered over time.',
  ],
  'bv-degree': [
    'Sixty researchers each get their own 40 noisy points and fit the same degree-9 polynomial.',
    'Ten coefficients can follow the wave but also react to the noise. At the edges there are points on one side only, so the curves are held least firmly there.',
    'In real life you have one of these fits and no idea which. Their average is better than nearly all of them, which is the idea behind bagging.',
  ],
  'bv-simple': [
    'The same data, but only straight lines are allowed.',
    'Two coefficients, estimated from 40 points, hardly change between data sets. But no line can follow a wave, and more data would not help.',
    'High bias shows as a large error on the training set too. High variance shows as a gap between training and test error. That tells you which remedy to try.',
  ],
  'bv-knn': [
    'A step function predicted by averaging the three nearest points.',
    'The noise in an average of k points has variance σ²/k: a third of the noise for k = 3. Larger k is steadier but mixes in points from the other side of a jump.',
    'The right k depends on the noise, the number of points and the shape of the truth. No value is good in general, so it is chosen by cross-validation.',
  ],
  'cv-select': [
    'Choosing the degree of a polynomial without looking at a separate test set.',
    'Each point is predicted exactly once by a model that did not use it. Flexible models betray themselves: they fit four folds well and miss the fifth.',
    'The winner’s error is slightly optimistic, because it is the smallest of several noisy numbers. To report performance you need fresh data or nested cross-validation.',
  ],
  'cv-loo': [
    'A parabola with noise, tested with 20 folds.',
    'From degree 2 onward every model contains the truth, so the curve is flat and only noise decides the minimum. The one-standard-error rule refuses to be impressed by such differences.',
    'More folds means less bias but not necessarily better choices. Five or ten are usual; leave-one-out is attractive mainly where a formula avoids refitting.',
  ],
  'cm-overlap': [
    'Two groups that overlap, and the line of decision moving from one side to the other.',
    'A low threshold flags nearly everybody: few misses, many false alarms. A high one does the reverse. Because the groups overlap, no threshold avoids both.',
    'The default 0.5 is right only if the two mistakes cost the same and the probabilities are trustworthy. Otherwise it should be cost(FP)/(cost(FP) + cost(FN)).',
  ],
  'cm-rare': [
    'A screening test in which most people are healthy.',
    'Accuracy counts all correct answers alike, so the large healthy group dominates it. Recall looks only at the ill, and MCC needs all four cells to be good.',
    'Thirty per cent is still common. For a disease with a prevalence of 1%, “everyone is healthy” is 99% accurate, and even a good test produces mostly false alarms.',
  ],
  'roc-screen': [
    'All possible thresholds of a screening test in one curve.',
    'Each ill person passed moves the curve up, each healthy one moves it to the right. A good test meets most of the ill first, so the curve rises steeply at the start.',
    'The curve does not choose a threshold. That needs the prevalence and the costs of a miss and of a false alarm.',
  ],
  'roc-xor': [
    'A pattern in which opposite corners have the same class, scored by a straight-line model.',
    'In every direction the two classes are mixed equally, so moving along the score tells you nothing. The best the model can do is to give everyone about the same probability.',
    'An AUC near 0.5 means that this model finds no signal, not that the data contain none. Adding the product x₁x₂ as a feature solves the problem at once.',
  ],
  'rp-lasso': [
    'Seven columns compete to explain house prices while the budget for coefficients slowly grows.',
    'A column enters when its correlation with what is still unexplained exceeds λ. Rooms carries mostly the same information as floor area, so little is left for it to explain.',
    'A column with a zero coefficient is not proven useless. With correlated columns the lasso picks one almost arbitrarily, and another sample may pick the other.',
  ],
  'rp-ridge': [
    'The same data with a penalty on the squares of the coefficients.',
    'Near zero a square costs almost nothing, so there is no reason to go exactly to zero. Splitting an effect between two similar columns is cheaper than giving it to one.',
    'So ridge does not select. It is the better choice when many columns each contribute a little, and it stays stable when columns are nearly copies.',
  ],
  'rp-cars': [
    'A mixture of both penalties on columns that largely measure the same thing: big cars.',
    'The absolute value part removes useless columns. The squared part makes similar columns take similar coefficients, so they enter together.',
    'It costs a second tuning parameter. Shared coefficients also cannot tell you which of the three really affects the result.',
  ],
  'ols-galton': [
    'Heights of parents and children, the data that gave regression its name.',
    'The slope is the correlation times the ratio of the spreads. Because the correlation is below 1, an extreme parent is partly extreme by chance, and that part is not inherited.',
    'It is not a force towards the average. It runs backwards too: tall children have parents who are on average less tall. The spread of heights stays the same from one generation to the next.',
  ],
  'ols-scale': [
    'The same line, fitted with height in centimetres and no centring.',
    'All x lie near 170, far from 0. A small change of slope can then be compensated by a large change of intercept, so the bowl is a long narrow trench.',
    'The best line is the same with or without scaling. Only the iterative route suffers, whereas the exact formula does not care much.',
  ],
  'ols-outliers': [
    'A clean linear trend plus three wild points.',
    'Squaring lets one residual of 10 weigh as much as 100 residuals of 1. The line gives up on many good points to come a little closer to three bad ones.',
    'Outliers are not automatically errors; they may be the most interesting data. Find out what they are before choosing a loss that ignores them.',
  ],
  'ols-lad': [
    'The same data, with absolute instead of squared error.',
    'Each point pulls with the same force, whatever its distance: only the side matters. The line settles where the pulls balance, which generalises the median.',
    'It resists outliers in y but not in x. A point far out to the side still has leverage. The solution may also fail to be unique.',
  ],
  'poly-overfit': [
    'Noisy points from a sine wave, fitted with ever higher degree.',
    'Up to degree 3 or 5 each new coefficient captures some of the wave. After that there is only noise left to explain, and the curve bends to do so.',
    'A falling training error therefore proves nothing. How early the turn comes depends on the noise and the amount of data: with a thousand points degree 9 would be harmless.',
  ],
  'poly-quad': [
    'A line forced onto data that bend.',
    'The residuals are positive at both ends and negative in the middle, or the reverse. Such a pattern shows that the model misses structure rather than noise.',
    'More data will not repair underfitting. The remedy is a richer model, better features or less regularisation.',
  ],
  'rl-lasso': [
    'House price from floor area and age, with a limit on the sum of the absolute coefficients.',
    'The allowed region is a diamond with its corners on the axes. An expanding ellipse of equal error usually meets a corner first, and at a corner one coefficient is exactly 0.',
    'The remaining coefficients are shrunk as well, so they underestimate the effects. A common remedy is to refit the selected columns without a penalty.',
  ],
  'rl-ridge': [
    'The same two columns with a limit on the sum of squares.',
    'The region is a disc and its edge is smooth. The point of contact lies on an axis only in exceptional cases, so both coefficients stay in the model.',
    'Ridge shrinks most in the directions where the data vary least, that is, where least squares is least reliable. That is why it helps with collinear columns.',
  ],
  'lr-linear': [
    'Two classes and a model that estimates the probability of B at each point.',
    'The weighted sum w·x + b measures the signed distance from the boundary, up to scale. The S-curve turns it into a probability: far away it is nearly certain, on the line it is 50%.',
    'The width of the grey zone reflects how strongly the classes overlap. Despite its name, logistic regression is a classifier.',
  ],
  'lr-separable': [
    'Two classes with a clear gap between them.',
    'Once the line is right, doubling all weights leaves the boundary where it is but makes every prediction more confident, so the loss falls. That never ends, and there is no optimum.',
    'Statistical software reports this as “perfect separation” with huge standard errors. The direction still converges, to the widest-margin line of the SVM.',
  ],
  'lr-circles': [
    'A disc inside a ring, classified with squares and products as additional features.',
    'In the space (x₁, x₂, x₁², x₂², x₁x₂) the classes can be separated by a plane, since x₁² + x₂² is small inside and large outside. Seen in the original plane, that cut is an ellipse.',
    'Someone had to know that squares would help. In many dimensions the number of such features explodes, which is what kernels and networks get around.',
  ],
  'lr-newton': [
    'The same loss, minimised with curvature information.',
    'Each step fits a parabola to the loss and jumps to its lowest point. For this method it amounts to a weighted least-squares fit, repeated (IRLS).',
    'A step costs a linear system in all weights, so it is excellent for tens of features and impossible for millions. With separable data it diverges, just as the weights do.',
  ],
  'lr-softmax': [
    'Three classes, three weighted sums, and one rule to turn them into probabilities.',
    '`p_k = e^{z_k}/Σ_j e^{z_j}` is always positive and adds up to 1. The boundary between two classes is where their sums are equal, which is a straight line.',
    'Only differences between the sums matter, so one class could be fixed at 0. The probabilities always add up to 1, even for a point that belongs to none of the classes.',
  ],
  'knn-k1': [
    'Each new point simply copies the label of the closest known one.',
    'Every training point is its own nearest neighbour, so the training error is 0 by construction and says nothing. One mislabelled point creates a small island around itself.',
    'The best k on this particular split (about 17) is a noisy estimate too. A different split would move it, though the shape of the curve would remain.',
  ],
  'knn-k15': [
    'A vote among fifteen neighbours on two interleaved crescents.',
    'A stray point is outvoted by the others, so islands disappear. The boundary still follows the crescents because fifteen neighbours are still local.',
    'Prediction is the expensive part: every query must be compared with the stored data. Large systems use approximate nearest-neighbour indexes.',
  ],
  'knn-scale': [
    'Same method, other ruler: distance as the sum of the horizontal and vertical differences.',
    'Who counts as near changes, most of all along the diagonals. With well-separated groups the predictions barely change; near a boundary they do.',
    'Which metric is right is a question about the data, not about the algorithm. Changing the units of one feature has an even stronger effect.',
  ],
  'nb-blobs': [
    'Three round clouds, each described by a bell curve for x₁ and another for x₂.',
    'For a round cloud x₁ tells you nothing about x₂ once the class is known. So multiplying the two curves reproduces the true density.',
    'In this case the independence assumption is exact. Data like this flatter the method, so do not generalise from them.',
  ],
  'nb-aniso': [
    'Three tilted clouds, in which both features rise together.',
    'The product of the two marginal curves is always an ellipse with upright axes. It covers corners where the class has no points and misses the ends of the tilted cloud.',
    'Correlated features are in effect counted twice. In text, words that always occur together make the classifier absurdly certain.',
  ],
  'nb-kde': [
    'The bell curves replaced by curves shaped by the data: one small bump per point, added up.',
    'Each marginal may now have several peaks. But the product can only form a grid of peaks, every x₁-peak combined with every x₂-peak, and not a crescent.',
    'Better one-dimensional curves cannot repair a wrong assumption about how the dimensions interact. The bandwidth is an additional setting to choose.',
  ],
  'lda-aniso': [
    'Three classes with the same tilted shape at different places.',
    'Pooling the three covariances uses all the points to estimate one shape. Measured in units of that shape, each point goes to the nearest mean.',
    'Fisher derived the same direction without assuming normality: maximise the distance between the means relative to the spread within the classes.',
  ],
  'lda-rda': [
    'A small cloud inside a ring. Both have the same centre, but different spreads.',
    'QDA sees the difference in spread and draws a closed curve. LDA looks only at the means, which nearly coincide, so nothing is left to separate the classes.',
    'Values between 0 and 1 are useful in practice when a class has too few points for its own covariance. The best λ is found by cross-validation.',
  ],
  'svm-linear': [
    'Of all lines that separate two classes, the one with the most room on both sides.',
    'Widening the street stops when it touches points on both sides. Those points fix it; the rest exert no force and have weight zero.',
    'A wide margin is a reasonable principle with theory behind it, not a guarantee. It also depends on how the features are scaled.',
  ],
  'svm-outlier': [
    'One point of class B sitting deep in the territory of class A.',
    'C is the price of a violation. At 1000 it is cheaper to accept a very narrow street than to give up a single point.',
    'A “hard margin” sounds strict but means trusting every label completely. If labels can be wrong, a smaller C is usually safer.',
  ],
  'svm-rbf': [
    'The same optimisation with inner products replaced by `exp(−γ‖x − z‖²)`.',
    'This corresponds to a flat cut in a space of infinitely many dimensions, without ever computing coordinates there. In the plane the cut appears as a curve.',
    'γ sets the reach of each point. If it is very large the model memorises, if very small it is almost linear. γ and C must be tuned together.',
  ],
  'svm-circles': [
    'Disc and ring again, this time without building features by hand.',
    'Expanding (x·z + 1)² gives exactly the products of all squares, cross terms and linear terms. So the kernel computes an inner product in that larger space.',
    'In two dimensions this saves little. With 1000 features and degree 3 the explicit space has more than 10⁸ dimensions, while the kernel still costs one inner product.',
  ],
  'tree-grow': [
    'A tree that asks as many questions as it likes about two noisy crescents.',
    'The first splits follow the real structure. Later ones find small boxes containing a single odd point, which always improves the training score.',
    'Limiting depth or pruning afterwards is therefore essential. The usual way is to grow a large tree and cut it back using cross-validation.',
  ],
  'tree-view': [
    'The model as a flow chart instead of a map.',
    'A prediction follows one path from the root to a leaf, and the leaf returns the mix of classes among its training points. Anyone can check it by hand.',
    'Readable does not mean causal. If two features carry the same information, the tree uses one and says nothing about the other.',
  ],
  'tree-xor': [
    'Opposite corners share a class, so neither feature says anything on its own.',
    'Any single cut leaves about the same mix on both sides, and the gain is almost zero. After it, however, one more cut in each half separates everything.',
    'A stopping rule such as “stop if the gain is small” would give up here. That is a reason to grow first and prune later.',
  ],
  'tree-diag': [
    'A slanted boundary, approximated with horizontal and vertical cuts.',
    'Each step of the staircase needs its own question and its own data. Doubling the accuracy takes about twice as many leaves.',
    'The problem comes from the choice of coordinates. Rotated features, such as principal components, may fix it but make the questions unreadable.',
  ],
  'rf-grow': [
    'A vote of up to eighty trees, each trained on its own random selection of the data.',
    'Where all trees agree, the signal is strong. Where they disagree, their mistakes point in different directions and cancel.',
    'The number of trees is not a tuning parameter in the usual sense: more is almost never worse, only slower (rarely the error rate rises slightly; Probst and Boulesteix, 2018). The depth and the number of features per split do matter.',
  ],
  'rf-stack': [
    'Eight individual trees shown one above the other, with the average on top.',
    'A bootstrap sample repeats some points and omits others. As trees react strongly to small changes, each one draws different boxes around the ring.',
    'The instability that makes a single tree unreliable is exactly what makes averaging work. Averaging stable models, such as linear regressions, gains little.',
  ],
  'rf-bag': [
    'A forest without anything random in it.',
    'All trees see the same data and the same choices, so all are identical. In the formula ρ = 1, and the variance stays at σ² however many trees there are.',
    'It shows that the word “random” in the name is essential. An ensemble needs members that are good and that are wrong in different places.',
  ],
  'ada-stumps': [
    'A closed region built from cuts that each divide the plane by one straight line.',
    'The first stump gets one side of the ring wrong. Those points gain weight, so the next stump is chosen to separate them, and so on around the disc.',
    'Weak is enough: if every stump is better than chance by a fixed margin, the training error falls exponentially. Nothing similar is promised for the test error.',
  ],
  'ada-noise': [
    'Boosting on classes that genuinely overlap.',
    'A point on the wrong side of the true boundary is missed again and again, and each time its weight is multiplied. In the end the stumps chase a few impossible points.',
    'Watch the held-out curve and stop early, or lower the weight of each round. On clean data AdaBoost can improve for a long time after the training error has reached 0.',
  ],
  'gb-sine': [
    'A sine wave assembled from many small step functions.',
    'Each tree corrects a small part of the remaining error, and only 15% of the correction is applied. The next tree therefore sees almost the same problem again and can refine it.',
    'Small ν with many rounds generalises better than the reverse, at the cost of computing time. The result remains a staircase, however fine.',
  ],
  'gb-overfit': [
    'Large steps and deeper trees on the same noisy wave.',
    'With ν = 0.8 each tree removes most of what is left. After a few rounds what is left is noise, and the model learns that as well.',
    'The training curve gives no warning. Only a held-out set shows when to stop, and that set can then no longer serve as the final test.',
  ],
  'gb-cls': [
    'Boosting for yes/no answers. The trees add up to a score, which the S-curve turns into a probability.',
    'The residual y − p is large where the model is confidently wrong and small where it is right. So each round works mainly on the points near the boundary.',
    'Although the target is a class, each tree is a regression tree. Probabilities become too extreme if boosting runs for too long.',
  ],
  'perc-linear': [
    'The oldest learning algorithm for a neuron: change something only when you are wrong.',
    'Adding a misclassified point to w turns the line towards putting it on the correct side. Each correction moves w closer to any perfect solution, and that limits the number of corrections.',
    'It stops at the first line without mistakes, which may pass very close to a point. The SVM asks the same question but demands the widest margin.',
  ],
  'perc-xor': [
    'Four corners, where opposite ones share a class.',
    'Correcting one corner breaks another, so the weights go round in a cycle. No choice of weights works, since a line cannot put opposite corners together.',
    'The objection applied to a single layer. One hidden layer solves XOR, which was known at the time; what was missing was a good way to train it.',
  ],
  'mlp-moons': [
    'Two layers of ten units learning to separate two crescents.',
    'Each unit makes one soft fold in the plane. Together the folds bend space so that the last layer needs only a straight cut.',
    'The solution is one of many. Another random start gives different weights but almost the same boundary, so individual weights have no fixed meaning.',
  ],
  'mlp-net': [
    'The smallest interesting network: two inputs, four hidden units, one output.',
    'Two hidden units suffice in principle: one detects “at least one”, the other “both”, and the output subtracts. Four make training more reliable.',
    'Hidden units are often described with names like this, but nothing forces the network to learn tidy concepts. Here you can check by moving q.',
  ],
  'mlp-spirals': [
    'Two spirals wound around each other, a benchmark since the late 1980s.',
    'Every ReLU unit adds one fold, and folds in deeper layers multiply the number of flat pieces. That way a long winding boundary can be built from straight parts.',
    'Outside the data the pieces simply continue in straight lines, with high confidence. The network has learned the picture, not the idea “spiral”.',
  ],
  'mlp-vanish': [
    'Four layers with S-shaped activations, trained with plain gradient descent.',
    'The slope of the sigmoid is at most ¼, so each layer on the way back shrinks the signal to a quarter or less, unless the weights compensate. After four layers little is left for the first one.',
    'This blocked deep learning for years. ReLU, better initial weights, normalisation and shortcuts around layers are the standard answers today.',
  ],
  'mlp-overfit': [
    'More than a thousand weights for a small set of points that overlap.',
    'With that much freedom the network can treat every point individually. It does so late in training, after the broad pattern has been learned.',
    'Weight decay makes sharp shapes expensive; stopping early works in a similar way. Oddly, much larger networks sometimes overfit less, which is still not fully understood.',
  ],
  'cnn-edges': [
    'The Sobel filter, with negative weights on one side and positive ones on the other.',
    'On an even surface the two sides cancel and the result is 0. Where brightness changes from left to right they do not, so the walls light up.',
    'It measures change, not “edges” as we understand them. Shadows and textures respond too, and later layers have to sort that out.',
  ],
  'cnn-bank': [
    'The same face seen through six different filters.',
    'Each filter answers one local question everywhere, with only nine weights. A fully connected layer would need separate weights for each pixel and each position.',
    'These six are designed by hand. Learned filters in the first layer look similar, while those in deeper layers respond to combinations and are hard to name.',
  ],
  'cnn-stride': [
    'A filter that examines only every other position.',
    'Halving the width and height leaves a quarter of the numbers for the next layer, and each of them sees a larger part of the image.',
    'Skipping positions loses detail and makes the result depend on shifts by one pixel. Zero padding also puts an artificial dark border around the picture.',
  ],
  'rnn-vanish': [
    'A memory test: the answer is the first number, and 17 steps of noise follow.',
    'The error is known only at the end and must be passed back through every step. Each one shrinks it, so the weights learn from recent noise and not from the start.',
    'The network could represent the solution. It fails to learn it, and with other starting weights or a shorter gap it sometimes succeeds.',
  ],
  'rnn-lstm': [
    'The same test with a cell that can store something deliberately.',
    'The cell is changed by adding, not by multiplying with a matrix at each step. As long as the forget gate is near 1, both the content and the gradient travel unharmed.',
    'The gates cost about four times as many weights. Over thousands of steps even an LSTM forgets, because f is never exactly 1.',
  ],
  'rnn-sine': [
    'Continuing a sine wave from its recent values.',
    'A sampled sine satisfies `x_{t+1} = 2cos(ω) x_t − x_{t−1}`, with ω the angle per step. The last two values are all you need, so the short memory does no harm.',
    'A good result on this task says nothing about long-range memory. Benchmarks should contain the difficulty that you care about.',
  ],
  'att-reverse': [
    'A one-layer transformer that must output six digits in reverse order.',
    'The query depends only on the output position, so the solution is a fixed table: position i reads position 7 − i. Training finds it because every other choice costs loss.',
    'For other lengths the model has learned nothing, as it stores positions and not the rule “reverse”.',
  ],
  'att-sort': [
    'Five digits to be output in ascending order.',
    'Now the position to read depends on the values. The model has to compare tokens, so the attention pattern changes with every input.',
    'One layer solves this partly by counting which digits occur. Correct output does not prove that it follows the procedure you would use.',
  ],
  'att-max': [
    'At each position, output the largest digit seen so far.',
    'The mask sets attention to future positions to zero before the softmax. That lets one pass train all positions at once without anyone seeing the answer.',
    'Language models are trained in the same way to predict the next word. Attention to the largest token works here because digits have a natural order the model can learn.',
  ],
  'km-blobs': [
    'Four groups of points, four centres placed at random.',
    'Each centre moves to the middle of the points it currently holds and thereby gains some and loses others. After a few rounds nobody changes sides.',
    'The algorithm always returns k clusters, even for data without any. Compare several values of k before believing the picture.',
  ],
  'km-bad': [
    'The same data with an unlucky start.',
    'Once two centres share a group, neither can leave: every small move raises J. The solution is stable, although a better one exists.',
    'That is why software runs it many times and keeps the smallest J. Finding the true optimum is NP-hard in general.',
  ],
  'km-moons': [
    'Two crescents, which k-means divides the wrong way.',
    'A point belongs to the nearest centre, so the border between two clusters is always a straight line. No position of two centres gives a curved border.',
    'The algorithm works correctly here; its question is wrong for this shape. J would even call the true grouping worse.',
  ],
  'hier-ward': [
    'Points merging into groups and groups into larger ones, always the cheapest merge next.',
    'Merging nearby small groups costs little, while joining two real clusters costs a lot. This shows as a long vertical gap in the tree, a natural place to cut.',
    'A tree appears for any data, even pure noise. Its existence does not prove a hierarchy.',
  ],
  'hier-single': [
    'A face made of points, clustered by the shortest gap between groups.',
    'Only the closest pair counts, so a group can grow along a curve without limit. That follows the outline and the mouth.',
    'The same property is its weakness. A few stray points between two clusters form a bridge and merge them (“chaining”).',
  ],
  'db-smile': [
    'A face with eyes and a mouth, found without saying how many parts there are.',
    'Within each part the points are closer than ε, between parts there is a wider gap. The clusters are simply the connected dense regions.',
    'ε = 0.3 has been chosen to fit this picture. A little larger and the parts merge, a little smaller and they crumble.',
  ],
  'db-density': [
    'One tight and one loose cluster with noise around them.',
    'A single ε defines what counts as dense everywhere. What is dense for the loose cluster would merge everything near the tight one.',
    'HDBSCAN removes the problem by looking at all ε at once and keeping the clusters that persist longest.',
  ],
  'gmm-aniso': [
    'Three tilted clouds described by three adjustable ellipses.',
    'Each cycle refits centre and shape to the points that probably belong to a component. A slight tilt attracts points along that direction and so becomes stronger.',
    'k-means is the limiting case with equal round components and hard assignment. Here the shape is learned too, which takes more data.',
  ],
  'gmm-overlap': [
    'Two clouds that run into each other.',
    'In the overlap both could have produced a point. The responsibility says how likely each is, for instance 60% to 40%.',
    'These probabilities are only as good as the assumption of normal clouds. Taking them as certainty about real groups goes a step too far.',
  ],
  'pca-body': [
    'Four body measurements that all rise with overall size.',
    'If all columns are positively correlated, the direction of largest spread has weights of the same sign in all of them. That is an overall score, here “big or small”.',
    'The names of components are interpretations, not results. The sign of a component is arbitrary and may flip between programs.',
  ],
  'pca-scale': [
    'The same method applied to raw columns in different units.',
    'Variance has units. Area in square metres varies by hundreds, while another column varies by one, so the first dominates automatically.',
    'Measured in square kilometres, area would vanish instead. Standardise when the units are not comparable; do not when they are the same and their spread carries information.',
  ],
  'pca-swiss': [
    'A flat sheet rolled up in space, projected onto a plane.',
    'PCA measures straight-line distance through the air. For it, neighbouring layers of the roll are close, although they are far apart along the sheet.',
    'The data really have two dimensions, but curved ones. PCA reports three relevant components and so overestimates the intrinsic dimension.',
  ],
  'tsne-digits': [
    'Images of handwritten digits as points in 64 dimensions, arranged on a page.',
    'Images of the same digit are close in many dimensions at once. Keeping neighbours together is enough to form groups, without any labels.',
    'That two groups lie side by side does not mean that the digits are similar. Use the picture to form hypotheses, and test them on the original data.',
  ],
  'umap-digits': [
    'The same digits, laid out like a network of springs.',
    'Each point is linked to its 15 nearest neighbours. Links pull together, randomly chosen pairs push apart, and the groups emerge.',
    'UMAP is faster than t-SNE on large data and is often said to preserve global structure better. Much of that difference comes from how the layout is initialised.',
  ],
  'tsne-swiss': [
    'The rolled sheet from the PCA example, flattened by a method that looks only at neighbours.',
    'Along the sheet neighbours form an unbroken chain, while the next layer of the roll is not a neighbour. So the roll can be opened.',
    'If the points were sparser, neighbours would jump from layer to layer and the roll would tear or stay folded. The number of neighbours is the critical setting.',
  ],
  'tsne-perp': [
    'Five true clusters, viewed with too narrow a horizon.',
    'At perplexity 4 each point tries to stay near only a few others. Chance groups of four or five then hold together and drift away from the rest.',
    'Even random noise gives convincing clumps this way. Look at several perplexities before you believe in a cluster.',
  ],
  'ae-digits': [
    'A map on which every location stands for a picture of a digit.',
    'Only two numbers pass through the bottleneck. To rebuild well, the network must place similar images near each other, because nearby codes give similar pictures.',
    'Tiles between groups often show digits that do not exist. The blur is a result of squared error, which rewards the average of all candidates.',
  ],
  'ae-linear': [
    'The same network without any curvature.',
    'A product of linear layers is one linear map. With two code numbers it can reach only a flat plane in 64 dimensions, and PCA already finds the best one.',
    'The plane is the same but the axes are not: the codes need not be perpendicular or sorted by variance, as they are in PCA.',
  ],
  'ae-rec': [
    'Digits the network has never seen, with the codes and reconstructions.',
    '0, 1 and 7 differ clearly, so two numbers are enough to say which one it is and roughly how it is drawn. Personal details of the handwriting are lost.',
    'With all ten digits two numbers are far too few. Good reconstructions of an easy subset do not show that the code is general.',
  ],
  'band-greedy': [
    'Ten machines and a player who always chooses the best average so far.',
    'Estimates are corrected only for arms that are pulled. A good arm with bad luck at first is never tried again, so the error is never discovered.',
    'Greedy earns more early on and falls behind later. If you may pull only a few times, it is not a bad strategy.',
  ],
  'band-eps': [
    'Mostly greedy, but one pull in ten is random.',
    'All arms continue to be tested, so every wrong estimate is corrected eventually. The price is constant: 9 of 10 random pulls hit an arm that is not the best.',
    'With fixed ε the regret grows linearly forever. Reducing ε over time, about like 1/t, avoids that.',
  ],
  'band-ucb': [
    'Each arm is judged by the best value it could plausibly have.',
    'The bonus is large for arms that have rarely been pulled. Either the arm really is good, or it is tried and loses its bonus. Exploration goes where uncertainty is.',
    'c = 2 suits rewards of this scale and has to be adapted to others. UCB also handles delayed answers badly, because it keeps choosing the same arm in the meantime.',
  ],
  'band-ts': [
    'Five adverts, each with an unknown click rate.',
    'For every arm there is a Beta distribution of plausible rates. Drawing one value from each and taking the largest means that each arm is shown as often as it is likely to be best.',
    'The differences are small (3 to 6.5%), so it takes thousands of views. Unlike a fixed A/B test, it sends fewer people to the bad adverts, but simple significance tests no longer apply.',
  ],
  'band-optimist': [
    'A greedy player with wildly exaggerated expectations.',
    'Whatever is pulled falls below 5 and looks worse than arms that have not been tried. So all arms are tested several times before the estimates become realistic.',
    'The effect exists only at the start. If the arms change later, no curiosity is left. The initial value also requires an idea of the scale of the rewards.',
  ],
  'ql-cliff': [
    'A shortcut right beside a cliff, learned by a method that assumes perfect behaviour later.',
    'The maximum in the update asks what the best move would bring, not what an exploring agent does. So the cells at the edge get good values in spite of the falls.',
    'The learned path is optimal once exploration is switched off. During learning it costs more than SARSA’s: “better policy” and “better performance” are different things.',
  ],
  'ql-sarsa': [
    'The same cliff, learned by a method that takes its own mistakes into account.',
    'In 10% of steps the agent moves at random. Next to the cliff that sometimes costs −100, and SARSA includes this in the value of those cells.',
    'If ε is reduced to 0 slowly enough, SARSA too ends up on the short path in theory. In a simulated run of 3000 episodes it still took the long one, so do not count on it.',
  ],
  'ql-maze': [
    'A maze with a reward only at the goal.',
    'At first only the cell before the goal learns something. Each later visit carries the value one cell further back, so the knowledge travels from the end to the beginning.',
    'That is slow: one step per visit. Eligibility traces or replaying stored experience pass the value back much faster.',
  ],
  'ql-windy': [
    'A grid in which wind pushes the agent upward in some columns.',
    'The agent is not told about the wind. It only notices that moves end elsewhere, and the values adjust. This is called model-free learning.',
    'If the wind changed, everything would have to be learned again. A method with a model of the world would only need to correct that part.',
  ],
  'ql-pits': [
    'A slippery floor: one move in five goes sideways.',
    'The value of a move is an average over what may happen. Beside a pit this average contains a 10 to 20% chance of falling, so a detour pays.',
    'Here caution is right even without exploration, unlike at the cliff. The danger lies in the environment itself.',
  ],
  'pg-corridor': [
    'Three cells that look alike to the agent, then the goal. The middle cell reverses left and right.',
    'Any fixed rule gets stuck somewhere. A random mixture always gets through in the end, and at about 59% “right” it does so fastest.',
    'Partial observation is what makes chance useful here. If the agent could see its cell, a deterministic policy would be best, as the next case shows.',
  ],
  'pg-table': [
    'The same corridor, but the agent knows which cell it is in.',
    'Now there is one best move for every cell. Its probability rises until almost nothing is left for the others.',
    'The softmax never reaches exactly 1, so a little randomness remains. Three steps are the shortest way, hence the value of −3.',
  ],
  'pg-maze': [
    'A maze learned by reinforcing whole episodes.',
    'All moves of a good episode are made more likely, even the pointless ones in it. Only over many episodes do the useful moves stand out.',
    'Compare with Q-learning in the same maze: it learns from every single step and needs fewer episodes. Policy gradients pay off with continuous moves or when chance is part of the best policy.',
  ],
};
const XPL_TOPICS = {
  'gd': [
    'On a quadratic with curvatures between `m` and `M`, a step multiplies the error in each direction by `(1 − ηλ)`, with λ the curvature there. It converges only if `η < 2/M`, and the slowest direction shrinks by `1 − ηm`. The ratio `κ = M/m` (condition number) sets the difficulty.',
    'These are two-dimensional pictures. In a network with millions of weights saddles are far more common than bad local minima, and gradients are noisy estimates from mini-batches.',
  ],
  'biasvar': [
    '`E[(y − f̂(x))²] = (E[f̂(x)] − f(x))² + Var[f̂(x)] + σ²`: squared bias, variance and noise. `f` is the truth, `f̂` the fitted model, and `E` the average over training sets.',
    'You can compute it here only because the truth is known. The decomposition is exact for squared error only, and very large networks can leave the U-curve again (“double descent”).',
  ],
  'cv': [
    '`CV = (1/k) Σ_j error on fold j`, each time using a model that has not seen fold j. One-standard-error rule: take the simplest model whose CV error is within one standard error of the lowest.',
    'Folds must be exchangeable. With time series, repeated patients or duplicate records, random folds leak information and the estimate is too good.',
  ],
  'metrics': [
    'With TP, FP, FN, TN the four counts: precision `TP/(TP + FP)`, recall `TP/(TP + FN)`, specificity `TN/(TN + FP)`, `F1 = 2PR/(P + R)` from precision P and recall R. MCC is the correlation between truth and decision, from −1 to 1.',
    'Precision depends on how common positives are; recall and specificity do not. A test validated on 30% positives has much lower precision where 1% are.',
  ],
  'roc': [
    'Curve: `(FPR(t), TPR(t))` as the threshold t falls. `AUC = P(score of a random positive > score of a random negative)`, with ties counting half. 0.5 is chance, 1 is perfect ranking.',
    'AUC looks only at the ordering of the scores, not at whether the probabilities are right. It also averages over thresholds nobody would use.',
  ],
  'regpath': [
    'Minimise `(1/2n)‖y − Xβ‖² + λ(α‖β‖₁ + ½(1 − α)‖β‖²)`: α = 1 is the lasso, α = 0 ridge, in between the elastic net. β are the coefficients and λ the strength of the penalty. The lasso path consists of straight pieces.',
    'The columns must be standardised first, otherwise the penalty depends on the units. The order of entry shows usefulness for prediction, not causation.',
  ],
  'linreg': [
    'Minimise `J(a, b) = Σ (y_i − a − bx_i)²`. Setting the derivatives to zero gives `b = Σ(x_i − x̄)(y_i − ȳ)/Σ(x_i − x̄)²` and `a = ȳ − b x̄`, with bars for means.',
    'The fit itself needs no assumptions. Standard errors and p-values need independent errors of constant variance, and extrapolation beyond the data needs luck.',
  ],
  'poly': [
    'Model `y = Σ_{j≤d} a_j x^j`: linear in the coefficients `a_j`, so least squares applies unchanged. With `d + 1` equal to the number of points (all x different), the training error is 0.',
    'Degree is only one kind of complexity. Raw powers are also badly conditioned, so careful software uses orthogonal polynomials, or splines, which do not swing at the edges.',
  ],
  'ridgelasso': [
    'Ridge: `min ‖y − Xβ‖² + λ‖β‖²`, solution `β = (X^T X + λI)^{−1}X^T y`. Lasso: `min ‖y − Xβ‖² + λ‖β‖₁`; for orthonormal columns it moves each coefficient towards 0 by `λ/2` and stops there.',
    'Shrinking adds bias on purpose, to reduce variance. In Bayesian terms ridge is a normal prior and the lasso a double-exponential prior on the coefficients.',
  ],
  'logistic': [
    '`p = σ(w·x + b)`, so the log-odds `log(p/(1 − p))` are linear in x. Minimise the cross-entropy `−Σ [y log p + (1 − y) log(1 − p)]`; its gradient is `Σ (p_i − y_i)x_i`. The loss is convex, so there are no local minima.',
    'It assumes that the log-odds really are linear in the chosen features. The boundary may still be good when the probabilities away from it are not.',
  ],
  'knn': [
    'Predict the majority among the k points with the smallest `d(x, x_i)`. Cover and Hart: with unlimited data the error of 1-NN is at most twice the lowest possible error.',
    'Everything depends on the distance, so features need comparable scales. In many dimensions all distances become similar and “nearest” loses its meaning.',
  ],
  'nbayes': [
    '`P(c | x) ∝ P(c) Π_j p(x_j | c)`: prior times the product of one density per feature. With normal densities, each class needs only a mean and a variance per feature.',
    'Independence is almost never true. The decision can still be right, as only the largest value matters, but the probabilities are typically far too extreme.',
  ],
  'lda': [
    'With normal classes of mean `μ_c`, covariance `Σ_c` and prior `π_c`, the score is `−½ log|Σ_c| − ½(x − μ_c)^T Σ_c^{−1}(x − μ_c) + log π_c`. If all `Σ_c` are equal, the quadratic terms cancel between classes and the boundary is linear.',
    'Normality is assumed; LDA tolerates mild violations. QDA needs far more data, about d²/2 numbers per class for d features.',
  ],
  'svm': [
    'Minimise `½‖w‖² + C Σ ξ_i` subject to `y_i(w·x_i + b) ≥ 1 − ξ_i`, `ξ_i ≥ 0`. The street is `2/‖w‖` wide and `ξ_i` measures by how much point i violates it. In the dual form data appear only as `x_i·x_j`, which can be replaced by a kernel `k(x_i, x_j)`.',
    'C and the kernel width must be tuned. The output is a score, not a probability, and training time grows at least with the square of the number of points.',
  ],
  'dtree': [
    'Gini impurity `G = 1 − Σ_c p_c²`, entropy `−Σ_c p_c log₂ p_c`, with `p_c` the share of class c in the node. Choose the split with the largest drop `G − (n_L/n)G_L − (n_R/n)G_R`, where L and R are the two children.',
    'The search is greedy: it never reconsiders a split. Small changes in the data can produce a very different tree, so the explanation it offers is less stable than it looks.',
  ],
  'forest': [
    'For B trees with variance σ² and pairwise correlation ρ, the average has variance `ρσ² + (1 − ρ)σ²/B`. More trees remove the second term; random features at each split lower ρ. Each tree leaves out about `1/e ≈ 37%` of the points.',
    'Averaging reduces variance, not bias. A forest cannot extrapolate either: its predictions never leave the range of the training targets.',
  ],
  'adaboost': [
    'Error of the round `ε = Σ w_i [wrong]` (the weights add up to 1), `α = ½ log((1 − ε)/ε)`, then `w_i ← w_i e^{−α y_i h(x_i)}` and rescale. This is stagewise minimisation of the exponential loss `Σ e^{−y_i F(x_i)}`.',
    'Exponential loss punishes confident mistakes extremely hard, so wrong labels attract ever more weight. LogitBoost and gradient boosting use milder losses.',
  ],
  'gboost': [
    '`F_m(x) = F_{m−1}(x) + ν h_m(x)`, with the tree `h_m` fitted to the negative gradient `−∂L/∂F` at each point. For `L = ½(y − F)²` that is the residual `y − F`. ν is the learning rate.',
    'It lowers bias step by step and, unlike a forest, it can overfit with too many rounds. ν, tree size and number of rounds must be tuned together, normally with early stopping.',
  ],
  'perceptron': [
    'Prediction `sign(w·x + b)`, update `w ← w + ηyx` only after a mistake. Novikoff: if the data fit in a ball of radius R and some line has margin γ, there are at most `(R/γ)²` mistakes.',
    'The line found is any separating line, not the best, and it depends on the order of the examples. If the classes overlap, there is no convergence at all.',
  ],
  'mlp': [
    'Forward: `a^l = φ(W^l a^{l−1} + b^l)`. Backward: `δ^{l−1} = (W^l)^T δ^l ⊙ φ′(z^{l−1})`, and the gradient of `W^l` is `δ^l (a^{l−1})^T`. φ is the activation, z the weighted sum before it, δ the error signal, ⊙ multiplication entry by entry.',
    'One hidden layer can approximate any continuous function on a bounded region, but the theorem does not say how many units are needed or that training will find the weights.',
  ],
  'cnn': [
    '`(I * K)(i, j) = Σ_{a,b} I(i + a, j + b) K(a, b)`: image I, filter K. Output width `⌊(n + 2p − k)/s⌋ + 1` for image size n, padding p, filter size k and stride s.',
    'Two assumptions are built in: only neighbouring pixels matter at first, and a pattern means the same everywhere. That suits images, and not a table whose columns can be reordered.',
  ],
  'rnn': [
    'The gradient over T steps contains the product `Π_t W^T diag(1 − h_t²)`. If its factors are on average smaller than 1 it vanishes, if larger it explodes. LSTM: `c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t`, so with a forget gate `f_t ≈ 1` the gradient passes unchanged.',
    'c̃ is the new candidate content and i the input gate. In language processing these models have largely been replaced by transformers; they are still used for streams and small devices.',
  ],
  'attention': [
    '`Attention(Q, K, V) = softmax(QK^T/√d) V`. Rows of Q are queries, of K keys, of V values; d is the length of a key. Dividing by √d keeps the products at a size where the softmax does not saturate.',
    'Attention ignores order unless positions are added to the input. Its cost grows with the square of the length. Its weights show where information was read, not why a decision was made.',
  ],
  'kmeans': [
    'Minimise `J = Σ_i ‖x_i − μ_{c(i)}‖²`, with `c(i)` the centre assigned to point i. For fixed centres the nearest is best; for fixed assignments the mean is best. J never rises and there are finitely many assignments, so it stops.',
    'It assumes round clusters of similar size and spread, and you must supply k. Outliers pull the means, and scaling a feature changes the result.',
  ],
  'hier': [
    'Distance between groups A and B: single `min d(a, b)`, complete `max d(a, b)`, average the mean over pairs, Ward the increase in the sum of squares, `|A||B|/(|A| + |B|) · ‖μ_A − μ_B‖²`.',
    'Merges are never undone, so an early mistake stays. Memory grows with n², which limits it to some tens of thousands of points.',
  ],
  'dbscan': [
    '`N_ε(x)` = the points within ε of x. Core point: `|N_ε(x)| ≥ minPts`. Two core points are in the same cluster if a chain of core points with steps of at most ε connects them.',
    'The result does not depend on random starts, except that a border point between two clusters goes to whichever reaches it first. ε is hard to choose in many dimensions.',
  ],
  'gmm': [
    '`p(x) = Σ_k π_k N(x; μ_k, Σ_k)`. E step: `r_{ik} = π_k N(x_i; μ_k, Σ_k)/Σ_j π_j N(x_i; μ_j, Σ_j)`. M step: weighted means, covariances and shares using `r_{ik}`.',
    'EM finds a local maximum. The likelihood is even unbounded, because a component can shrink onto a single point, so implementations add a small minimum variance.',
  ],
  'pca': [
    'Covariance `C = X^T X/(n − 1)` for centred data X. `Cv_k = λ_k v_k`; component k is `Xv_k`, and its share of the variance is `λ_k/Σ_j λ_j`. The first k components give the best approximation of rank k (Eckart–Young).',
    'It finds large variance, which need not be what matters: a class difference can hide in a component with small variance. Only straight directions are found.',
  ],
  'tsne': [
    '`p_{j|i} ∝ exp(−‖x_i − x_j‖²/2σ_i²)` in the data, `q_{ij} ∝ (1 + ‖y_i − y_j‖²)^{−1}` in the picture. Minimise `KL(P‖Q) = Σ p_{ij} log(p_{ij}/q_{ij})`. The heavy tail lets moderately distant points move far apart, so clusters do not crowd.',
    'Distances between clusters, their sizes and densities carry little meaning. Different seeds give different pictures.',
  ],
  'autoenc': [
    'Minimise `Σ ‖x − D(E(x))‖²`: encoder E, decoder D, code `z = E(x)`. If both are linear, the best D∘E is the projection onto the first PCA components.',
    'A plain autoencoder says nothing about codes between the training examples. Variational autoencoders add a condition on the distribution of z so that new samples make sense.',
  ],
  'bandit': [
    'Regret after T pulls: `Σ_t (μ* − μ_{a_t})`, with `μ*` the best mean. UCB picks the largest `Q(a) + c√(ln t/N(a))`, with Q the average so far and N the number of pulls. The best possible regret grows like log T (Lai and Robbins).',
    'The means are assumed constant and the pulls independent. If tastes change or the context matters, you need sliding windows or contextual bandits.',
  ],
  'qlearn': [
    'Q-learning: `Q(s, a) ← Q(s, a) + α[r + γ max_{a′} Q(s′, a′) − Q(s, a)]`. SARSA replaces the maximum by `Q(s′, a′)` for the move actually taken next. α is the learning rate, γ the discount, r the reward, s′ the next cell.',
    'A table works only for few states. Convergence needs every move in every cell to be tried again and again, and a shrinking α.',
  ],
  'pgrad': [
    '`∇J = E[ Σ_t G_t ∇ log π(a_t | s_t) ]`, with `G_t` the return from step t onward and π the probability of the move. A baseline b(s) gives `(G_t − b)`: same average, less variance.',
    'Estimates are very noisy and every episode is used only once. Actor–critic methods and PPO are descendants that reduce both problems.',
  ],
};
