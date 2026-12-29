// Assembles index.html from the parts in this folder:  node src/build.mjs
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const here = dirname(fileURLToPath(import.meta.url));
const R = (f) => readFileSync(join(here, f), 'utf8');
const js = ['core.js', 'v3x.js', 'ml.js', 'nn.js', 'explain.js', 'refs.js', 'ctl.js', 'data.js', 'cat.js', 's-fnd.js', 's-reg.js', 's-cls.js', 's-ens.js', 's-nn.js', 's-clu.js', 's-dim.js', 's-rl.js', 'story.js', 'hist.js', 'tree.js', 'learn.js', 'boot.js']
  .filter((f) => existsSync(join(here, f)));
const head = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<!-- Machine Learning Explorer · Copyright (c) 2026 Hossein Basereh · All rights reserved -->
<title>Machine Learning Explorer</title>
<meta name="description" content="Interactive 3-D explorer of machine learning, every model trained live in the browser on data you can edit: gradient descent and its variants on loss surfaces, bias and variance, cross-validation, ROC and precision–recall, regularisation paths, linear, polynomial, ridge and lasso regression, logistic regression, k nearest neighbours, naive Bayes, LDA and QDA, support vector machines with kernels, decision trees, random forests, AdaBoost and gradient boosting, the perceptron, multilayer networks and back-propagation, convolution, RNNs and LSTMs, attention and transformers, k-means, hierarchical clustering, DBSCAN, Gaussian mixtures and EM, PCA, t-SNE and UMAP, autoencoders, bandits, Q-learning, SARSA and policy gradients.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,100..900&family=STIX+Two+Text:ital,wght@0,400;0,600;1,400&display=swap">
<style>
${R('base.css')}
${R('app.css')}
</style>
</head>
`;
const body = R('body.html');
const script = `<script src="https://cdn.jsdelivr.net/npm/three@0.149.0/build/three.min.js"></script>
<script>
(() => {
'use strict';
${js.map((f) => `/* ===== ${f} ===== */\n` + R(f)).join('\n')}
})();
</script>
</body>
</html>
`;
const out = head + body + script;
writeFileSync(join(here, '..', 'index.html'), out);
console.log('index.html', (out.length / 1024).toFixed(0) + ' KB from', js.length, 'scripts');
