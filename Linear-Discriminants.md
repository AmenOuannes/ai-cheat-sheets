# Discriminants linéaires (Semaine 5)

## 1. Concepts fondamentaux
- **Modèle discriminatif** : Calcule directement la frontière $$h(x) = w^T x + w_0$$ sans estimer les densités $$P(x|C)$$ (principe de Vapnik).
- **Géométrie** : Le vecteur $$w$$ définit l'orientation de l'hyperplan ; le biais $$w_0$$ définit sa position par rapport à l'origine.
- **Distance d'un point à l'hyperplan** : $$d = \frac{|h(x)|}{\|w\|}$$.
- **Règle de décision binaire** : Assigner la classe $$C_1$$ si $$h(x) \ge 0$$, sinon assigner $$C_2$$.

## 2. Algorithmes d'apprentissage linéaire
- **Perceptron (Rosenblatt)** :
  - Minimise l'erreur sur les données mal classées $$Y$$ : $$E_{percp} = -\sum_{x^t \in Y} r^t (w^T x^t + w_0)$$.
  - Mise à jour : $$w \leftarrow w + \eta \sum r^t x^t$$ et $$w_0 \leftarrow w_0 + \eta \sum r^t$$.
  - Propriété : Converge si les données sont linéairement séparables ; boucle indéfiniment sinon.
- **Moindres carrés (MSE)** :
  - Minimise $$E_{quad} = \frac{1}{2}\sum (r^t - (w^T x^t + w_0))^2$$ avec $$r^t \in \{-1, +1\}$$.
  - Défaut : Très sensible aux données éloignées de l'hyperplan (pénalise les points même bien classés).
- **Régression logistique** :
  - Modélise $$P(C_1|x) = \sigma(w^T x + w_0) = \frac{1}{1 + \exp(-(w^T x + w_0))}$$.
  - Minimise l'entropie croisée (négatif de la log-vraisemblance Bernoulli).
  - Dérivée de la sigmoïde : $$\sigma'(a) = \sigma(a)(1 - \sigma(a))$$.

## 3. Régularisation et entraînement
- **Ridge (L2)** : Ajoute la pénalité $$\lambda \sum w_i^2$$ (réduit l'amplitude des poids, limite le surapprentissage).
- **Lasso (L1)** : Ajoute la pénalité $$\lambda \sum |w_i|$$ (annule certains poids, effectue une sélection de variables).
- **SGD (Descente de gradient stochastique)** : Met à jour les poids point par point avec un taux d'apprentissage décroissant $$\eta_l = 1/l$$.
- **Centrage/Réduction** : Requis avant d'appliquer une régularisation L1 ou L2.

## 4. Multi-classes et non-linéarité
- **Un contre tous (One-vs-Rest)** : Entraîne $$K$$ classifieurs ; conserve le score maximal $$\operatorname{argmax}_i h_i(x)$$ ; peut générer des zones ambiguës.
- **Un contre un (One-vs-One)** : Entraîne $$\frac{K(K-1)}{2}$$ classifieurs par paires ; décision par vote majoritaire.
- **Fonctions de base $$\phi(x)$$** : Projette les données $$\mathbb{R}^D \to \mathbb{R}^K$$ pour rendre un problème séparable linéairement (ex. : résolution du XOR en 3D).

## 5. Classes Scikit-Learn
- `LinearDiscriminantAnalysis` : Approche paramétrique avec matrice de covariance partagée.
- `LogisticRegression` : Classification probabiliste par entropie croisée.
- `SGDClassifier` : Optimisation à grande échelle en ligne.
- `RidgeClassifier` / `Lasso` : Modèles avec contraintes L2 ou L1.
