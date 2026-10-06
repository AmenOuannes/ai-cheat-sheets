# Discriminants linéaires (Semaine 5)

## 1. Concepts fondamentaux
- **Modèle discriminatif** : Calcule directement la frontière $$h(x) = w^T x + w_0$$ sans estimer les densités $$P(x|C)$$.
- **Géométrie** : Le vecteur $$w$$ définit l'orientation de l'hyperplan ; le biais $$w_0$$ définit sa position par rapport à l'origine.
- **Distance d'un point à l'hyperplan** : $$d = \frac{|h(x)|}{\|w\|}$$.
- **Règle de décision binaire** : Assigner la classe $$C_1$$ si $$h(x) \ge 0$$, sinon assigner $$C_2$$.

## 2. Algorithmes d'apprentissage linéaire
- **Perceptron (Rosenblatt)** :
  - Minimise l'erreur sur les données mal classées $$Y$$ : $$E = -\sum_{x^t \in Y} r^t (w^T x^t + w_0)$$.
  - Mise à jour : $$w \leftarrow w + \eta \sum r^t x^t$$ et $$w_0 \leftarrow w_0 + \eta \sum r^t$$.
  - Propriété : Converge si les données sont linéairement séparables dans $$\mathbb{R}^D$$ ; oscille sinon.
- **Moindres carrés (MSE)** :
  - Minimise $$E = \frac{1}{2}\sum (r^t - (w^T x^t + w_0))^2$$ avec $$r^t \in \{-1, +1\}$$.
  - Défaut : Forte sensibilité aux points aberrants bien classés mais éloignés de l'hyperplan.
- **Régression logistique** :
  - Modélise la probabilité $$P(C_1|x) = \sigma(w^T x + w_0) = \frac{1}{1 + \exp(-(w^T x + w_0))}$$.
  - Minimise l'entropie croisée issue de la log-vraisemblance.
  - Dérivée de la sigmoïde : $$\sigma'(a) = \sigma(a)(1 - \sigma(a))$$.

## 3. Régularisation et optimisation
- **Régression Ridge** : Ajoute une pénalité L2 : $$\lambda \sum_{i=1}^D w_i^2$$ pour limiter la norme des poids.
- **Régression Lasso** : Ajoute une pénalité L1 : $$\lambda \sum_{i=1}^D |w_i|$$ pour annuler des composantes (parcimonie).
- **Descente de gradient stochastique (SGD)** : Mise à jour par point unique avec taux décroissant $$\eta_l = \frac{1}{l}$$.
- **Normalisation préalable** : Centrage et réduction requis dans $$\mathbb{R}^D$$ avant toute pénalisation L1 ou L2.

## 4. Multi-classes et transformation d'espace
- **Un contre tous (One-vs-Rest)** : Entraîne $$K$$ modèles binaires ; sélectionne $$\arg\max_i h_i(x)$$.
- **Un contre un (One-vs-One)** : Entraîne $$\frac{K(K-1)}{2}$$ séparateurs par paires ; vote majoritaire.
- **Fonctions de base** : Projection non linéaire $$\phi : \mathbb{R}^D \to \mathbb{R}^K$$ pour rendre les données séparables (ex. XOR dans $$\mathbb{R}^3$$).

## 5. Classes Scikit-Learn
- `LinearDiscriminantAnalysis` : Modèle paramétrique avec matrice de covariance partagée.
- `LogisticRegression` : Modèle probabiliste pour estimer les probabilités a posteriori.
- `SGDClassifier` : Optimisation linéaire pour grands jeux de données.
- `RidgeClassifier` / `Lasso` : Classifieurs avec pénalités régularisatrices.
