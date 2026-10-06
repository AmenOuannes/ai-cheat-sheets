# Méthodes à noyau et SVM (Semaine 6)

## 1. SVM Linéaire (Marge maximale)
- **Critère géométrique** : Maximiser la marge $$\rho = \frac{2}{\|w\|}$$, équivalent à minimiser $$\frac{1}{2}\|w\|^2$$.
- **Contrainte stricte** : $$r^t(w^T x^t + w_0) \ge +1, \quad \forall t \in \{1, \dots, N\}$$ avec $$r^t \in \{-1, +1\}$$.
- **Vecteurs de support** : Points d'entraînement sur la marge vérifiant $$r^t(w^T x^t + w_0) = 1$$ avec multiplicateur $$\alpha^t > 0$$.
- **Biais optimal** : Moyenne sur l'ensemble des vecteurs de support $$M$$ : $$w_0 = \frac{1}{|M|}\sum_{t \in M} (r^t - w^T x^t)$$.

## 2. Formulation duale de Lagrange
- **Formulation primale** : $$L_p = \frac{1}{2}\|w\|^2 - \sum_{t=1}^N \alpha^t [r^t(w^T x^t + w_0) - 1]$$.
- **Vecteur de poids dual** : $$w = \sum_{t=1}^N \alpha^t r^t x^t$$ avec contrainte d'égalité $$\sum_{t=1}^N \alpha^t r^t = 0$$.
- **Formulation duale à maximiser** : $$L_d = \sum_{t=1}^N \alpha^t - \frac{1}{2}\sum_{t=1}^N \sum_{s=1}^N \alpha^t \alpha^s r^t r^s (x^t)^T x^s$$.
- **Complexité algorithmique** : Dépendant du nombre d'exemples $$N$$ et non de la dimension d'entrée ; temps en $$O(N^3)$$, mémoire en $$O(N^2)$$.

## 3. Marges douces et variables d'écart
- **Variables de ressort (slack)** : $$\xi^t \ge 0$$ intégrées selon $$r^t(w^T x^t + w_0) \ge 1 - \xi^t$$.
  - $$\xi^t = 0$$ : Donnée hors marge, bien classée.
  - $$0 < \xi^t \le 1$$ : Donnée dans la marge, bien classée.
  - $$\xi^t > 1$$ : Donnée mal classée.
- **Constante d'erreur C** : Encadrement dual $$0 \le \alpha^t \le C$$.
  - Grand $$C$$ : Pénalise fortement les erreurs (marge étroite, risque de surapprentissage).
  - Petit $$C$$ : Tolère les violations (marge plus large, risque de sous-apprentissage).
- **Perte Hinge** : $$L(y^t, r^t) = \max(0, 1 - y^t r^t)$$.

## 4. Astuce du noyau (Kernel Trick)
- **Définition** : Produit scalaire implicite dans l'espace projeté $$K(x, y) = \phi(x)^T \phi(y)$$.
- **Évaluation du classifieur** : $$h(x) = \sum_{t \in M} \alpha^t r^t K(x^t, x) + w_0$$.
- **Noyaux usuels** :
  - Linéaire : $$K(x, y) = x^T y$$.
  - Polynomial d'ordre $$q$$ : $$K(x, y) = (x^T y + 1)^q$$.
  - Gaussien (RBF) : $$K(x, y) = \exp\left(-\frac{\|x - y\|^2}{\sigma^2}\right)$$ (espace de dimension infinie).
- **Matrice de Gram** : Matrice carrée symétrique semi-définie positive $$G \in \mathbb{R}^{N \times N}$$ telle que $$G_{ts} = K(x^t, x^s)$$.

## 5. Classes Scikit-Learn
- `svm.SVC` : Classification à noyau non linéaire via programmation quadratique.
- `svm.LinearSVC` : Version linéaire optimisée pour grands volumes de données.
- `linear_model.SGDClassifier(loss='hinge')` : Émulation SVM linéaire par descente stochastique en flux continu.
