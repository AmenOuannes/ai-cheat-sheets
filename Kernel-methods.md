## 1. SVM linéaire (marge maximale)

- **Critère géométrique** : Maximiser la marge, ce qui équivaut à minimiser la norme de \(w\).

$$
\rho = \frac{2}{\|w\|}
$$

$$
\frac{1}{2}\|w\|^2
$$

- **Contrainte stricte** :

$$
r^t(w^T x^t + w_0) \geq 1, \quad \forall t \in \{1, \dots, N\}, \quad r^t \in \{-1, +1\}
$$

- **Vecteurs de support** : Points d’entraînement sur la marge, avec \(\alpha^t > 0\).

$$
r^t(w^T x^t + w_0) = 1
$$

- **Biais optimal** : Moyenne calculée sur l’ensemble des vecteurs de support \(M\).

$$
w_0 = \frac{1}{|M|}\sum_{t \in M} (r^t - w^T x^t)
$$

## 2. Formulation duale de Lagrange

- **Formulation primale** :

$$
L_p = \frac{1}{2}\|w\|^2 - \sum_{t=1}^N \alpha^t [r^t(w^T x^t + w_0) - 1]
$$

- **Vecteur de poids dual** :

$$
w = \sum_{t=1}^N \alpha^t r^t x^t
$$

- **Contrainte d’égalité** :

$$
\sum_{t=1}^N \alpha^t r^t = 0
$$

- **Formulation duale à maximiser** :

$$
L_d = \sum_{t=1}^N \alpha^t - \frac{1}{2}\sum_{t=1}^N \sum_{s=1}^N \alpha^t \alpha^s r^t r^s (x^t)^T x^s
$$

- **Complexité algorithmique** : Elle dépend du nombre d’exemples \(N\), et non de la dimension d’entrée.

$$
\text{Temps} = O(N^3)
$$

$$
\text{Mémoire} = O(N^2)
$$

## 3. Marges douces et variables d’écart

- **Variables d’écart (slack)** :

$$
\xi^t \geq 0
$$

$$
r^t(w^T x^t + w_0) \geq 1 - \xi^t
$$

  - \(\xi^t = 0\) : Donnée hors marge et bien classée.
  - \(0 < \xi^t \leq 1\) : Donnée dans la marge et bien classée.
  - \(\xi^t > 1\) : Donnée mal classée.

- **Constante d’erreur \(C\)** : Encadrement dual.

$$
0 \leq \alpha^t \leq C
$$

  - Grand \(C\) : Pénalise fortement les erreurs. La marge est plus étroite et le risque de surapprentissage augmente.
  - Petit \(C\) : Tolère les violations. La marge est plus large et le risque de sous-apprentissage augmente.

- **Perte hinge** :

$$
L(y^t, r^t) = \max(0, 1 - y^t r^t)
$$

## 4. Astuce du noyau (kernel trick)

- **Définition** : Produit scalaire implicite dans l’espace projeté.

$$
K(x, y) = \phi(x)^T \phi(y)
$$

- **Évaluation du classifieur** :

$$
h(x) = \sum_{t \in M} \alpha^t r^t K(x^t, x) + w_0
$$

- **Noyaux usuels** :
  - Linéaire :

$$
K(x, y) = x^T y
$$

  - Polynomial d’ordre \(q\) :

$$
K(x, y) = (x^T y + 1)^q
$$

  - Gaussien (RBF) :

$$
K(x, y) = \exp\left(-\frac{\|x - y\|^2}{\sigma^2}\right)
$$

  L’espace de projection du noyau gaussien est de dimension infinie.

- **Matrice de Gram**

contient les similarités entre chaque paire de données.

Pour \(N\) données, elle contient \(N\) lignes et \(N\) colonnes. Chaque valeur \(G_{ts}\) mesure la similarité entre les données \(x^t\) et \(x^s\).

$$
G_{ts} = K(x^t, x^s)
$$

Avec un noyau linéaire, la similarité est le produit scalaire :

$$
G_{ts} = (x^t)^T x^s
$$

**Exemple :** avec trois données, la matrice contient leurs similarités par paire :

$$
G =
\begin{bmatrix}
K(x^1,x^1) & K(x^1,x^2) & K(x^1,x^3) \\
K(x^2,x^1) & K(x^2,x^2) & K(x^2,x^3) \\
K(x^3,x^1) & K(x^3,x^2) & K(x^3,x^3)
\end{bmatrix}
$$

Dans un SVM à noyau, cette matrice permet de calculer les similarités **sans créer explicitement les nouvelles caractéristiques** dans l’espace projeté.

## 5. Classes Scikit-Learn

- `svm.SVC` : Classification à noyau non linéaire par programmation quadratique.
- `svm.LinearSVC` : Version linéaire optimisée pour les grands volumes de données.
- `linear_model.SGDClassifier(loss='hinge')` : Émulation d’un SVM linéaire par descente stochastique en flux continu.
