# Méthodes à noyau et SVM — Semaine 6

## 1. Définitions fondamentales

### SVM
Classifieur qui cherche une frontière de décision avec une **grande marge**.

### Hyperplan séparateur
Frontière définie par un score nul.

$$
h(x) = w^T x+w_0
$$

$$
h(x) = 0
$$

### Marge
Zone située entre les deux hyperplans de support.

Avec la convention utilisée ici, sa largeur totale est :

$$
\rho = \frac{2}{\|w\|}
$$

La distance entre l’hyperplan central et chaque hyperplan de support est :

$$
\frac{1}{\|w\|}
$$

### Marge maximale
Maximiser la marge revient à minimiser la norme des poids, sous les contraintes du SVM.

Objectif usuel :

$$
\min_{w,w_0}\frac{1}{2}\|w\|^2
$$

**Piège :** minimiser les poids sans contraintes ne suffit pas à apprendre un séparateur.

---

## 2. Dictionnaire des variables

### Géométrie et données

| Symbole | Définition |
|---|---|
| xᵗ | Exemple d’entraînement numéro t |
| rᵗ | Étiquette de cet exemple : −1 ou +1 |
| w | Vecteur perpendiculaire à l’hyperplan; détermine son orientation |
| w₀ | Biais; déplace l’hyperplan |
| N | Nombre d’exemples d’entraînement |

### Optimisation

| Symbole | Définition |
|---|---|
| C | Pénalité appliquée aux violations de marge |
| ξᵗ | Variable d’écart : mesure la violation de marge d’un exemple |
| αᵗ | Multiplicateur de Lagrange associé à un exemple |
| L(x, λ) | Lagrangien : combine l’objectif et les contraintes |
| M | Ensemble des indices des vecteurs de support |

Dans la notation générale du lagrangien, x désigne les variables à optimiser. Ce n’est pas nécessairement un exemple d’entraînement.

### Noyaux

| Symbole | Définition |
|---|---|
| Φ(x) ou φ(x) | Transformation d’une donnée vers un espace de caractéristiques |
| K(x, y) | Noyau : produit scalaire dans cet espace, calculé implicitement |
| G | Matrice de Gram : valeurs du noyau pour toutes les paires de données |

**Distinction essentielle :**
- Φ transforme une donnée.
- K compare deux données sans devoir calculer explicitement leur transformation.
- G rassemble ces comparaisons dans une matrice.

---

## 3. SVM à marge stricte

### Définition
SVM qui n’autorise **aucune violation de marge**.

Chaque exemple doit être correctement classé et situé sur la limite de marge ou au-delà.

$$
r^t(w^T x^t+w_0) \geq 1
$$

### Condition de faisabilité
Les données doivent être **linéairement séparables dans l’espace utilisé**.

Si elles ne le sont pas, les contraintes du SVM linéaire à marge stricte n’ont aucune solution.

### Vecteurs de support
Exemples dont le multiplicateur est strictement positif.

$$
\alpha^t > 0
$$

Dans le SVM à marge stricte, ils se trouvent sur les hyperplans de support.

$$
r^t(w^T x^t+w_0) = 1
$$

Ces exemples contribuent directement à la définition du séparateur.

### Biais
On peut calculer le biais à partir des vecteurs de support, puis faire la moyenne.

$$
w_0 = \frac{1}{|M|}\sum_{t \in M}(r^t-w^T x^t)
$$

---

## 4. Formulations primale et duale

### Formulation primale
Optimise directement les paramètres de l’hyperplan :
- les poids;
- le biais;
- les variables d’écart, si la marge est douce.

### Lagrangien
Fonction qui combine :
- l’objectif à optimiser;
- les contraintes;
- leurs multiplicateurs de Lagrange.

Pour le SVM à marge stricte :

$$
L_p = \frac{1}{2}\|w\|^2-\sum_{t=1}^{N}\alpha^t[r^t(w^T x^t+w_0)-1]
$$

### Formulation duale
Réécrit le problème en utilisant les multiplicateurs comme variables d’optimisation.

Il y a **un multiplicateur par exemple d’entraînement**.

$$
w = \sum_{t=1}^{N}\alpha^t r^t x^t
$$

### Objectif dual
À maximiser :

$$
L_d = \sum_{t=1}^{N}\alpha^t-\frac{1}{2}\sum_{t=1}^{N}\sum_{s=1}^{N}\alpha^t\alpha^s r^t r^s(x^t)^T x^s
$$

Contraintes de la marge stricte :

$$
\alpha^t \geq 0
$$

$$
\sum_{t=1}^{N}\alpha^t r^t = 0
$$

### Intérêt du dual
- Fait apparaître les produits scalaires entre les exemples.
- Permet de les remplacer par un noyau.
- Rend possible un calcul implicite dans un espace de grande dimension.

**Piège :** passer au dual ne garantit pas une convergence plus rapide, surtout lorsque N est grand.

---

## 5. Complexité du dual

### Nombre de variables
Le dual contient N multiplicateurs, même si l’espace de caractéristiques est de très grande dimension.

### Matrice de Gram complète
Elle contient :

$$
N^2
$$

valeurs. Son stockage complet demande :

$$
O(N^2)
$$

### Temps d’apprentissage
Un coût de type cubique est souvent donné pour une résolution dense générique :

$$
O(N^3)
$$

Le coût réel dépend du solveur, des données et du calcul du noyau.

**Piège :** la dimension d’entrée peut encore influencer le coût de calcul du noyau. Le coût total n’en est donc pas toujours indépendant.

---

## 6. SVM à marge douce

### Définition
SVM qui autorise des **violations de marge**, avec une pénalité.

Il peut ainsi apprendre lorsque les données ne sont pas parfaitement séparables.

### Variable d’écart
Chaque exemple possède sa propre variable d’écart.

$$
\xi^t \geq 0
$$

$$
r^t(w^T x^t+w_0) \geq 1-\xi^t
$$

### Interprétation des écarts à l’optimum

| Valeur | Position de la donnée |
|---|---|
| ξᵗ = 0 | Bien classée, sur la limite de marge ou au-delà |
| 0 < ξᵗ < 1 | Bien classée, mais à l’intérieur de la marge |
| ξᵗ = 1 | Sur la frontière de décision |
| ξᵗ > 1 | Du mauvais côté de la frontière |

**Piège :** une donnée dans la marge n’est pas nécessairement mal classée.

### Objectif
Combine une grande marge et une pénalité pour les violations.

$$
\min_{w,w_0,\xi}\frac{1}{2}\|w\|^2+C\sum_{t=1}^{N}\xi^t
$$

---

## 7. Rôle de C et des multiplicateurs

### Paramètre C
Détermine le coût des violations de marge.

| Valeur | Effet |
|---|---|
| Grand C | Violations fortement pénalisées; priorité à l’ajustement des données |
| Petit C | Violations davantage tolérées; priorité plus forte à une grande marge |

Un grand C peut augmenter le risque de surapprentissage.
Un petit C peut augmenter le risque de sous-apprentissage.

**Piège :** C contrôle une pénalité. Il ne représente pas le nombre d’erreurs autorisées.

### Contraintes du dual à marge douce

$$
0 \leq \alpha^t \leq C
$$

### Interprétation des multiplicateurs

| Valeur | Interprétation |
|---|---|
| αᵗ = 0 | Exemple qui ne contribue pas directement à la somme de prédiction |
| 0 < αᵗ < C | Vecteur de support situé sur la limite de marge |
| αᵗ = C | Vecteur de support pouvant violer la marge |

### Calcul du biais
À marge douce, la formule fondée sur l’égalité de marge utilise les vecteurs de support qui vérifient :

$$
0 < \alpha^t < C
$$

Il ne faut pas moyenner aveuglément sur tous les vecteurs de support.

---

## 8. Perte hinge

### Définition
Perte qui pénalise les exemples mal classés **et** ceux qui sont bien classés mais trop proches de la frontière.

Avec y comme score du discriminant :

$$
L(y,r) = \max(0,1-ry)
$$

### Interprétation
- Score signé d’au moins 1 : perte nulle.
- Score signé inférieur à 1 : perte positive.
- Une donnée bien classée peut donc avoir une perte positive.

### Lien avec SGD
Un SVM linéaire peut être entraîné avec :
- une perte hinge;
- une régularisation L2;
- une méthode de sous-gradient, notamment stochastique.

**Piège :** la perte hinge seule ne représente pas tout l’objectif du SVM.

---

## 9. Astuce du noyau

### Transformation Φ
Construit une représentation différente de la donnée.

Cette représentation peut être de dimension très élevée, voire infinie.

### Noyau K
Calcule le produit scalaire entre deux données dans cet espace.

$$
K(x,y) = \phi(x)^T\phi(y)
$$

### Avantage principal
Évite de construire explicitement les vecteurs transformés.

Le SVM est :
- linéaire dans l’espace transformé;
- potentiellement non linéaire dans l’espace initial.

### Prédiction
Seuls les exemples avec un multiplicateur non nul contribuent à la somme.

$$
h(x) = \sum_{t \in M}\alpha^t r^t K(x^t,x)+w_0
$$

La classe dépend ensuite du signe de ce score.

**Indice du quiz :** « sans travailler directement dans l’espace de grande dimension » désigne le noyau K, pas la transformation Φ.

---

## 10. Noyaux usuels

### Noyau linéaire
Produit scalaire dans l’espace initial.

$$
K(x,y) = x^T y
$$

### Noyau polynomial
Représente notamment des interactions entre caractéristiques jusqu’au degré choisi.

Pour un entier positif q :

$$
K(x,y) = (x^T y+1)^q
$$

### Noyau gaussien — RBF
Compare les données à partir de leur distance.

Des données proches ont une valeur de noyau élevée.

$$
K(x,y) = \exp\left(-\frac{\|x-y\|^2}{\sigma^2}\right)
$$

Il correspond à un espace de caractéristiques de dimension infinie.

### Rôle de σ
- Petit σ : influence très locale; frontière potentiellement plus complexe.
- Grand σ : influence plus étendue; frontière généralement plus lisse.

La convention du facteur dans l’exponentielle peut varier selon le cours ou l’outil.

### Réglage de C et σ
Leurs effets interagissent.

Il faut tester des **combinaisons de valeurs**, généralement par validation croisée.

**Piège :** on ne doit pas supposer que leurs effets sont indépendants.

---

## 11. Matrice de Gram

### Définition
Matrice qui contient les valeurs du noyau pour **toutes les paires de données d’entraînement**.

$$
G_{ts} = K(x^t,x^s)
$$

### Dimensions
Pour N données :

$$
G \in \mathbb{R}^{N \times N}
$$

### Lecture
- Une ligne correspond à une donnée.
- Une colonne correspond à une donnée.
- Une case compare la donnée de la ligne à celle de la colonne.
- La diagonale compare chaque donnée avec elle-même.

### Exemple avec trois données

$$
G =
\begin{bmatrix}
K(x^1,x^1) & K(x^1,x^2) & K(x^1,x^3) \\
K(x^2,x^1) & K(x^2,x^2) & K(x^2,x^3) \\
K(x^3,x^1) & K(x^3,x^2) & K(x^3,x^3)
\end{bmatrix}
$$

### Propriétés
Pour un noyau valide de produit scalaire, la matrice est :
- carrée;
- symétrique;
- semi-définie positive.

« Semi-définie positive » signifie :

$$
a^TGa \geq 0 \quad \text{pour tout vecteur } a
$$

### Cas du noyau linéaire

$$
G_{ts} = (x^t)^T x^s
$$

**Distinction à mémoriser :**
- K : fonction qui compare deux données.
- G : matrice qui rassemble toutes ces comparaisons.

---

## 12. Classes Scikit-Learn

| Classe | Rôle |
|---|---|
| `svm.SVC` | SVM avec noyau linéaire ou non linéaire |
| `svm.LinearSVC` | SVM linéaire adapté aux grands volumes |
| `linear_model.SGDClassifier(loss='hinge')` | Classifieur de type SVM linéaire entraîné par SGD |

**Attention :** ces classes n’utilisent pas nécessairement la même perte par défaut, le même solveur ou les mêmes conventions de régularisation.
