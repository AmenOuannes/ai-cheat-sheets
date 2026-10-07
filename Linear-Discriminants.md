# Discriminants linéaires — Semaine 5

## 1. Définitions fondamentales

### Discriminant linéaire
Fonction qui calcule un **score** à partir des caractéristiques d’une donnée.

Le score est une **somme pondérée des caractéristiques, plus un biais**.

$$
h(x) = w^T x + w_0
$$

| Symbole | Définition |
|---|---|
| x | Vecteur des caractéristiques d’une donnée |
| w | Vecteur des poids associés aux caractéristiques |
| w₀ | Biais : déplace la frontière de décision |
| h(x) | Score utilisé pour décider de la classe |

### Hyperplan séparateur
Frontière où le score est nul.

$$
h(x) = 0
$$

- En 2 dimensions : une droite.
- En 3 dimensions : un plan.
- Au-delà : un hyperplan.

### Rôle des poids et du biais
- **w** est perpendiculaire à l’hyperplan. Il détermine son **orientation**.
- **w₀** détermine sa **position**, lorsque les poids sont fixés.

### Règle de décision binaire
Le classement dépend du **signe du score**, pas de sa valeur absolue.

$$
h(x) \geq 0 \Rightarrow C_1
$$

$$
h(x) < 0 \Rightarrow C_2
$$

### Distance à l’hyperplan
La distance est toujours positive ou nulle.

$$
d(x) = \frac{|h(x)|}{\|w\|}
$$

Distance entre l’origine et l’hyperplan :

$$
d(0) = \frac{|w_0|}{\|w\|}
$$

Si le vecteur des poids est unitaire :

$$
d(0) = |w_0|
$$

**Piège :** la distance géométrique est la valeur absolue du biais, pas nécessairement le biais lui-même.

---

## 2. Modèles discriminatifs et modèles génératifs

### Modèle discriminatif
Apprend directement :
- une règle de décision;
- ou la probabilité d’une classe sachant les caractéristiques.

Il n’a pas besoin de modéliser la distribution des données dans chaque classe.

**Exemples :** perceptron, régression logistique, SVM.

### Modèle génératif
Modélise la distribution des caractéristiques dans chaque classe et les probabilités des classes.

Il utilise ensuite ces distributions pour effectuer le classement.

$$
P(x \mid C_i)
$$

$$
P(C_i)
$$

**Exemple :** analyse discriminante linéaire, ou LDA.

### Covariance
Décrit comment deux caractéristiques varient ensemble.

La **matrice de covariance** contient :
- sur la diagonale : la variance de chaque caractéristique;
- ailleurs : les covariances entre les caractéristiques.

### Covariance partagée
Toutes les classes utilisent **la même matrice de covariance**.

Pour des classes gaussiennes :
- les groupes ont la même forme, la même taille et la même orientation;
- leurs centres peuvent être différents;
- les frontières de décision sont linéaires.

**Piège :** covariance partagée ne signifie pas séparation parfaite. Les groupes peuvent se chevaucher.

---

## 3. Perceptron

### Définition
Classifieur linéaire qui ajuste ses poids à partir des **données mal classées**.

### Décision
Il utilise le **signe du discriminant**.

Il n’utilise pas la valeur absolue du score pour choisir la classe.

### Critère d’erreur
Il additionne les contributions des points mal classés.

Ce n’est ni leur simple nombre, ni la somme de leurs coordonnées.

Avec Y comme ensemble des points mal classés :

$$
E = -\sum_{t \in Y} r^t(w^T x^t + w_0)
$$

### Mise à jour
Pour un exemple mal classé :

$$
w \leftarrow w + \eta r^t x^t
$$

$$
w_0 \leftarrow w_0 + \eta r^t
$$

Le taux d’apprentissage contrôle la taille de la modification.

### Convergence
- Données linéairement séparables : convergence du perceptron classique.
- Données non séparables : aucune séparation parfaite possible; les mises à jour peuvent continuer indéfiniment.
- Un taux fixe strictement positif peut convenir. Il ne doit pas nécessairement être « suffisamment faible ».

**Mot-clé du quiz :** mise à jour sur les erreurs de classement.

---

## 4. Méthode des moindres carrés

### Définition
Ajuste le modèle en minimisant la **somme des carrés des différences entre les valeurs observées et prédites**.

$$
E = \frac{1}{2}\sum_{t=1}^{N}(r^t-h(x^t))^2
$$

### Pourquoi les valeurs aberrantes posent problème
Une grande erreur devient beaucoup plus importante lorsqu’elle est élevée au carré.

Un point éloigné peut donc modifier fortement l’ajustement, même s’il est déjà du bon côté de la frontière.

### Méthode et perte : distinction
- **Moindres carrés** : méthode d’ajustement.
- **MSE** : erreur quadratique moyenne, une fonction de perte.

$$
\operatorname{MSE} = \frac{1}{N}\sum_{t=1}^{N}(r^t-h(x^t))^2
$$

**Mot-clé du quiz :** carrés des erreurs et sensibilité aux valeurs aberrantes.

---

## 5. Régression logistique

### Définition
Modèle discriminatif qui estime directement une **probabilité d’appartenance à une classe**.

Malgré son nom, elle sert notamment au **classement**.

### Sigmoïde
Transforme un score réel en une valeur entre 0 et 1.

$$
\sigma(a) = \frac{1}{1+\exp(-a)}
$$

$$
P(C_1 \mid x) = \sigma(w^T x+w_0)
$$

### Apprentissage
Minimise généralement l’**entropie croisée**, ce qui correspond à maximiser la vraisemblance des étiquettes observées.

### Hypothèses et limites
- N’exige pas que les caractéristiques suivent une distribution normale.
- Ne cherche pas principalement à estimer une matrice de covariance.
- Peut apprendre sur des données non linéairement séparables.
- Sans transformation des caractéristiques, sa frontière au seuil de 0,5 est linéaire.
- Ne garantit pas une classification parfaite.

### Dérivée de la sigmoïde
Utile pour calculer le gradient.

$$
\sigma'(a) = \sigma(a)(1-\sigma(a))
$$

**Mot-clé du quiz :** sigmoïde et probabilité de classe.

---

## 6. Régularisation

### Définition
Ajoute une pénalité à l’objectif pour limiter la complexité du modèle.

Elle aide à réduire le **surapprentissage** : trop bien suivre les données d’entraînement et mal généraliser.

### Ridge : pénalité L2
Pénalise la somme des carrés des poids.

$$
\lambda \sum_{i=1}^{D}w_i^2
$$

**Effet :** réduit les poids, sans généralement les rendre exactement nuls.

### LASSO : pénalité L1
Pénalise la somme des valeurs absolues des poids.

$$
\lambda \sum_{i=1}^{D}|w_i|
$$

**Effet :** peut rendre certains poids exactement nuls.

Un poids nul signifie que la caractéristique correspondante ne contribue plus à la prédiction.

**Mot-clé du quiz :** sélection de caractéristiques et parcimonie.

### Force de la régularisation
- Grand λ : pénalité plus forte.
- Petit λ : pénalité plus faible.

### Mise à l’échelle
La standardisation est généralement recommandée avant une pénalisation L1 ou L2.

Elle évite que les unités de mesure rendent la pénalisation déséquilibrée entre les caractéristiques.

**Piège :** c’est une recommandation importante, pas une obligation mathématique universelle.

---

## 7. Descente du gradient stochastique — SGD

### Définition
Méthode d’optimisation qui met à jour les paramètres à partir d’un exemple à la fois.

Les variantes par petits lots utilisent quelques exemples à chaque mise à jour.

### Pourquoi l’utiliser
- Convient aux très grands ensembles de données.
- Permet l’apprentissage progressif sur un flux de données.
- Peut traiter les données en une seule passe.
- Plusieurs passes peuvent toutefois améliorer l’apprentissage.

### Taux d’apprentissage
Contrôle la taille des mises à jour.

Il peut être constant ou décroissant. Exemple de décroissance :

$$
\eta_l = \frac{1}{l}
$$

**Piège :** cette formule est un choix possible, pas la définition de SGD.

**Mot-clé du quiz :** grands volumes, mises à jour successives, traitement en flux.

---

## 8. Classement multiclasse

### Un contre tous — One-vs-Rest
Entraîne **un classifieur par classe**.

Chaque classifieur oppose :
- sa classe;
- toutes les autres classes réunies.

Pour K classes, on entraîne K classifieurs.

On choisit généralement le score le plus élevé.

$$
\hat{c} = \arg\max_i h_i(x)
$$

### Un contre un — One-vs-One
Entraîne **un classifieur pour chaque paire de classes**.

Nombre de classifieurs :

$$
\frac{K(K-1)}{2}
$$

La décision se fait généralement par vote.

---

## 9. Fonctions de base

### Définition
Une fonction de base transforme les caractéristiques d’une donnée.

$$
x \mapsto \phi(x)
$$

### Objectif
Permettre à un modèle linéaire dans le nouvel espace de représenter une frontière non linéaire dans l’espace initial.

$$
h(x) = w^T\phi(x)+w_0
$$

### À retenir
- La transformation peut être non linéaire.
- Le modèle reste linéaire par rapport aux poids.
- Une transformation adaptée peut rendre les données séparables.
- Elle ne garantit pas automatiquement la séparabilité.

**Exemple :** ajouter une caractéristique construite à partir des caractéristiques initiales pour traiter un problème XOR.

---

## 10. Classes Scikit-Learn

| Classe | Rôle |
|---|---|
| `LinearDiscriminantAnalysis` | Modèle génératif gaussien avec covariance partagée |
| `LogisticRegression` | Classement probabiliste par régression logistique |
| `SGDClassifier` | Classifieur linéaire entraîné par SGD |
| `RidgeClassifier` | Classement par moindres carrés régularisés en L2 |
| `Lasso` | Régression avec pénalité L1, pas un classifieur directement |

**Attention :** la régularisation L1 peut aussi être utilisée dans certains classifieurs. La classe `Lasso` de Scikit-Learn reste toutefois un modèle de régression.
