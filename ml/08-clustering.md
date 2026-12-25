# Clustering

**À retenir :** le clustering cherche des groupes dans des données **sans étiquettes de classe**. Le cours présente trois approches : K-means, les mélanges de lois normales entraînés par EM et le clustering hiérarchique.

## 1. Clustering et quantification de vecteurs

En apprentissage supervisé, les étiquettes de classe sont connues. En clustering, on cherche plutôt des groupes à partir des observations. **Un groupe n’est pas nécessairement une classe :** une même classe peut contenir plusieurs groupes. Par exemple, un chiffre manuscrit peut être écrit de plusieurs façons.

### Quantification de vecteurs

La quantification remplace chaque vecteur $x^t$ par un vecteur de référence, ou **prototype**, choisi parmi $K$ prototypes $m_1,\ldots,m_K$.

On assigne $x^t$ au prototype le plus proche :

```math
i^*(x^t)=\arg\min_i \|x^t-m_i\|.
```

L’indicateur $b_i^t$ vaut 1 si $i=i^*(x^t)$, et 0 autrement. Les prototypes partagent ainsi l’espace en $K$ régions. Avec la distance euclidienne, ces régions forment un **diagramme de Voronoï**.

![Régions de Voronoï autour des prototypes](../assets/ml/week-13/2.png)

### Compression avec perte

Pour compresser une observation, on conserve l’**indice** de son prototype. Pour la reconstruire, on remplace cet indice par le vecteur $m_i$. La reconstruction est approximative : $\hat{x}^t=m_{i^*(x^t)}$.

Dans l’exemple du cours, une image de $640\times400$ pixels contient des couleurs codées sur 24 bits. Une palette de 256 couleurs permet de coder chaque pixel par un indice de 8 bits. Il faut aussi conserver les 256 couleurs de la palette. La taille passe d’environ 6,14 millions de bits à environ 2,05 millions de bits, soit près de **3 fois moins**. Cette compression perd de l’information si l’image contient plus de 256 couleurs.

On cherche donc des prototypes qui limitent l’erreur quadratique de reconstruction :

```math
E=\sum_{t=1}^{N}\sum_{i=1}^{K}
b_i^t\|x^t-m_i\|^2.
```

![Encodage par indice et reconstruction à partir du prototype](../assets/ml/week-13/4.png)

## 2. K-means

**K-means** cherche $K$ centres qui réduisent l’erreur quadratique de reconstruction. Deux décisions dépendent l’une de l’autre :

- Le meilleur centre pour une observation dépend de la position des centres.
- La meilleure position d’un centre dépend des observations qui lui sont assignées.

L’algorithme alterne donc entre **assignation** et **mise à jour**.

### Algorithme

1. Choisir $K$ et initialiser les centres $m_1,\ldots,m_K$.
2. Assigner chaque observation au centre le plus proche.
3. Remplacer chaque centre par la moyenne des observations qui lui sont assignées.
4. Répéter les étapes 2 et 3 jusqu’au critère d’arrêt.

Pour un groupe non vide, le nouveau centre est :

```math
m_i=
\frac{\sum_t b_i^t x^t}{\sum_t b_i^t}.
```

Cette formule vient de la minimisation de l’erreur quadratique lorsque les assignations $b_i^t$ sont fixées. Si un groupe devient vide, le dénominateur vaut zéro : l’implémentation doit alors traiter ce cas.

![Alternance entre assignation et déplacement des centres](../assets/ml/week-13/8.png)

### Initialisation et arrêt

Le cours propose plusieurs initialisations : choisir $K$ observations au hasard, placer les centres près de la moyenne globale ou utiliser la première composante principale pour répartir les centres de départ. **L’initialisation influence le résultat final.**

On peut arrêter l’algorithme après un nombre maximal d’itérations ou lorsque les centres changent de moins qu’un seuil.

### Propriétés et limites

- À chaque itération, l’erreur ne peut pas augmenter si les deux étapes sont effectuées correctement. **Cela ne garantit pas l’optimum global.**
- Le résultat dépend des centres initiaux; plusieurs essais sont donc utiles.
- Il faut fixer $K$ avant l’entraînement, sauf avec une variante qui ajoute des centres.
- Avec la distance euclidienne, les régions de décision dépendent du centre le plus proche. Des groupes de formes complexes peuvent être mal représentés.

**Application :** pour compresser les couleurs d’une image, chaque centre représente une couleur de la palette. Un plus grand $K$ conserve généralement plus de détails, mais réduit le gain de compression.

![Effet du nombre de couleurs retenues sur la reconstruction](../assets/ml/week-13/13.png)

## 3. Densité-mélange

Une **densité-mélange** décrit les données avec plusieurs composantes probabilistes :

```math
p(x)=\sum_{i=1}^{K}\pi_i p(x\mid G_i),
\qquad
\pi_i=P(G_i),\quad
\sum_{i=1}^{K}\pi_i=1.
```

Ici :

- $G_i$ désigne une composante ou un groupe.
- $\pi_i$ est sa proportion dans le mélange.
- $p(x\mid G_i)$ décrit les observations de ce groupe.

Dans un **mélange gaussien**, chaque composante suit une loi normale multivariée de moyenne $m_i$ et de covariance $S_i$. Les paramètres à apprendre sont :

```math
\Phi=\{\pi_i,m_i,S_i\}_{i=1}^{K}.
```

Contrairement à K-means, le modèle peut donner à une observation une **probabilité d’appartenance à chaque groupe**. Par la règle de Bayes :

```math
P(G_i\mid x)=
\frac{\pi_i p(x\mid G_i)}
{\sum_{j=1}^{K}\pi_j p(x\mid G_j)}.
```

Les covariances permettent aussi aux composantes de représenter des groupes de tailles, de formes et d’orientations différentes.

## 4. Variables cachées et algorithme EM

Pour chaque observation $x^t$, on définit une variable cachée $z_i^t$ : elle vaut 1 si l’observation provient du groupe $G_i$, et 0 autrement. **On observe $x^t$, mais on ne connaît pas $z_i^t$.**

Si ces associations étaient connues, la log-vraisemblance complète serait :

```math
L(\Phi\mid X,Z)=
\sum_{t=1}^{N}\sum_{i=1}^{K}
z_i^t\bigl[\log\pi_i+\log p(x^t\mid G_i,\Phi)\bigr].
```

L’algorithme **Espérance-Maximisation (EM)** remplace les associations inconnues par leurs probabilités, puis met à jour les paramètres.

### Étape E — Estimer les appartenances

Avec les paramètres actuels $\Phi^{(l)}$, calculer la **responsabilité** du groupe $i$ pour l’observation $t$ :

```math
h_i^t=P(G_i\mid x^t,\Phi^{(l)})
=
\frac{\pi_i^{(l)}p(x^t\mid G_i,\Phi^{(l)})}
{\sum_j\pi_j^{(l)}p(x^t\mid G_j,\Phi^{(l)})}.
```

Pour chaque observation, $0\leq h_i^t\leq1$ et $\sum_i h_i^t=1$. C’est une **assignation souple** : plusieurs groupes peuvent avoir une responsabilité non nulle.

### Étape M — Mettre à jour les paramètres

On cherche de nouveaux paramètres $\Phi$ qui maximisent l’espérance de la log-vraisemblance complète :

```math
Q(\Phi\mid\Phi^{(l)})=
\sum_{t=1}^{N}\sum_{i=1}^{K}
h_i^t\bigl[\log\pi_i+\log p(x^t\mid G_i,\Phi)\bigr].
```

Les responsabilités $h_i^t$ restent **fixes pendant cette étape**. On obtient ensuite $\Phi^{(l+1)}$, puis on recommence à l’étape E.

**Différence essentielle :** K-means affecte chaque observation à **un seul groupe**; EM calcule des appartenances **probabilistes**.

## 5. EM pour un mélange de lois normales

Pour le groupe $i$, on définit son effectif pondéré :

```math
N_i=\sum_{t=1}^{N}h_i^t.
```

L’étape M met à jour ses paramètres :

```math
\pi_i=\frac{N_i}{N},
```

```math
m_i=\frac{\sum_t h_i^t x^t}{N_i},
```

```math
S_i=
\frac{\sum_t h_i^t(x^t-m_i)(x^t-m_i)^\top}{N_i}.
```

**Lecture des formules :**

- $\pi_i$ est la proportion estimée du groupe.
- $m_i$ est une moyenne pondérée par les responsabilités.
- $S_i$ mesure la dispersion pondérée autour de cette moyenne.

À l’étape E, la densité normale de chaque composante sert à recalculer les $h_i^t$. Les deux étapes se répètent jusqu’à l’arrêt.

![Ajustement progressif de deux composantes gaussiennes](../assets/ml/week-13/26.png)

### Initialisation et choix des covariances

On peut initialiser EM avec K-means : utiliser ses centres comme moyennes, ses groupes pour estimer les covariances et leurs tailles pour estimer les $\pi_i$.

En grande dimension, une covariance complète par groupe demande beaucoup de paramètres. Le cours présente trois simplifications :

| Forme | Effet |
|---|---|
| Covariance complète partagée | Tous les groupes utilisent la même matrice |
| Covariance diagonale | Chaque groupe a ses propres variances, sans covariances entre variables |
| Covariance isotrope $\sigma_i^2 I$ | Chaque groupe a la même variance dans toutes les directions |

**Lien avec K-means :** avec des poids égaux et des covariances isotropes identiques, le groupe le plus probable est celui dont le centre est le plus proche. K-means utilise ensuite une assignation **dure**, alors que le mélange gaussien conserve les probabilités d’appartenance. C’est en ce sens que le cours relie K-means à EM.

![Exemple de frontières obtenues avec trois groupes gaussiens](../assets/ml/week-13/29.png)

## 6. Clustering hiérarchique

Le clustering hiérarchique organise les observations à plusieurs niveaux de regroupement.

### Approche agglomérative

1. Partir de $N$ groupes : un groupe par observation.
2. Fusionner les deux groupes les plus proches.
3. Répéter jusqu’à obtenir un seul groupe, ou jusqu’au nombre de groupes voulu.

### Approche divisive

1. Partir d’un groupe contenant toutes les observations.
2. Diviser un groupe en deux.
3. Répéter jusqu’au niveau de détail voulu.

Le résultat peut être représenté par un **dendrogramme**. On choisit le nombre de groupes en coupant cet arbre à un niveau donné.

![Observations et dendrogramme correspondant](../assets/ml/week-13/33.png)

### Mesurer la distance entre deux groupes

Pour deux groupes $G_i$ et $G_j$, le cours présente :

- **Lien simple :** distance minimale entre une observation de chaque groupe.
  ```math
  d_{\text{simple}}(G_i,G_j)
  =\min_{x\in G_i,\,y\in G_j}D(x,y).
  ```
- **Lien complet :** distance maximale entre une observation de chaque groupe.
  ```math
  d_{\text{complet}}(G_i,G_j)
  =\max_{x\in G_i,\,y\in G_j}D(x,y).
  ```

Le lien simple peut réunir des groupes par une suite de points proches. Le lien complet favorise des groupes dont les points restent tous relativement proches. Le critère **Ward**, présenté dans la partie scikit-learn, cherche plutôt à limiter l’augmentation de la variance après chaque fusion.

## 7. Utilisations et choix de $K$

Le clustering sert à explorer la structure des données, regrouper des observations similaires, créer des prototypes et préparer des variables pour un autre modèle. Des experts peuvent ensuite donner un sens aux groupes. **Un groupe découvert ne reçoit pas automatiquement une étiquette de classe.**

Le nombre de groupes $K$ est un choix important :

- Une application peut l’imposer, comme une palette de 256 couleurs.
- Une visualisation en deux dimensions, notamment après une ACP, peut aider à explorer les groupes possibles.
- Une méthode incrémentale peut ajouter des centres selon un critère.
- Des experts peuvent examiner les observations et les prototypes de chaque groupe.

La visualisation aide à explorer les données; elle ne prouve pas à elle seule que le nombre de groupes choisi est le bon.