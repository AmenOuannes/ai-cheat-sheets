# Apprentissage automatique — Formules essentielles et rôle des variables

En **apprentissage supervisé**, chaque exemple contient une entrée et une réponse connue :

Entrée : $x^t$  
Réponse connue : $r^t$  
Exemple numéro : $t$  
Nombre d’exemples : $N$  
Modèle : $h$  
Paramètres du modèle : $\theta$  
Prédiction : $\hat r^t$

Le modèle utilise l’entrée pour produire une prédiction :

$$
\qquad \hat r^t=h(x^t\mid\theta)
$$

En **classification**, la réponse est une classe. Pour deux classes, elle peut valoir $0$ ou $1$. La perte 0–1 vaut $1$ si la prédiction est fausse et $0$ si elle est juste.

Perte d’un exemple : $L$  
Erreur moyenne : $E(h)$  
Vraie réponse : $r^t$  
Prédiction : $\hat r^t$  
Nombre d’exemples : $N$

$$
\qquad E(h)=\frac{1}{N}\sum_{t=1}^{N}L(\hat r^t,r^t)
$$

Avec la perte 0–1, $E(h)$ donne la proportion d’exemples mal classés. Le facteur $1/N$ permet de comparer des jeux de tailles différentes.

En **régression**, la réponse est un nombre, comme un prix. On mesure souvent l’erreur avec son carré.

Vraie valeur : $r^t$  
Prédiction : $h(x^t)$  
Erreur moyenne quadratique : $E(h)$

$$
\qquad E(h)=\frac{1}{N}\sum_{t=1}^{N}\left(r^t-h(x^t)\right)^2
$$

Le carré empêche les erreurs positives et négatives de s’annuler. Il donne aussi plus de poids aux grandes erreurs.

Pour une droite, le modèle utilise une pente et une valeur de départ.

Pente : $w_1$  
Valeur de départ : $w_0$  
Entrée : $x$  
Prédiction : $h(x)$

$$
\qquad h(x)=w_1x+w_0
$$

$w_1$ règle l’effet de $x$ sur la prédiction. $w_0$ déplace la droite. L’entraînement cherche les valeurs de $w_1$ et $w_0$ qui réduisent $E(h)$.

Une faible erreur sur les exemples connus ne suffit pas : le modèle doit aussi prédire correctement sur de **nouvelles données**. La régularisation limite les modèles trop complexes.

Coût total : $J(h)$  
Erreur du modèle : $E(h)$  
Complexité du modèle : $C(h)$  
Importance de la complexité : $\lambda$

$$
\qquad J(h)=E(h)+\lambda C(h)
$$

$\lambda$ règle l’importance de la complexité. Plus il est grand, plus le modèle est poussé vers une solution simple.

On **entraîne** le modèle sur un premier jeu de données, on **choisit** le modèle avec un jeu de validation, puis on **mesure sa performance finale** sur un jeu de test. Garder le test à part permet de mieux estimer la performance sur des données non vues.
