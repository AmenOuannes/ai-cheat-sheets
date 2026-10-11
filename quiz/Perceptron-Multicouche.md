# Résumé — Perceptron multicouche

## Neurone artificiel

Un neurone calcule une somme pondérée de ses entrées, ajoute un biais, puis applique une fonction d’activation :

$$
y = f(\mathbf{w}^{\top}\mathbf{x} + w_0)
$$

Les fonctions d’activation présentées incluent la fonction linéaire, la sigmoïde et la fonction seuil.

## Perceptron multicouche

Un perceptron multicouche (PMC) relie des couches de neurones. L’information avance des entrées vers les sorties.

- Un réseau à une couche ne peut pas résoudre les problèmes non linéairement séparables.
- Les couches cachées permettent d’apprendre des frontières de décision plus complexes.
- Le problème XOR illustre les limites d’un classifieur linéaire.
- Le nombre de couches et de neurones détermine la capacité du réseau.
- Un trop grand nombre de neurones peut entraîner du surapprentissage.

## Rétropropagation

La rétropropagation ajuste les poids et les biais pour réduire l’erreur entre les sorties attendues et calculées.

1. Propager les données vers l’avant pour calculer les sorties.
2. Calculer l’erreur à la couche de sortie.
3. Propager cette erreur vers les couches cachées.
4. Mettre à jour les poids et les biais avec la descente du gradient.

Avec une activation sigmoïde, le gradient local d’un neurone de sortie est :

$$
\delta_j = e_j y_j(1-y_j)
$$

Dans une couche cachée, le gradient dépend des gradients de la couche suivante et des poids des connexions.

## Modes d’apprentissage

- **Par lots** : met à jour les poids après le traitement de toutes les données. Cette méthode est plus stable.
- **En ligne** : met à jour les poids après chaque donnée. Cette méthode est souvent plus rapide, mais plus instable.
- **Par mini-lots** : met à jour les poids après le traitement d’un groupe de données.

## Préparation et contrôle de l’apprentissage

- Normaliser les entrées, par exemple dans `[-1, 1]`.
- Appliquer aux données d’évaluation la même normalisation que celle utilisée à l’entraînement.
- Pour la classification avec une sortie sigmoïde, utiliser des cibles comme `0,05` et `0,95` pour réduire les effets de saturation.
- Initialiser les poids et les biais avec des valeurs aléatoires.
- Surveiller l’erreur de validation pour détecter le surapprentissage.
- L’arrêt précoce met fin à l’entraînement quand l’erreur de validation cesse de diminuer.
- Le momentum ajoute une partie des mises à jour précédentes pour aider la descente du gradient.

## Classification et régression

- **Classification** : `MLPClassifier` de scikit-learn utilise l’entropie croisée.
- **Régression** : `MLPRegressor` utilise l’erreur quadratique. Une sortie linéaire convient à cette tâche.
- Les fonctions d’activation possibles incluent la sigmoïde, `tanh` et `ReLU`.

## Optimisation et scikit-learn

La descente du gradient utilise les dérivées premières. Les méthodes du deuxième ordre, comme celle de Newton, utilisent aussi les dérivées secondes. Le calcul de la matrice hessienne peut être coûteux.

Les principaux paramètres de `MLPClassifier` et `MLPRegressor` sont :

- `hidden_layer_sizes` : nombre de neurones dans chaque couche cachée.
- `activation` : fonction d’activation.
- `solver` : méthode d’optimisation, par exemple `sgd`, `adam` ou `lbfgs`.
- `alpha` : régularisation L2.
- `batch_size` : taille des mini-lots.
- `learning_rate_init` : taux d’apprentissage initial.
- `max_iter` : nombre maximal d’itérations.
- `early_stopping` : arrêt basé sur les résultats de validation.
