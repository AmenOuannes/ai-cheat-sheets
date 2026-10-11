# Résumé de Révision - Apprentissage Automatique et Décision Bayésienne

## 1. Théorie de la Décision Bayésienne

$$P(C_k \mid x) = \frac{P(x \mid C_k) P(C_k)}{P(x)}$$

### Probabilité a priori (Prior probability)
- Notation : $$P(C_k)$$
- Définition : Probabilité initiale attribuée à chaque classe avant l'observation des données. C'est la fréquence statistique de base de la classe.

### Vraisemblance de classe (Class likelihood)
- Notation : $$P(x \mid C_k)$$
- Définition : Fonction de densité de probabilité spécifique à la classe. Elle modélise la plausibilité d'observer une instance particulière $$x$$ étant donné une classe spécifique $$C_k$$.

### Évidence (Evidence)
- Notation : $$P(x) = \sum_{j=1}^K P(x \mid C_j) P(C_j)$$
- Définition : Vraisemblance d'observer une donnée peu importe sa classe. Elle sert de facteur de normalisation dans la règle de Bayes pour garantir que la somme des probabilités a posteriori est égale à 1.

### Probabilité a posteriori (Posterior probability)
- Notation : $$P(C_k \mid x)$$
- Définition : Résultat direct de l'application de la formule de Bayes dans un contexte de classement. Elle représente la probabilité finale que la donnée appartienne à la classe $$C_k$$ après observation de $$x$$.

### Option de rejet (Reject option)
- Règle : Rejeter si $$\max_k P(C_k \mid x) < \theta$$
- Définition : Mécanisme basé sur un seuil de confiance pour éviter d'assigner des points de données à une classe lorsque leurs probabilités a posteriori sont insuffisantes. Améliore la fiabilité du classement.

### Fonction de perte (Loss function)
- Notation : $$\lambda(\alpha_i \mid C_k)$$
- Définition : Mesure mathématique du coût numérique encouru lorsqu'une décision de classement incorrecte est prise (décision $$\alpha_i$$ quand la vraie classe est $$C_k$$).

### Risque espéré (Expected risk)
- Notation : $$R(\alpha_i \mid x) = \sum_{k=1}^K \lambda(\alpha_i \mid C_k) P(C_k \mid x)$$
- Définition : Coût moyen ou pénalité associée aux erreurs de classement conditionnellement à $$x$$. La décision optimale minimise cette valeur.

### Région de décision (Decision region)
- Notation : $$\mathcal{R}_k = \{ x \mid R(\alpha_k \mid x) \le R(\alpha_j \mid x), \forall j \neq k \}$$
- Définition : Zones de l'espace des caractéristiques où une étiquette de classe spécifique est attribuée, définissant les frontières de décision.

### Taux d'erreur bayésien optimal (Bayes error rate)
- Définition : Taux d'erreur théorique minimal incompressible obtenu lorsque les vraies densités de probabilité de classe sont parfaitement connues. Impossible d'obtenir une meilleure généralisation.

---

## 2. Méthodes Non Paramétriques (k-PPV et KDE)

### Méthodes non paramétriques
- Définition : Méthodes qui ne posent pas d'hypothèses rigides sur la forme de la distribution sous-jacente des données (contrairement aux lois normales). Le nombre de paramètres dépend de la taille des données.

### k-Plus Proches Voisins (k-PPV / k-NN)
- Composantes fondamentales :
  1. Le nombre de voisins $$k$$.
  2. La mesure de distance (ex. euclidienne, Manhattan, Minkowski).
  3. L'ensemble des données de référence (jeu d'entraînement).
- Réduction du jeu de référence :
  - Condensation de Hart : Conserve uniquement les prototypes proches des frontières pour réduire la mémoire tout en préservant le classement.
  - Édition de Wilson : Nettoie le bruit en supprimant les points d'entraînement mal classés par leurs voisins pour lisser la frontière.

### Distance de Minkowski
- Remarque examen : La distance de Minkowski n'accorde PAS automatiquement la même importance à toutes les dimensions. Elle est très sensible à l'échelle des variables sans normalisation préalable.

### Estimation de densité par noyau (KDE)
- Comparaison avec l'histogramme :
  - Histogramme : Discontinu, forme dépend de la largeur des compartiments et de leur point de départ.
  - KDE : Fournit une estimation continue et souple via la superposition de noyaux.
- Noyau d'Epanechnikov : A un support compact (fini), contrairement au noyau gaussien dont le support est infini.
- Classement par KDE : On peut classer des données en estimant $$P(x \mid C_k)$$ par KDE pour chaque classe, puis en comparant les fonctions discriminantes.
- Largeur de fenêtre $$h$$ (Bandwidth) et compromis biais-variance :
  - Fenêtre $$h$$ petite : Densité très accidentée, sur-apprentissage (variance élevée).
  - Fenêtre $$h$$ grande : Densité trop étalée et lissée, sous-apprentissage (biais élevé).

---

## 3. Régularisation et Complexité des Modèles

### Définition et objectif
- Rôle : Réduire la variance du modèle (combattre le sur-apprentissage) en contraignant la liberté d'apprentissage.
- Mécanisme : Ajout d'un terme de pénalité à la fonction de coût pour décourager les grandes valeurs de paramètres.
- Impact sur le compromis : Une augmentation de la régularisation réduit la variance, mais augmente le biais.

### Facteurs de régularisation
- Régression polynomiale : Le degré du polynôme contrôle directement la complexité. Réduire le degré est une forme de régularisation.
- Taille des données : La régularisation est particulièrement essentielle sur les petits jeux de données pour éviter qu'un modèle sur-apprenne le faible nombre d'exemples.

### Matrice de covariance dans les modèles gaussiens
- Matrice diagonale (Naïve Bayes) : $$D$$ paramètres de variance. Suppose les variables indépendantes. Biais plus élevé, risque d'overfitting très faible.
- Matrice complète (QDA) : $$\frac{D(D+1)}{2}$$ paramètres. Capture les corrélations complexes. Variance plus élevée, risque accru d'overfitting.
- Covariance mutualisée (Pooled covariance) : Partager une même matrice de covariance entre toutes les classes simplifie le modèle et le rend plus robuste avec peu de données.
