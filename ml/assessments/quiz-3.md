# Quiz d’étude — Perceptron multicouche 


## Question 1 — Vrai ou faux? (Sélectionne toutes les bonnes réponses)

Quels énoncés au sujet des perceptrons multicouches (PMC) sont vrais?

- [ ] **A.** Le nombre de neurones dans un PMC n’est pas lié à la complexité du modèle de traitement.
- [x] **B.** Il faut au moins deux couches de neurones dans un PMC pour classer sans erreur des données non linéairement séparables.
- [ ] **C.** Les mini-lots sont nécessaires pour entraîner un PMC avec de très petits ensembles de données.
- [ ] **D.** La règle du delta de la rétropropagation calcule les corrections des poids et des biais pour la couche de sortie du PMC.
- [x] **E.** La rétropropagation calcule les corrections à partir de la couche de sortie, puis recule d’une couche à la fois vers les entrées du réseau.
- [x] **F.** Les fonctions de transfert utilisées dans un PMC doivent être continues et dérivables.
- [x] **G.** Les neurones d’un PMC sont des discriminateurs linéaires combinés à une fonction de transfert.
- [ ] **H.** La rétropropagation est entièrement déterministe. Une exécution répétée avec la même configuration et les mêmes données produit donc toujours exactement les mêmes résultats.

## Question 2 — Associe le terme à sa définition

Écris le terme approprié à côté de chaque définition.

### Banque de termes

- Biais du neurone *
- Époque *
- Fonction de transfert *
- Mini-lot *
- Moment cinétique (*momentum*) *
- Propagation vers l’avant
- Règle de chaînage *
- Rétropropagation * 
- Taux d’apprentissage *
- Dilution du gradient *

1. Cycle complet pendant lequel l’ensemble des données d’entraînement est présenté au réseau neuronal et traité par celui-ci.  
   **Réponse :** Epoque

2. Processus qui calcule les gradients de chaque poids en propageant l’erreur de la couche de sortie vers la couche d’entrée.  
   **Réponse :** retropropagation

3. Valeur qui détermine l’ampleur du changement appliqué aux poids pendant chaque mise à jour.  
   **Réponse :** taux d'apprentissage

4. Valeur scalaire qui décale la sortie de la fonction d’activation d’un neurone.  
   **Réponse :** Biais du neurone

5. Problème des réseaux profonds où les gradients deviennent très petits, ce qui ralentit l’apprentissage des premières couches.  
   **Réponse :** Dilution du gradient

6. Sous-ensemble des données d’entraînement utilisé pour mettre à jour les poids lors d’une étape d’optimisation basée sur le gradient.  
   **Réponse :** Mini lot

7. Étape initiale pendant laquelle le réseau neuronal produit des prédictions à partir de ses poids actuels.  
   **Réponse :** Propagation vers l'avant

8. Méthode qui accélère la descente de gradient en tenant compte des mises à jour précédentes des poids.  
   **Réponse :** Momentum

9. Règle de différentiation qui permet de décomposer le calcul des gradients dans un réseau neuronal.  
   **Réponse :** règle de chaînage

10. Transformation non linéaire appliquée au signal d’entrée d’un neurone pour déterminer son activation.  
    **Réponse :** Fonction de transfert


## Question 3 — Développements importants des réseaux neuronaux profonds (10 points)

**Consigne :** Sélectionne les éléments qui ont contribué à l’avènement des réseaux neuronaux profonds.

- [x] **A.** L’utilisation de la fonction d’activation ReLU (*unité linéaire rectifiée*).
- [ ] **B.** Le remplacement des réseaux profonds par des réseaux larges, qui ont moins de couches, mais plus de neurones par couche, afin d’obtenir des approximateurs universels.
- [x] **C.** L’utilisation de modèles adaptés aux données traitées et capables de bien gérer le problème de la dimensionnalité.
- [x] **D.** L’utilisation de l’abandon (*dropout*) pour désactiver aléatoirement des poids du réseau à chaque présentation des données d’entraînement.
- [ ] **E.** L’utilisation de représentations locales, par exemple basées sur le voisinage, pour classer précisément des données complexes.
- [x] **F.** L’utilisation de cartes graphiques (GPU) pour entraîner des réseaux profonds.

## Question 4 — Associe le terme à sa définition

Écris le terme approprié à côté de chaque définition.

### Banque de termes

- Apprentissage multitâche *
- Autoencodeur *
- Couches pleinement connectées *
- Liens résiduels *
- Mécanisme d’attention *
- Normalisation par lots (*batch normalization*) *
- Plongement lexical *
- Agrégation (*pooling*) *
- Dilution du gradient *
- Abandon (*dropout*) *

1. Problème des réseaux profonds où les mises à jour des poids deviennent de plus en plus petites en remontant dans le réseau, ce qui nuit à l’apprentissage des premières couches.  
   **Réponse :** Dilution du gradient

2. Architecture neuronale qui compresse l’entrée en une représentation plus petite, puis reconstruit l’entrée originale.  
   **Réponse :**  Autoencodeur

3. Processus qui attribue différents niveaux d’importance aux éléments d’une entrée afin que le modèle puisse se concentrer sur les informations pertinentes.  
   **Réponse :** Mécanisme d'attention

4. Technique qui normalise les entrées d’une couche pour garder l’activation moyenne près de zéro et l’écart-type près de un.  
   **Réponse :** Normalisation par lot

5. Opération qui regroupe l’information de zones locales d’une image. Elle sert souvent à réduire la résolution spatiale.  
   **Réponse :** Pooling

6. Approche d’apprentissage qui utilise une représentation partagée pour apprendre plusieurs tâches liées en même temps.  
   **Réponse :** Apprentissage multitaches

7. Technique qui omet aléatoirement certaines caractéristiques ou activations pendant l’entraînement afin de réduire le surapprentissage.  
   **Réponse :** Dropout

8. Connexions qui permettent à la sortie d’une couche de contourner des couches suivantes et de s’ajouter à leur sortie.  
   **Réponse :** Liens résiduels

9. Couches où la sortie de chaque neurone est connectée à chaque neurone d’entrée de la couche suivante.  
   **Réponse :** couches pleinement connectés

10. Méthode qui convertit les mots en vecteurs numériques denses représentant leurs similarités linguistiques.  
    **Réponse :** Plongement lexical
