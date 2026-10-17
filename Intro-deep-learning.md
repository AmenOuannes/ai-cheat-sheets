# Apprentissage profond — résumé scientifique

## 1. Apprentissage de représentations

L’apprentissage profond apprend des **représentations utiles** à partir de données brutes, comme les images, l’audio et le texte. Il réduit le besoin de concevoir les caractéristiques à la main, mais demande souvent beaucoup de données et de calcul.

Un réseau profond compose des caractéristiques simples pour former des caractéristiques complexes. Dans une **représentation distribuée**, un concept est décrit par une combinaison de caractéristiques plutôt que par un seul neurone.

- **Largeur :** nombre de neurones dans une couche.
- **Profondeur :** nombre de transformations successives.

La profondeur permet d’exprimer efficacement des fonctions complexes, si le réseau peut être entraîné correctement.

## 2. Autoencodeurs

Un **autoencodeur** apprend à reconstruire son entrée :

**x → encodeur → z → décodeur → x̂**

L’encodeur produit une représentation latente **z**. Le décodeur produit la reconstruction **x̂**. L’entraînement réduit l’erreur :

**Erreur de reconstruction = ‖x − x̂‖²**

Les poids du décodeur peuvent être liés à la transposée des poids de l’encodeur.

L’entraînement couche par couche suit ces étapes :

1. Entraîner un premier encodeur et son décodeur sans étiquettes.
2. Ajouter et entraîner de nouvelles couches une à la fois.
3. Retirer le décodeur.
4. Ajouter une couche de sortie supervisée.
5. Ajuster finement l’encodeur par rétropropagation.

Les fonctions d’activation **non linéaires** sont nécessaires : plusieurs couches uniquement linéaires équivalent à une seule transformation linéaire. Le pré-entraînement non supervisé peut aider à initialiser un réseau, mais il n’est généralement plus requis.

## 3. Entraînement des réseaux profonds

### Gradients et activations

La **rétropropagation** calcule l’effet des poids sur la perte.

- **Dilution du gradient :** les gradients deviennent trop petits; les premières couches apprennent peu.
- **Explosion du gradient :** les gradients deviennent trop grands; l’entraînement devient instable.

La fonction sigmoïde peut saturer. La fonction **ReLU** ajoute une non-linéarité sans saturation du côté positif :

**ReLU(a) = max(0, a)**

Les réseaux à ReLU peuvent représenter des fonctions linéaires par morceaux.

### Initialisation des poids

Des poids trop petits peuvent faire diminuer les valeurs à chaque couche. Des poids trop grands peuvent les faire augmenter.

- **Xavier**, notamment pour sigmoïde et tanh : échantillonner les poids dans l’intervalle **[−√(6/(nᵢₙ + nₒᵤₜ)), √(6/(nᵢₙ + nₒᵤₜ))]**.
- **He**, notamment pour ReLU : échantillonner les poids selon une loi normale de **moyenne 0** et de **variance 2/nᵢₙ**.

### Dropout

Le **dropout** désactive aléatoirement des neurones pendant l’entraînement. Il régularise le réseau et réduit sa dépendance à quelques neurones.

Les diapositives donnent comme exemples environ **50 % des neurones cachés** et **80 % des neurones d’entrée** conservés actifs. À l’inférence, on utilise le réseau complet avec une mise à l’échelle appropriée.

### Normalisation par lots

La **normalisation par lots** utilise les statistiques d’un mini-lot pour normaliser les activations :

**H′ = (H − μ) / √(Var(H) + ε)**

La constante **ε** évite une division par zéro.

### Liens résiduels

Un **lien résiduel** ajoute l’entrée d’un bloc à sa transformation apprise :

**sortie = F(x) + x**

Ce chemin direct facilite la propagation du signal et des gradients. Il aide à entraîner des réseaux très profonds.

## 4. Apprentissage selon le type de données

| Données | Propriété importante | Approche utile |
|---|---|---|
| Données tabulaires | Chaque variable a un sens identifié. | Vecteur de taille fixe. |
| Images | Les pixels voisins sont liés; un pixel isolé a peu de sens. | Réseau à convolution. |
| Audio | Les valeurs forment un signal temporel. | Convolution dans le temps. |
| Texte | Les mots forment des séquences de longueur variable. | Représentations de texte et plongements lexicaux. |

L’apprentissage profond peut entraîner **l’extraction de caractéristiques et la prédiction ensemble**.

### Réseaux à convolution

Un **réseau à convolution** applique des filtres appris sur des données spatiales ou temporelles. Les filtres peuvent traiter plusieurs canaux.

- Les premières couches détectent des caractéristiques simples et locales.
- Les couches suivantes combinent ces caractéristiques.
- Le **pooling** réduit la taille des représentations, souvent en conservant le maximum d’une fenêtre.
- Les dernières couches utilisent ces caractéristiques pour produire une prédiction.

## 5. Représentation du texte

**Bag-of-Words (BoW)** représente un document par un vecteur de nombres d’occurrences de mots. Il ne conserve pas leur ordre.

- Les **N-grammes** comptent des groupes de mots adjacents.
- Les **skip-grammes** peuvent tenir compte de mots non adjacents.
- Un **plongement lexical** associe un vecteur à chaque mot. Des mots apparentés tendent à avoir des vecteurs proches.

**word2vec** apprend des plongements par prédiction :

| Méthode | Objectif |
|---|---|
| **Continuous Bag-of-Words (CBOW)** | Prédire un mot à partir des mots autour de lui. |
| **Continuous skip-gram** | Prédire les mots autour d’un mot cible. |

## 6. Réutilisation des représentations

### Apprentissage par transfert

L’**apprentissage par transfert** réutilise une représentation apprise pour une tâche dans une autre tâche apparentée. On peut entraîner un nouveau classifieur et **ajuster finement** la représentation.

### Apprentissage multitâche

L’**apprentissage multitâche** utilise une représentation commune et une tête de sortie par tâche. Les gradients des différentes tâches mettent à jour la représentation commune.

### Apprentissage avec peu d’exemples

Dans une tâche **N-way, K-shot**, l’ensemble de support contient **K exemples pour chacune des N classes**. L’ensemble de requêtes contient de nouveaux exemples à classer. Les classes peuvent changer entre les tâches.

Un **réseau prototypique** calcule un prototype moyen pour chaque classe. Il classe une requête selon le prototype le plus proche.

### Adaptation de domaine

L’**adaptation de domaine** utilise des domaines sources pour améliorer les résultats dans un domaine cible, lorsque les types d’entrées et de sorties restent les mêmes.

Un réseau **DANN** contient un extracteur de caractéristiques partagé, une tête de prédiction de classe et une tête de prédiction de domaine. Le **renversement du gradient** encourage des caractéristiques utiles pour classer, mais moins révélatrices du domaine d’origine.

## 7. Méthodes adversariales

Un **exemple adversarial** est une entrée légèrement modifiée pour provoquer une mauvaise prédiction.

La méthode **FGSM** modifie l’entrée dans la direction qui augmente la perte :

**xₐdᵥ = x + ε × signe(∂L/∂x)**

L’**entraînement adversarial** ajoute ces exemples aux données d’entraînement pour améliorer la robustesse.

Un **réseau antagoniste génératif (GAN)** entraîne deux modèles en compétition :

- Le **générateur** crée des données qui ressemblent aux données réelles.
- Le **discriminateur** distingue les données réelles des données générées.

## 8. Différentiation automatique

Un **graphe computationnel** décrit les opérations d’un modèle et leurs dépendances. La **différentiation automatique** l’utilise pour calculer les gradients nécessaires à la rétropropagation.

Exemple :

**f(x₁, x₂) = sin(x₁) + x₁x₂**

Ses dérivées partielles sont :

- **∂f/∂x₁ = cos(x₁) + x₂**
- **∂f/∂x₂ = x₁**

**TensorFlow**, **PyTorch**, **JAX** et **Keras** fournissent des outils pour construire ou entraîner des modèles d’apprentissage profond.
