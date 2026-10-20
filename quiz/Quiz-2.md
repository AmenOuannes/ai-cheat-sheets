# Quiz : Discriminants linéaires et Séparateurs à vastes marges (SVM)

## Question 1 (10 pts)

Pour chacune des propositions suivantes, sélectionnez la méthode correspondante sur le classement avec discriminants linéaires.  
*For each of the following proposals, select the corresponding method on classification with linear discriminants.*

### Choix disponibles :
- Descente du gradient stochastique | Stochastic gradient descent
- Méthode des moindres carrés | Least squares method
- Régression logistique | Logistic regression
- LASSO
- Règle du perceptron | Perceptron rule
- Régression d'arête | Ridge regression

---

1. Permet le traitement de très grands ensembles de données, en une seule passe sur celles-ci. | *Can process very large datasets, in only one pass over them.*  
**Réponse :** SGD

2. Sensible aux valeurs aberrantes qui peuvent affecter le résultat de l'ajustement de manière disproportionnée. | *Sensitive to outliers as they can disproportionately affect the fit.*  
**Réponse :** MSE

3. Minimise la somme des carrés des différences entre les valeurs observées et estimées. | *Minimizes the sum of the squared differences between observed and estimated values.*  
**Réponse :** MSE

4. Utilise la fonction sigmoïde pour resserrer la sortie entre 0 et 1. | *Uses the sigmoid function to squeeze the output between 0 and 1.*  
**Réponse :** Regression logistique

5. Souvent utilisé dans la sélection des caractéristiques car il permet de ramener certains coefficients à zéro. | *Often used in feature selection because it can shrink some coefficients to zero.*  
**Réponse :** LASSO

6. Ne converge que si les données sont linéairement séparables et que le taux d'apprentissage est suffisamment faible. | *Converges only if the data is linearly separable and the learning rate is sufficiently small.*  
**Réponse :** Perceptron

7. Implémente la régularisation L2 pour éviter le sur-apprentissage en pénalisant les grands coefficients. | *Implements L2 regularization to prevent overfitting by penalizing large coefficients.*  
**Réponse :** Ridge

8. Permet de prédire la probabilité d'appartenance à une classe sans estimer directement les paramètres de sa distribution. | *Allows predicting the probability of belonging to a class without directly estimating its distribution parameters.*  
**Réponse :** Regression logistique

---

## Question 2 (10 pts)

Parmi les éléments ci-dessous, sélectionnez ceux qui sont **vrais** en ce qui a trait aux discriminants linéaires.  
*From the items below, select the ones that are **true** regarding linear discriminants.*

- [x] **A.** Le critère d'erreur du perceptron est obtenu à partir de la somme des valeurs des données mal classées dans l'ensemble de données. | *The perceptron error criterion is derived from the sum of misclassified data points in the dataset.*
- [ ] **B.** La régression logistique exige toujours que les variables indépendantes soient normalement distribuées. | *Logistic regression always requires the independent variables to be normally distributed.*
- [ ] **C.** L'objectif principal de la régression logistique est de déterminer la matrice de covariance entre différentes caractéristiques. | *The main goal of logistic regression is to determine the covariance matrix between different features.*
- [x] **D.** Un discriminant linéaire est décrit par une combinaison de poids associés aux caractéristiques et d'un terme de biais. | *A linear discriminant is described by a combination of weights associated with features and a bias term.*
- [x] **E.** Un discriminant avec une fonction de base implique une transformation non linéaire traitée sous une forme linéaire. | *A discriminant with a basis function involves a non-linear transformation processed in a linear form.*
- [ ] **F.** La régression logistique est un modèle linéaire incapable de traiter des données de classement non linéairement séparables. | *Logistic regression is a linear model unable to handle non-linearly separable classification data.*
- [ ] **G.** Le perceptron assigne une classe sur la base de la valeur absolue de la fonction discriminante. | *The perceptron assigns a class based on the absolute value of the discriminant function.*
- [ ] **H.** En classement paramétrique, le concept de matrice de covariance partagée implique que les classes ne peuvent pas être séparées linéairement. | *In parametric classification, the concept of a shared covariance matrix implies that the classes cannot be linearly separated.*
- [x] **I.** Les modèles discriminants visent à résoudre uniquement le problème de la discrimination, considérant l'estimation des densités comme une étape inutile. | *Discriminative models aim to solve only the problem of discrimination, considering the estimation of densities as an unnecessary step.*
- [x] **J.** La stratégie « un contre tous » pour les modèles multiclasse utilise une fonction discriminante par classe. | *The "one versus all" (OvA) strategy for multi-class models uses one discriminating function per class.*

---

## Question 3 (10 pts)

Parmi les éléments ici-bas, sélectionnez ceux qui sont **vrais** à propos des séparateurs à vastes marges (SVM).  
*From the items below, select the ones that are **true** about Support Vector Machines (SVM).*

- [ ] **A.** Le passage de la forme primale à la forme duale permet de reformuler le problème d'optimisation du SVM pour en accélérer grandement la convergence, surtout pour un grand nombre d'instances dans le jeu d'entraînement (N élevé). | *Getting from the primal form to the dual form allows to reformulate the SVM optimization problem in order to increase greatly its performance, especially for a training set with many instances (large N).*
- [x] **B.** Lorsque le vecteur des poids `w` est de longueur unitaire, le biais `w_0` donne la distance de l'hyperplan séparateur à l'origine. | *When the weight vector w is of unit length, bias w_0 provides the distance from the separating hyperplane to the origin.*
- [x] **C.** Avec le truc du noyau, on reformule le problème d'optimisation du SVM afin de faire le placement d'un hyperplan séparateur dans un espace de haute dimensionnalité, sans devoir y travailler directement. | *With the kernel trick, we are reformulating the SVM optimization problem in order to achieve placement of the linear separating hyperplane in a high dimensionality space without having to work on it directly.*
- [x] **D.** L'apprentissage d'un SVM linéaire peut être approximé par une descente du gradient d'un discriminant linéaire utilisant une fonction de perte « hinge ». | *The learning of a linear SVM can be approximated by a gradient descent over a linear discriminant using the hinge loss function.*
- [x] **E.** Un SVM linéaire sans marge douce n'est pas en mesure de traiter des données non linéairement séparables. | *A linear SVM without soft margins is unable to process nonlinearly separable data.*
- [ ] **F.** Avec un SVM à noyau gaussien, l'ajustement des hyperparamètres `C` et `σ` (sigma) peut se faire de façon indépendante comme leur effet conjoint est faible. | *With a Gaussian kernel SVM, the adjustment of the C and σ hyperparameters can be done independently given that their joint effect is weak.*

---

## Question 4 (10 pts)

Selon les développements mathématiques faits dans la présentation sur les « Méthodes à noyau », associez la variable mathématique correspondant à chacun de ces énoncés.  
*According to the mathematical developments done in the "Kernel Methods" presentation, associate the mathematical variable corresponding to each of these statements.*

### Choix disponibles :
- `C`
- `L(x, λ)`
- `ξᵗ` [xi | ksi]
- `w` [vecteur | vector]
- `G` [matrice | matrix]
- `αᵗ` [alpha]
- `K(x, y)`
- `Φ(x)`

---

1. Représente le paramètre de régularisation face aux données d'entraînement dans la marge | *Represents the regularization parameter regarding the training data in the margin*  
**Réponse :** C

2. Formulation d'une fonction objective permettant de résoudre certains problèmes d'optimisation sous contraintes | *Formulation of an objective function allowing to solve some constrained optimization problems*  
**Réponse :** L

3. Représente la tolérance de données dans la marge ou mal classées | *Represents the tolerance of data in the margin or misclassified*  
**Réponse :** xi

4. Donne l'orientation de l'hyperplan séparateur dans l'espace de décision | *Provides the orientation of the separating hyperplane in the decision space*  
**Réponse :** w

5. Résultat du calcul de la similitude entre toutes les paires de données d'entraînement dans une méthode à noyau | *Result of the similarity computation between all training data pairs in kernel methods*  
**Réponse :** G

6. Uniques variables d'optimisation pour la formulation duale du SVM (sans marge douce) | *Sole optimization variables for the dual SVM formulation (without soft margin)*  
**Réponse :** alpha

7. Identifie un vecteur de support lorsqu'il n'est pas égal à zéro (0) | *Identifies a support vector when not equal to zero (0)*  
**Réponse :** alpha

8. Fonction permettant de gérer un espace de haute dimensionnalité sans effectuer les opérations directement dans cet espace | *Function allowing to manage a high dimensionality space without carrying out the operations directly in this space*  
**Réponse :** K
