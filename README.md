# ai-ml-cheat-sheets

Notes de cours en **apprentissage automatique** (ML) et en **apprentissage par renforcement** (RL). Le texte est en français. Les noms de fichiers sont en anglais.

- **ML** : cours GIF-7005, Université Laval.
- **RL** : module d'apprentissage par renforcement appliqué du cours GLO-7050, Université Laval. Voir [rl/sources.md](rl/sources.md) pour les crédits.

## Apprentissage automatique (`ml/`)

### Chapitres

| # | Chapitre |
|---|---|
| 1 | [Discriminants linéaires](ml/01-linear-discriminants.md) |
| 2 | [Méthodes à noyau et SVM](ml/02-kernel-methods.md) |
| 3 | [Perceptron multicouche](ml/03-multilayer-perceptron.md) |
| 4 | [Introduction à l'apprentissage profond](ml/04-intro-deep-learning.md) |
| 5 | [Architectures de réseaux profonds](ml/05-deep-learning-architectures.md) |
| 6 | [Méthodes par ensemble](ml/06-ensemble-methods.md) |
| 7 | [Prétraitement et analyse de données](ml/07-data-analysis.md) |
| 8 | [Clustering](ml/08-clustering.md) |

### Preuves et formules (`ml/mathematical-proofs/`)

1. [Théorèmes de base](ml/mathematical-proofs/01-base-theorems.md)
2. [Théorème de Bayes, estimation et régression](ml/mathematical-proofs/02-bayes-theorem.md)
3. [Méthodes multivariées](ml/mathematical-proofs/03-multivariate-methods.md)
4. [Méthodes non paramétriques](ml/mathematical-proofs/04-non-param-methods.md)
5. [Discriminants linéaires](ml/mathematical-proofs/05-linear-discriminants.md)
6. [Méthodes à noyau](ml/mathematical-proofs/06-kernel-methods.md)

### Évaluations (`ml/assessments/`)

- Quiz : [1](ml/assessments/quiz-1.md), [2](ml/assessments/quiz-2.md), [3](ml/assessments/quiz-3.md)
- Devoirs : [1](ml/assessments/assignment-1.md), [3](ml/assessments/assignment-3.md)

## Apprentissage par renforcement (`rl/`)

| # | Chapitre | Contenu |
|---|---|---|
| 1 | [Notions fondamentales](rl/01-foundations.md) | MDP, politique, retour, $V^\pi$, $Q^\pi$, équations de Bellman |
| 2 | [Algorithmes tabulaires](rl/02-tabular-algorithms.md) | Programmation dynamique, Monte-Carlo, TD, Q-learning |
| 3 | [Approximation de fonction et DQN](rl/03-function-approximation-and-dqn.md) | Q-learning approximatif, DQN, Double DQN |
| 4 | [Gradient de politique](rl/04-policy-gradients.md) | REINFORCE, *reward-to-go*, Actor-Critic (A2C) |
| 5 | [Considérations pratiques](rl/05-practical-considerations.md) | Planifier, choisir un algorithme, déboguer |

Les schémas du RL sont des dessins originaux (SVG). Les diapositives d'origine ne sont pas copiées. Elles sont dans le [dépôt d'origine](https://github.com/RedLeader962/GLO-7050-Module-Apprentissage-par-renforcement).

## Structure

```text
README.md
ml/        chapitres, preuves (mathematical-proofs/), évaluations (assessments/)
rl/        5 chapitres + sources.md
assets/    images : assets/ml/week-N/ et assets/rl/<chapitre>/
```
