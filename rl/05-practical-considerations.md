# Apprentissage par renforcement : considérations pratiques

> Résumé du module « Apprentissage par renforcement appliqué — Considérations pratiques » (rév. 2.1) de Brahim Chaib-draa, synthèse et diapositives de Luc Coupal, GLO-7050, Université Laval. Voir [sources.md](sources.md).
>
> Ce chapitre est pratique : il aide à **planifier**, **choisir un algorithme** et **déboguer** un projet. Les algorithmes sont dans [02-tabular-algorithms.md](02-tabular-algorithms.md), [03-function-approximation-and-dqn.md](03-function-approximation-and-dqn.md) et [04-policy-gradients.md](04-policy-gradients.md).

## 1. Planifier un projet de RL

### 1.1 Planification et agilité

On entend souvent : « planifier compromet l'agilité ». La source nuance : c'est la planification **excessive**, sous l'hypothèse que rien ne change, qui compromet l'agilité.

> « Être agile comme un chat (qui retombe toujours sur ses pattes) n'améliore pas nos chances de survie si l'on réalise trop tard qu'on n'a pas vu venir le précipice. »

**Exemple de précipice :** développer une solution RL pour un **bras robotisé industriel** avec un algorithme Monte-Carlo **sur politique**, sans tenir compte du fait que le bras est **fragile et coûteux à réparer**.

**Comment rester agile tout en planifiant :**

1. Répondre aux questions **quoi** et **pourquoi**.
2. Répondre à la question **comment**, mais seulement pour les éléments qui peuvent avoir une **incidence critique** sur la progression ou sur les objectifs finaux.

### 1.2 Les quatre questions

```text
1. Est-ce un problème solvable par RL ?
2. Définir le problème (environnement + objectifs)
3. Analyser les contraintes de développement
4. Choisir le type d'algorithme
```

### 1.3 Est-ce un problème de RL ?

- Est-ce un problème de **décision séquentielle** ?
- L'environnement renvoie-t-il un **signal utilisable comme récompense** ?

### 1.4 Définir le problème

**a. Analyser l'environnement.**

| Question | Pourquoi elle compte |
|---|---|
| Réel ou simulé ? | Risque, coût et vitesse de l'échantillonnage |
| Espace d'actions/observations **continu ou discret** ? | Choix tabulaire ou approximatif; DQN classique exige des actions discrètes |
| **Haute dimension** ? | Méthodes approximatives requises |
| **Complètement ou partiellement observé** ? | Voir la propriété de Markov |
| **Épisodique ou continu** ? Si épisodique, les trajectoires finissent-elles **toujours** ? | Les méthodes hors ligne (Monte-Carlo, REINFORCE) exigent des épisodes qui se terminent |
| Échantillonnage **rapide ou lent**, **risqué ou non**, **coûteux ou non** ? | Efficacité en échantillons, sur politique ou hors politique |
| A-t-on un **modèle** ? Est-il **fiable** ? | PD, méthodes avec modèle ou sans modèle |

**b. Fixer les objectifs concrets.**

- Définir la **tâche d'apprentissage**. Exemples : un Pac-Man autonome, prédire le bon moment pour vendre un lot d'actions.
- Décider **comment** l'agent exécutera la tâche apprise :

| Exigence | Famille de méthodes |
|---|---|
| Optimalité **garantie** | Programmation dynamique |
| **Quasi optimal ou mieux** | Méthodes de RL |
| **Robuste** face à un adversaire | RL à **entropie maximale** (hors du cours) |

### 1.5 Contraintes de développement

**a. Ressources de calcul.** En RL profond, l'**échantillonnage** est souvent un **goulot d'étranglement** plus important que l'optimisation du réseau. Certains algorithmes s'exécutent en parallèle avec :

- plusieurs **workers** (un par cœur) qui échantillonnent;
- un **learner** (son propre cœur) qui optimise le réseau.

Exemple : A3C (*Asynchronous Advantage Actor-Critic*). Pour cette raison, **le nombre de cœurs de CPU vaut généralement plus qu'un GPU**.

**b. Stockage.** Avec assez de mémoire vive, on peut utiliser un cadriciel à **mémoire partagée** (*shared memory*), même sans parallélisme. Les trajectoires et les réseaux restent **en mémoire** : le passage d'information entre *workers* et *learner* est beaucoup plus rapide. Exemples cités : Apache Arrow, Redis. Solution clé en main pour le RL : Ray RLlib.

**c. Temps disponible.** Le temps de chaque étape (conception, implémentation, débogage, entraînement, évaluation) varie beaucoup. Il dépend de la complexité, de l'environnement, des ressources et de **votre expérience** en implémentation d'algorithmes de RL. Lecture recommandée : *Lessons Learned Reproducing a Deep Reinforcement Learning Paper* (Amid Fish).

**d. Risques physiques** si l'environnement est réel. Exemple : un quadrirotor pourrait « décider » de foncer sur tout ce qui bouge, si l'état à vitesse élevée et à distance de sécurité nulle d'un humain est celui qui rapporte le plus.

### 1.6 Choisir l'algorithme

| Choix | Guide de la source |
|---|---|
| **PD, sans modèle ou avec modèle ?** | La PD exige un modèle **parfait**. Les méthodes sans modèle ignorent le modèle. Les méthodes avec modèle sont en général **plus efficaces en échantillons** (le modèle est appris ou fourni). |
| **Tabulaire ou approximatif ?** | Tabulaire : espaces de **basse dimension** (ex. : gauche, droite, haut, bas), plus simple à implémenter. Approximatif : **haute dimension**, actions continues. |
| **Valeurs ou politique ?** | **Compromis** entre l'efficacité en échantillons (valeurs) et la **stabilité** d'entraînement (recherche de politique, donc meilleure convergence). |
| **En ligne ou hors ligne ?** | Hors ligne : seulement des environnements **épisodiques** dont chaque trajectoire se termine. En ligne : bon choix quand **optimiser l'agent est plus rapide que produire des échantillons**. |
| **Sur politique ou hors politique ?** | Hors politique : **plus efficace en échantillons**. On peut réutiliser des échantillons venus d'une autre politique, anciens, ou même un jeu de données de trajectoires. |

---

## 2. Bonnes pratiques de développement

### 2.1 Pourquoi le RL est difficile à développer

> « Ce qui est propre à l'apprentissage machine, c'est qu'il est **exponentiellement plus difficile** de trouver ce qui ne va pas quand les choses ne marchent pas comme prévu. » — S. Zayd Enam

**Trois origines des difficultés :**

1. **Génie logiciel classique** : conception de l'algorithme, implémentation.
2. **Apprentissage machine** : le modèle, les données.
3. **Propres au RL** :
   - la **stochasticité** du système;
   - l'aspect **temporel**;
   - l'**absence de rétroaction immédiate** quand l'algorithme ne marche pas, ou pire, l'absence **totale** de rétroaction.

### 2.2 L'art du débogage

> « …le code de RL défectueux échoue presque toujours **en silence**… » — Josh Achiam, OpenAI *Spinning Up*

**Le problème :** le code compile et l'agent réagit, donc il donne l'impression de fonctionner. En réalité, il n'apprend pas assez, ou pas du tout. On se pose alors les mauvaises questions :

- Est-ce un hyperparamètre ? On ajuste au hasard et on croise les doigts.
- Faut-il plus de temps d'entraînement ?
- Est-ce l'implémentation ? On relit tout le code.

**Bonnes questions :** quel est le problème ? Qu'est-ce qu'on cherche ? Qu'est-ce qu'on change ?

**Recommandation 1 : faire parler le code.**

| Outil | Détail |
|---|---|
| **Métriques d'entraînement** | L'agent apprend-il ? Suivre $G(\tau)$ (moyenne, min, max, écart type). Survit-il plus longtemps ? Suivre la longueur $\mathrm{length}(\tau)$. La politique change-t-elle ? Suivre $D_{KL}\bigl(\pi_{\text{old}}(\cdot\mid\mathbf{s})\,\Vert\,\pi_\theta(\cdot\mid\mathbf{s})\bigr)$. |
| **Tests unitaires** | Il est plus facile de déboguer quand on a confiance dans les composantes de base. Tester le comportement attendu, les **cas limites** et l'**interaction** entre composantes. Adopter le **développement piloté par les tests** (TDD). |
| **Assertions** | Valider les entrées et sorties attendues. Écrire des messages d'erreur **explicites**. Pour les composantes exécutées massivement, prévoir un moyen de **désactiver les assertions** à l'entraînement (important en Python, langage interprété). |
| **Observer l'agent** | Son comportement donne des indices sur l'état de l'entraînement. Attention : le rendu d'un épisode force l'algorithme à tourner en temps réel (*wall clock time*). |

**Recommandation 2 : procéder méthodiquement.**

1. **Vérifier que les données vont au bon endroit.** Exemple de la source : la boucle d'interaction doit enregistrer $(\mathbf{s},\mathbf{a},r,\mathbf{s}')$. Si l'on met à jour `obs = next_obs` **avant** d'appeler `getFeedback`, on enregistre $(\mathbf{s}',\mathbf{a},r,\mathbf{s}')$. La politique apprend alors un lien (réaction × action × réaction) → $[0,1]$ au lieu de (observation × action × réaction) → $[0,1]$. L'agent **donne l'impression** de fonctionner, mais n'apprend pas.

```python
# Faux : obs est écrasée avant d'enregistrer la transition
obs = env.reset(); done = False
while not done:
    action = agent.act(obs)
    next_obs, reward, done, info = env.step(action)
    obs = next_obs
    agent.get_feedback(obs, action, reward, next_obs)   # (s', a, r, s')

# Correct : enregistrer d'abord, puis avancer
obs = env.reset(); done = False
while not done:
    action = agent.act(obs)
    next_obs, reward, done, info = env.step(action)
    agent.get_feedback(obs, action, reward, next_obs)   # (s, a, r, s')
    obs = next_obs
```

2. **Chercher une « preuve de vie » sur un problème jouet** (facile et rapide, comme `CartPole` d'OpenAI Gym). Passer ensuite à des environnements difficiles, longs à résoudre, de haute dimension. Bien connaître quelques problèmes jouets permet de juger le comportement attendu de l'agent.
3. **Utiliser plusieurs graines aléatoires** (*random seeds*) et **faire la moyenne**. Beaucoup d'éléments sont stochastiques : initialisation de la politique, modèle de l'environnement, politique d'exploration. Une implémentation peut marcher pour **une** graine et **un** environnement seulement. Lecture recommandée : *How Many Random Seeds Should I Use?* (Colas et al., 2018).

### 2.3 L'importance des détails d'implémentation

**Question :** les détails d'implémentation comptent-ils en RL ?

**Réponse courte :** oui, mais cela dépend du contexte, de l'environnement et de l'algorithme.

- Il n'existe **pas de solution universelle** (*one size fits all*) en RL.
- Un détail sans effet dans un contexte peut être **critique** dans un autre.
- Certains algorithmes sont plus **fragiles** dans certains environnements.
- Des contraintes de **ressources physiques** peuvent décider du succès.

**Recommandations :** bien comprendre les subtilités de l'algorithme **avant** de l'implémenter, et **planifier** le projet (section 1).

---

## 3. Pour aller plus loin

Les listes ci-dessous reprennent les ressources de la source. Les liens vers les articles sont dans [sources.md](sources.md).

| Thème | Ressources |
|---|---|
| **Débogage et expérimentation** | *Nuts and Bolts of Deep RL Experimentation* (John Schulman, Deep RL Bootcamp 2017); *Advice for short term machine learning research projects* (Rocktäschel, Foerster, Farquhar, 2018); *Lessons Learned Reproducing a Deep RL Paper* (Amid Fish, 2018) |
| **Débogage en TensorFlow** | *A Practical Guide for Debugging TensorFlow Codes* (Jongwook Choi, 2017); *Testing Tensorflow code* (Guillaume Genthial, 2017) |
| **Fiabilité des résultats** | *TD or not TD* (Amiranashvili et al., 2018); *Reproducibility, Reusability, and Robustness in Deep RL* (Joelle Pineau, ICLR 2018); *Measuring the reliability of RL algorithms* (Chan et al., ICLR 2020); *Deep RL that Matters* (Henderson et al., AAAI 2018) |
| **Faire de la recherche en RL** | *Spinning Up as a Deep RL Researcher* (Josh Achiam, 2018); *An Opinionated Guide to ML Research* (John Schulman) |
| **Cadriciels de développement** | TensorFlow Agents (Google); Ray RLlib |
| **Cadriciels de recherche** | Acme (DeepMind); RL Coach (Intel AI Lab); Dopamine (Google); rlpyt (BAIR); Baselines (OpenAI); Stable Baselines |
| **Ressources éducatives** | OpenAI *Spinning Up* (Josh Achiam); *Implementing Deep RL Models with Tensorflow + OpenAI Gym* (Lilian Weng) |

---

## 4. À retenir

- **Planifier avant de coder** : poser les questions *quoi*, *pourquoi*, puis *comment* seulement pour ce qui est critique.
- **Analyser l'environnement** (réel ou simulé, continu ou discret, épisodique, coût de l'échantillonnage, modèle) : cette analyse guide le choix de l'algorithme.
- **Compromis à connaître :** sur politique ou hors politique, valeurs ou politique, en ligne ou hors ligne, tabulaire ou approximatif.
- Le code de RL défectueux échoue **en silence** : ajouter des métriques, des tests, des assertions, observer l'agent, tester sur un problème jouet, utiliser **plusieurs graines**.
- Les détails d'implémentation (ordre des données, normalisation, etc.) peuvent décider du résultat.
