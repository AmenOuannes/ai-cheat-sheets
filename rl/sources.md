# Sources et crédits (apprentissage par renforcement)

Les résumés de ce dossier sont des **notes personnelles** écrites à partir des diapositives du module d'apprentissage par renforcement appliqué du cours **GLO-7050 Apprentissage machine en pratique**, Université Laval (Québec, Canada).

- **Enseignant :** [Brahim Chaib-draa](https://www.fsg.ulaval.ca/departements/professeurs/brahim-chaib-draa-166/)
- **Synthèse et diapositives :** [Luc Coupal](https://redleader962.github.io)
- **Dépôt d'origine :** <https://github.com/RedLeader962/GLO-7050-Module-Apprentissage-par-renforcement>

Les diapositives originales ne sont **pas copiées** dans ce dépôt. Pour les lire, ouvrez le dépôt d'origine. Pour signaler une erreur **dans les diapositives**, utilisez les *issues* de ce dépôt d'origine.

> **Droits de réutilisation.** Le dépôt d'origine ne contient pas de fichier de licence au moment de la rédaction. Les captures d'écran de diapositives ne sont donc pas reprises ici. Les figures de ce dossier seront des **schémas originaux**. Si l'auteur précise une licence plus tard, ce choix pourra être revu.

## Correspondance entre les chapitres et les diapositives

| Chapitre | Diapositives d'origine (titre français) | Version | Date |
|---|---|---|---|
| [01-foundations.md](01-foundations.md) | *Apprentissage par renforcement appliqué : Notions fondamentales* — [PDF](https://github.com/RedLeader962/GLO-7050-Module-Apprentissage-par-renforcement/raw/master/RL-Notions-fondamentales-v4-0.pdf) | 4.0 | 2020-07-31 |
| [02-tabular-algorithms.md](02-tabular-algorithms.md) | *Apprentissage par renforcement appliqué : Algorithmes fondamentaux* — [PDF](https://github.com/RedLeader962/GLO-7050-Module-Apprentissage-par-renforcement/raw/master/RL-algorithmes-fondamentaux-v4-0.pdf) | 4.0 | 2020-07-31 |
| [03-function-approximation-and-dqn.md](03-function-approximation-and-dqn.md) et [04-policy-gradients.md](04-policy-gradients.md) | *Apprentissage par renforcement appliqué : Méthodes approximatives et DRL* — [PDF](https://github.com/RedLeader962/GLO-7050-Module-Apprentissage-par-renforcement/raw/master/DeepRL-et-methode-approximative-v3-6.pdf) | 3.6 | 2020-11-28 |
| [05-practical-considerations.md](05-practical-considerations.md) | *Apprentissage par renforcement appliqué : Considérations pratiques* — [PDF](https://github.com/RedLeader962/GLO-7050-Module-Apprentissage-par-renforcement/raw/master/DRL-Considerations-pratiques-v2-1.pdf) | 2.1 | 2020-08-05 |

## Écarts par rapport aux diapositives

Les notes corrigent ou précisent quelques points. Chaque cas est signalé dans le chapitre concerné par une ligne **Note**.

| Chapitre | Point |
|---|---|
| 02 | Le pseudocode de Monte-Carlo ES écrit une erreur $G_t-\gamma Q_{\text{old}}$. La règle incrémentale donne $G_t-Q_{\text{old}}$. Le résumé utilise la seconde. |
| 03 | Dans l'algorithme DQN, le maximum de la cible porte sur $\mathcal{A}(\mathbf{s}')$ (actions de l'état suivant). La diapositive écrit $\mathcal{A}(\mathbf{s}_t)$. |
| 04 | La densité gaussienne de la diapositive omet le signe moins et le facteur $\tfrac12$. Le résumé utilise la notation $\mathcal{N}$. |
| 04 | L'étape du *reward-to-go* est notée « $\geq$ » sur la diapositive. Le résumé écrit « $\to$ » et explique pourquoi l'espérance du gradient ne change pas. |
| 04 | Dans A2C, l'action est tirée de **la politique courante** de l'acteur. La diapositive écrit $\mu(\cdot\mid s_t)$. |

## Références citées dans les diapositives

Les références ci-dessous sont reprises des listes bibliographiques des diapositives. Elles ne sont pas toutes citées dans les résumés.

### Livres et cours

- Sutton, R. S. & Barto, A. G. *Reinforcement Learning: An Introduction*. 2e éd., MIT Press, 2018. <http://incompleteideas.net/book/RLbook2018.pdf>
- Barto, A. G. *Reinforcement Learning and Dynamic Programming*. IFAC Proceedings Volumes 28, 407-412, 1995.
- Bertsekas, D. P. *Dynamic Programming and Optimal Control*, vol. 1 et 2, 4e éd.
- Levine, S. *CS 294-112 Deep Reinforcement Learning*, UC Berkeley (leçons 5 et 6 : *Policy Gradient* et *Actor-Critic*).
- Silver, D. *UCL Course on RL*, leçon 7 : *Policy Gradient Methods*.
- Schulman, J. *Optimizing Expectations: From Deep Reinforcement Learning to Stochastic Computation Graphs*. Thèse de doctorat, 2016.

### Environnements et exemples

- Berseth, G., Peng, X. B. & van de Panne, M. *Terrain RL Simulator*. arXiv:1804.06424, 2018.
- Peng, X. B., Berseth, G. & van de Panne, M. *Terrain-adaptive locomotion skills using deep reinforcement learning*. ACM Transactions on Graphics 35, 2016.
- Vinyals, O. et al. *StarCraft II: A New Challenge for Reinforcement Learning*. arXiv:1708.04782, 2017.
- Abbeel, P., Coates, A., Quigley, M. & Ng, A. Y. *An Application of Reinforcement Learning to Aerobatic Helicopter Flight*. NIPS, 2006.
- Mao, H., Alizadeh, M., Menache, I. & Kandula, S. *Resource Management with Deep Reinforcement Learning*. HotNets, 2016.

### Algorithmes de valeur et DQN

- Lin, L.-J. *Programming Robots Using Reinforcement Learning and Teaching*. AAAI-91, 1991 (*experience replay*).
- Mnih, V. et al. *Playing Atari with Deep Reinforcement Learning*. arXiv:1312.5602, 2013.
- Mnih, V. et al. *Human-level control through deep reinforcement learning*. Nature 518, 529-533, 2015.
- van Hasselt, H., Guez, A. & Silver, D. *Deep Reinforcement Learning with Double Q-learning*. arXiv:1509.06461, 2015.
- Wang, Z. et al. *Dueling Network Architectures for Deep Reinforcement Learning*. arXiv:1511.06581, 2015.
- Munos, R., Stepleton, T., Harutyunyan, A. & Bellemare, M. G. *Safe and efficient off-policy reinforcement learning*. NIPS, 2016.
- Schaul, T., Quan, J., Antonoglou, I. & Silver, D. *Prioritized experience replay*. ICLR, 2016.
- Lillicrap, T. P. et al. *Continuous control with deep reinforcement learning* (DDPG). arXiv:1509.02971, 2015.
- Greydanus, S. & Olah, C. *The Paths Perspective on Value Learning*. Distill, 2019.

### Gradient de politique

- Williams, R. J. *Simple statistical gradient-following algorithms for connectionist reinforcement learning*. Machine Learning 8, 229-256, 1992.
- Sutton, R. S., McAllester, D., Singh, S. & Mansour, Y. *Policy Gradient Methods for Reinforcement Learning with Function Approximation*. NIPS 12, 1057-1063.
- Mnih, V. et al. *Asynchronous Methods for Deep Reinforcement Learning* (A3C). arXiv:1602.01783, 2016.

### Pratique, fiabilité et outils

- Achiam, J. *Spinning Up in Deep Reinforcement Learning*. OpenAI, 2018. <https://spinningup.openai.com>
- Zayd Enam, S. *Why is machine learning 'hard'?* 2016.
- Colas, C., Sigaud, O. & Oudeyer, P.-Y. *How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments*. arXiv:1806.08295, 2018.
- Coupal, L. *Do implementation details matter in Deep Reinforcement Learning?* 2019. <https://redleader962.github.io/blog/>
- Schulman, J. *The Nuts and Bolts of Deep RL Research*. NIPS 2016 Tutorial.
- Amiranashvili, A., Dosovitskiy, A., Koltun, V. & Brox, T. *TD or not TD: Analyzing the Role of Temporal Differencing in Deep Reinforcement Learning*. arXiv:1806.01175, 2018.
- Chan, S. C. Y., Fishman, S., Canny, J., Korattikara, A. & Guadarrama, S. *Measuring the Reliability of Reinforcement Learning Algorithms*. ICLR, 2020.
- Henderson, P. et al. *Deep Reinforcement Learning that Matters*. AAAI, 2018. arXiv:1709.06560.
- Liang, E. et al. *RLlib: Abstractions for Distributed Reinforcement Learning*. ICML, 2018. arXiv:1712.09381.
- Castro, P. S., Moitra, S., Gelada, C., Kumar, S. & Bellemare, M. G. *Dopamine: A Research Framework for Deep Reinforcement Learning*. arXiv:1812.06110, 2018.
- Dhariwal, P. et al. *OpenAI Baselines*. 2017. <https://github.com/openai/baselines>
- Hill, A. et al. *Stable Baselines*. 2018. <https://github.com/hill-a/stable-baselines>
