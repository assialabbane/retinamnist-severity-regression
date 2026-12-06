# RetinaMNIST: prédiction de la sévérité de la rétinopathie

Projet d’apprentissage profond avec PyTorch sur **RetinaMNIST**, un petit jeu de données d’images de fond d’œil. L’objectif est de prédire un score de sévérité de 0 à 4. Le problème est formulé comme une régression, puis les prédictions sont ramenées à l’intervalle `[0, 4]` pour l’évaluation.

> **Projet pédagogique uniquement.** Ce modèle n’est pas destiné au diagnostic ni à la décision médicale.

## Modèles comparés

- Un CNN construit pour ce projet (trois blocs convolutifs).
- Un ResNet18 pré-entraîné sur ImageNet, adapté à la régression par remplacement de sa dernière couche.

Les expériences utilisent les partitions officielles train/validation/test de RetinaMNIST. Le jeu de test contient 400 images. Les données MedMNIST sont téléchargées automatiquement par la bibliothèque `medmnist` ; aucune image n’est versionnée dans ce dépôt.

## Résultats de référence

Une exécution par modèle, graine 42, taille d’image 128, 20 époques, entraînement sur GPU Kaggle. Le meilleur checkpoint est choisi selon la MAE de validation, puis évalué une seule fois sur le test.

| Modèle | MAE ↓ | RMSE ↓ | R² ↑ | Accuracy après arrondi ↑ |
|---|---:|---:|---:|---:|
| CNN personnalisé | 0.7364 | 1.0451 | 0.3627 | 0.5050 |
| ResNet18 pré-entraîné | **0.5970** | **0.8706** | **0.5578** | **0.5625** |

Ces valeurs sont des résultats de référence issus d’un seul entraînement par modèle. Elles ne mesurent pas la variabilité entre graines et ne suffisent pas à établir une performance clinique.

### Courbes et analyse des prédictions

| CNN personnalisé | ResNet18 |
|---|---|
| ![Courbes et prédictions du CNN](results/cnn_results.png) | ![Courbes et prédictions du ResNet18](results/resnet18_results.png) |

## Installation et exécution

Python 3.10 ou plus récent est recommandé. Installe les dépendances :

```bash
python -m pip install -r requirements.txt
```

Exécute les deux expériences à la taille 128 :

```bash
python train.py --model cnn --epochs 20 --size 128 --seed 42
python train.py --model resnet18 --epochs 20 --size 128 --seed 42
```

Pour accélérer l’entraînement, utilise un GPU compatible avec PyTorch. Les données sont téléchargées dans `~/.medmnist` par défaut. Pour utiliser un fichier déjà présent dans un autre dossier :

```bash
python train.py --model cnn --epochs 20 --size 128 --data_root chemin/vers/les/donnees --seed 42
```

Les checkpoints (`results/*_best.pt`) et les figures (`results/*_results.png`) sont générés dans `results/`. Les checkpoints sont ignorés par Git ; les graphiques de référence sont conservés dans le dépôt.

## Méthode

- Images RGB, avec retournement horizontal et rotation légère pour l’entraînement.
- Normalisation des canaux avec moyenne et écart-type de 0.5.
- Perte Smooth L1, optimiseur Adam et sélection du checkpoint par MAE de validation.
- Mesures : MAE, RMSE, R² et accuracy après arrondi de la prédiction au niveau le plus proche.

Le notebook [medical-image-regression-retinamnist.ipynb](medical-image-regression-retinamnist.ipynb) contient un parcours guidé pour reproduire les expériences dans Kaggle avec les données MedMNIST 128. Il inclut aussi une exploration de la distribution des classes et d'images exemples, une baseline qui prédit la moyenne des scores d'entraînement, des matrices de confusion et une MAE par niveau. Ces analyses utilisent le jeu de test uniquement pour l'évaluation finale, pas pour choisir le modèle.

## Limites et suites possibles

Le jeu de données est petit et les résultats publiés ici proviennent d’une seule graine. Une validation plus solide devrait répéter les expériences avec plusieurs graines et rapporter moyenne et écart-type, examiner les erreurs par classe, et comparer une approche de régression à une méthode explicitement ordinale. La résolution 128 peut aussi masquer des détails fins. Pour toute donnée clinique, les partitions doivent être séparées par patient afin d’éviter les fuites de données.

## Structure

```text
.
├── medical-image-regression-retinamnist.ipynb  # parcours Kaggle
├── train.py                                    # données, modèles, entraînement, métriques
├── requirements.txt
└── results/                                    # figures de référence
```

## Références

- Yang et al. (2023), *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data.
- He et al. (2016), *Deep Residual Learning for Image Recognition*, CVPR.
