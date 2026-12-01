# Lab : Auto-encodeurs, VAE et GAN avec PyTorch

Ce projet explore trois modèles génératifs avec PyTorch :

- **Partie 1** : Auto-encodeur (AE) et Auto-encodeur variationnel (VAE) sur **MNIST**.
- **Partie 2** : GAN (DCGAN) sur le dataset **Abstract Art Gallery**.



## Installation

```bash
pip install torch torchvision matplotlib scikit-learn numpy pandas pillow
```

Un GPU est recommandé (Kaggle : *Settings → Accelerator → GPU T4* ; Colab : *Runtime → GPU*).
Graine fixée à **42** pour toutes les expériences.

---

# Partie 1 : AE et VAE sur MNIST

## 1.1 Données

- MNIST (60 000 images d'entraînement, 10 000 de test), images 1×28×28, pixels dans [0, 1].
- Séparation : **54 000 train / 6 000 validation / 10 000 test**.
- Le test set n'est utilisé qu'**une seule fois**, pour l'évaluation finale.

## 1.2 Architectures

| Modèle | Encodeur | Décodeur | Perte |
|---|---|---|---|
| **AE** | 784 → 512 → 256 → latent | latent → 256 → 512 → 784 (Sigmoid) | MSE |
| **VAE** | 784 → 512 → 256 → (μ, logσ²) de dimension latent | identique à l'AE | BCE + β·KL |

Le VAE utilise l'astuce de reparamétrisation : `z = μ + ε · exp(0.5 · logσ²)`, avec `ε ~ N(0, I)`.

Perte du VAE (ELBO) : `L = BCE(reconstruction) + β · KL(q(z|x) || N(0, I))`.

## 1.3 Choix des hyperparamètres

Tous les choix sont faits sur la **perte de validation** (15 epochs pendant la recherche, 40 epochs avec early stopping pour l'entraînement final).

### Grille VAE (β = 1, batch = 128, Adam)

| lr | latent_dim | Val total | Val rec | Val KL | Remarque |
|---|---|---|---|---|---|
| **1e-3** | **16** | **103.31** | 83.60 | 19.71 | **Meilleur** |
| 1e-3 | 32 | 103.59 | 84.46 | 19.14 | Identique à dim 16 |
| 1e-4 | 16 | 114.44 | 93.76 | 20.68 | Trop lent |
| 1e-4 | 32 | 117.73 | 96.67 | 21.05 | Trop lent |
| 1e-2 | 32 | 132.27 | 121.11 | 11.16 | Instable |
| 1e-3 | 2 | 142.52 | 135.78 | 6.75 | Limité par la dimension 2 |
| 1e-4 | 2 | 156.87 | 151.34 | 5.53 | Lent et limité |
| 1e-2 | 2 | 183.28 | 180.89 | 2.49 | Médiocre |
| 1e-2 | 16 | 206.02 | 206.01 | 0.006 | **Effondrement postérieur** (KL ≈ 0) |

Conclusions :

- **lr = 1e-2 est instable** : un run s'effondre (le décodeur ignore z et produit l'image moyenne), les autres sont mauvais.
- **lr = 1e-4 est trop lent** : la perte baisse encore à l'epoch 15.
- **lr = 1e-3** donne les courbes les plus lisses et les meilleurs résultats.
- Passer de dim 2 à 16 améliore fortement la reconstruction (142.5 → 103.3), mais dim 32 n'apporte rien de plus : on retient **dim 16**, et **dim 2** pour la visualisation.

### Test de β (VAE dim 16, lr = 1e-3, 15 epochs)

La perte totale n'est pas comparable entre β (la fonction change). On compare reconstruction et KL séparément.

| β | Val rec | Val KL |
|---|---|---|
| 0.5 | 74.6 | 29.0 |
| **1** | 85.6 | 18.3 |
| 4 | 112.7 | 8.2 |

Quand β augmente, la KL baisse (moins d'information dans z) et la reconstruction se dégrade. **β = 1** est retenu (VAE standard, bon compromis).

### Adam contre SGD (VAE dim 16, 15 epochs)

| Optimiseur | Val total |
|---|---|
| **Adam** (lr 1e-3) | **103.92** |
| SGD (lr 1e-2, momentum 0.9, perte normalisée par le batch, gradient clipping 5.0) | 107.98 |

Adam est meilleur et converge plus vite, mais l'écart est faible quand SGD est bien réglé.

### Grille AE (MSE par pixel, 15 epochs)

| lr | dim 2 | dim 16 | dim 32 |
|---|---|---|---|
| 1e-2 | 0.0385 | 0.0140 | 0.0108 |
| **1e-3** | **0.0366** | **0.0090** | **0.0059** |
| 1e-4 | 0.0424 | 0.0148 | 0.0135 |

lr = 1e-3 est le meilleur pour chaque dimension. L'AE profite de dim 32 car aucune KL ne pénalise l'usage de l'espace latent. Pour une comparaison équitable avec le VAE, la dimension 16 est conservée pour les deux modèles.

### Configuration finale

> Adam, lr = 1e-3, batch = 128, β = 1, latent_dim = 16 (qualité) et 2 (visualisation), 40 epochs maximum, early stopping (patience 5, min_delta 0.1 pour le VAE), sauvegarde du meilleur modèle.

## 1.4 Entraînement final

| Modèle | Meilleure epoch | Val | Détail |
|---|---|---|---|
| VAE dim 16 | 31 | 101.35 | rec 82.6, KL 18.8 |
| VAE dim 2 | 35 | 139.08 | rec 132.1, KL 7.0 |
| AE dim 16 | 40 | MSE 0.00779 | pas d'early stopping |
| AE dim 2 | 40 | MSE 0.03475 | pas d'early stopping |

Train et validation restent proches (≈ 99 contre ≈ 101 pour le VAE dim 16) : pas de surapprentissage.

## 1.5 Évaluation sur le test set

Métrique commune : MSE par pixel. Pour le VAE, la reconstruction déterministe utilise `z = μ`.

| Modèle | Test MSE |
|---|---|
| AE dim 16 | **0.00769** |
| VAE dim 16 | 0.01206 |
| AE dim 2 | 0.03475 |
| VAE dim 2 | 0.03527 |

Détails du VAE : dim 16 → BCE 82.16, KL 18.73, MSE avec échantillonnage 0.01414 ; dim 2 → BCE 132.24, KL 6.99, MSE avec échantillonnage 0.03570.

Les valeurs de test sont très proches de celles de validation (0.00769 contre 0.00779 pour l'AE) : bonne généralisation.

## 1.6 Figures

| Figure | Fichier |
|---|---|
| Courbes de perte AE | `figures/ae_curves.png` |
| Courbes VAE (total, reconstruction, KL) | `figures/vae_curves.png` |
| Reconstructions (original / AE / VAE) | `figures/reconstructions.png` |
| Génération : VAE contre AE | `figures/generation.png` |
| Espace latent dim 2 (AE et VAE) | `figures/latent_2d.png` |
| Espace latent dim 16 (PCA et t-SNE) | `figures/latent_16d.png` |
| Grille de décodage du VAE dim 2 | `figures/manifold.png` |

## 1.7 Conclusions de la partie 1

1. **Reconstruction** : à dimension 16, l'AE reconstruit mieux (MSE 0.0077 contre 0.0121, soit environ 36 % d'erreur en moins), car il n'a pas de terme de régularisation. À dimension 2, l'écart est négligeable (0.0347 contre 0.0353) : c'est la capacité du goulot qui limite.
2. **KL divergence** : elle augmente rapidement au début puis se stabilise (≈ 18-19 en dim 16, ≈ 7 en dim 2). Le modèle « dépense » de la KL pour gagner en reconstruction jusqu'à un équilibre.
3. **Rôle de β** : il règle le compromis reconstruction / régularité de l'espace latent.
4. **Génération** : seul le VAE est un vrai modèle génératif. Son espace latent suit approximativement N(0, I), donc décoder `z ~ N(0, I)` donne des chiffres reconnaissables. Pour l'AE, rien ne contraint la distribution de z.
5. **Espace latent (dim 2)** : l'AE donne des clusters séparés mais irréguliers, avec des zones vides et une échelle arbitraire. Le VAE donne un nuage compact, centré, avec des transitions douces entre classes (visibles sur la grille de décodage).
6. **Limites** : une seule graine, MLP uniquement (pas de CNN), AE entraîné 40 epochs sans convergence complète.

---

# Partie 2 : GAN sur Abstract Art Gallery

## 2.1 Données

- Dataset : [Abstract Art Gallery (bryanb, Kaggle)](https://www.kaggle.com/datasets/bryanb/abstract-art-gallery), **2872 images** couleur.
- Prétraitement : redimensionnement en **64×64** (LANCZOS), flip horizontal aléatoire, normalisation dans **[-1, 1]** (sortie Tanh du générateur).
- Images préchargées en mémoire (~35 Mo). DataLoader : batch de 64, 44 batchs par epoch, `drop_last=True`.

## 2.2 Architecture (DCGAN)

**Générateur** (3.58 M paramètres) : bruit `z` de dimension 100 (100×1×1) → 4 convolutions transposées avec BatchNorm et ReLU (4 → 8 → 16 → 32) → convolution transposée finale 64×64×3 avec Tanh.

**Discriminateur** (2.77 M paramètres) : 4 convolutions stride 2 avec LeakyReLU(0.2) et BatchNorm (sauf la première) → convolution finale → un **logit** (pas de Sigmoid).

## 2.3 Perte, optimiseurs et hyperparamètres

| Élément | Valeur | Justification |
|---|---|---|
| Perte | `BCEWithLogitsLoss` | Perte du GAN original, plus stable numériquement |
| Optimiseur | Adam, lr = 2e-4, β = (0.5, 0.999) | Valeurs standard du DCGAN |
| Initialisation | N(0, 0.02) pour les convolutions | Standard DCGAN |
| Label smoothing | vrais = 0.9, faux = 0 | Évite un D trop sûr de lui (petit dataset) |
| Dimension de z | 100 | |
| Batch | 64 | |
| Epochs | 200 | |

Entraînement : à chaque batch, mise à jour de D (vrai → 0.9, faux → 0, avec `detach()`), puis de G (faux classés comme vrais). Un `fixed_noise` permet de suivre l'évolution du générateur, avec un checkpoint toutes les 10 epochs.

## 2.4 Résultats

### Test de validation du pipeline (3 epochs)

| Epoch | lossD | lossG | D(x) | D(G(z)) |
|---|---|---|---|---|
| 1 | 1.122 | 11.207 | 0.686 | 0.261 |
| 2 | 1.075 | 7.660 | 0.677 | 0.218 |
| 3 | 1.058 | 3.300 | 0.645 | 0.256 |

La lossG élevée à l'epoch 1 est normale (D repère vite les faux), elle redescend dès l'epoch 3. D reste légèrement en avance sans dominer.



Checkpoint retenu : `...` (choisi visuellement parmi les epochs 50, 100, 150, 200).

### Figures

| Figure | Fichier |
|---|---|
| Images réelles | `figures/real_samples.png` |
| Pertes G et D, D(x) et D(G(z)) | `figures/gan_curves.png` |
| Évolution des échantillons | `figures/evolution.png` |
| Réelles contre générées | `figures/real_vs_fake.png` |
| Plus proche voisin (vérification de non-mémorisation) | `figures/nearest.png` |
| Interpolation dans l'espace latent | `figures/interpolation.png` |



## 2.5 Note sur la « KL divergence » de l'énoncé

Un GAN n'a pas de terme KL (c'est propre au VAE). Pour l'évaluer, on trace les pertes de G et D et les probabilités D(x) et D(G(z)). Avec un discriminateur optimal, l'objectif du GAN original revient à minimiser la divergence de Jensen-Shannon entre la distribution des données et celle du générateur, mais elle n'est pas mesurée pendant l'entraînement.

## 2.6 Interprétation des courbes

| Observation | Signification |
|---|---|
| lossD ≈ 1 à 1.4, lossG ≈ 1 à 3, oscillations sans divergence | Entraînement sain |
| D(x) ≈ 0.6 à 0.8, D(G(z)) ≈ 0.2 à 0.4 | D légèrement en avance, normal |
| D(x) → 1, D(G(z)) → 0, lossD → 0 | D domine, G n'apprend plus |
| lossG → 0, images toutes similaires | Mode collapse |

Les pertes de G et D sont antagonistes : elles oscillent autour d'un équilibre et ne décroissent pas comme celle d'un AE. Elles ne mesurent donc pas la qualité des images, d'où l'évaluation visuelle (et le FID en option).

## 2.7 Conclusions de la partie 2 

2. **Qualité** : les images doivent reprendre la palette et le style abstrait, avec moins de netteté que les originales (64×64, DCGAN simple).
3. **Limites** : petit dataset (2872 images), faible résolution, une seule graine, pas de métrique objective sans FID.
4. **Améliorations** : DiffAugment / ADA, bruit sur les entrées de D, WGAN-GP ou spectral norm, StyleGAN2-ADA, résolution plus élevée.

---

# Comparaison globale

| | AE | VAE | GAN |
|---|---|---|---|
| Objectif | Reconstruire | Reconstruire + structurer l'espace latent | Générer des images réalistes |
| Perte | MSE | BCE + β·KL | Minimax (BCE, G contre D) |
| Génération | Non fiable | Oui | Oui |
| Qualité visuelle | Nette | Plus floue | Souvent plus nette, mais entraînement instable |
| Espace latent | Irrégulier | Continu, centré | Continu (interpolations) |
| Métrique | MSE | MSE, ELBO (rec + KL) | Courbes, inspection visuelle, FID |

## Reproduire les résultats

1. Ouvrir `notebook_part1_ae_vae.ipynb` et exécuter les cellules dans l'ordre (MNIST est téléchargé par `torchvision`).
2. Ouvrir `notebook_part2_gan.ipynb` sur Kaggle avec le dataset *Abstract Art Gallery* ajouté en Input et le GPU activé.
3. Régler `EPOCHS = 200`, puis exécuter l'entraînement, la sauvegarde finale et les cellules d'évaluation.

## Références

- Kingma & Welling, *Auto-Encoding Variational Bayes* (2014)
- Goodfellow et al., *Generative Adversarial Nets* (2014)
- Radford et al., *Unsupervised Representation Learning with Deep Convolutional GANs* (2015)
