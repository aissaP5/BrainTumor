# BrainTumor Lab 3D

> **Prototype académique et pédagogique — Estimation 3D illustrative depuis une coupe IRM 2D unique. Ne constitue en aucun cas un dispositif médical ni un outil de diagnostic clinique.**

---

## 1. Présentation du projet

**BrainTumor Lab 3D** est une application web locale, **CPU-first** (avec CUDA optionnel) et **hors ligne par défaut**, permettant d'explorer de bout en bout une chaîne de Computer Vision appliquée aux coupes IRM cérébrales :

- Classification comparative en 4 classes : **ViT-Base** (`vit_base_patch16_224`) vs **ResNet50**.
- Estimation optionnelle du plan de coupe IRM (**Axiale / Coronale / Sagittale**) via `plane_resnet50_best.pt` — avec état explicite **`unknown`** si le modèle manque (zéro confiance axiale artificielle).
- Segmentation tumorale 2D optionnelle (**U-Net ResNet34**) avec distinction visuelle stricte entre masque U-Net et repli **Grad-CAM ResNet50** (réservé à la propre prédiction tumorale de ResNet50).
- Explicabilité multi-méthodes : **Grad-CAM ResNet50**, **Token Grad-CAM ViT-Base**, **Attention Rollout ViT-Base** (indépendant de la classe).
- Projection anatomique 3D **déterministe** sur le maillage Blender `artifacts/human_brain.glb` (10 nœuds nommés conservés), avec enrichissement textuel optionnel (**Groq** / **Gemini**) désactivé par défaut et protégé par consentement explicite.
- Export JSON structuré, rapport imprimable PDF (`window.print()`) et historique local métadonnées uniquement (opt-in, sans image).

## 2. Objectifs académiques

- Comparer concrètement un **Vision Transformer** et un **CNN résiduel** sur les mêmes coupes IRM recadrées (`224×224`).
- Rendre visibles les **désaccords inter-modèles** et imposer une revue humaine explicite.
- Illustrer la différence entre **classification**, **segmentation**, **cartes d'attention (Grad-CAM / Rollout)** et **projection pédagogique 2D → 3D**.
- Garantir la **reproductibilité**, la **sécurité de chargement PyTorch (`weights_only=True`)**, l'absence de fuite connue entre splits et la confidentialité locale.

## 3. Architecture

```mermaid
flowchart LR
  subgraph Client["Frontend React 18 + TypeScript + Vite"]
    UI["App.tsx (mode local & aveugle par défaut)"]
    KEY["ApiKeyModal (mémoire React uniquement)"]
    VIEW2D["Lightbox2D (U-Net vs Grad-CAM ≠ masque)"]
    CMP["ModelCompare (2 seuils indépendants)"]
    VIEW3D["Brain3DViewer (Three.js + human_brain.glb)"]
  end

  subgraph API["Backend FastAPI (127.0.0.1:8000)"]
    MAIN["main.py (routes REST + SPA)"]
    GAL["gallery_index.py (blind-safe + anti traversal)"]
    PIPE["ml_pipeline.py (weights_only=True + SHA-256)"]
    EXP["explainability.py (Grad-CAM / Rollout)"]
    MAP["anatomy_mapper.py (déterministe, bornes par nœud)"]
    LLM["llm_3d_service.py (local par défaut / Groq / Gemini opt-in)"]
  end

  subgraph Assets["Artefacts locaux (artifacts/)"]
    MAN["artifacts_manifest.json"]
    PTS["vit_base_best.pt & resnet50_best.pt"]
    BRISC["plane_resnet50 / tumor_unet (optionnels)"]
    GLB["human_brain.glb"]
  end

  UI --> MAIN
  KEY -. "X-LLM-API-Key (éphémère)" .-> MAIN
  MAIN --> GAL
  MAIN --> PIPE
  MAIN --> EXP
  MAIN --> LLM
  LLM --> MAP
  PIPE --> MAN
  PIPE --> PTS
  PIPE --> BRISC
  MAIN --> GLB
  MAIN --> VIEW2D
  MAIN --> CMP
  MAIN --> VIEW3D
```

## 4. Diagramme du pipeline ML

```mermaid
flowchart TD
  A["Image IRM importée / galerie"] --> B["decode_image_bytes (format réel, <=8192 px, <=25 Mpx, 16-bit, EXIF)"]
  B --> C["crop_black_borders (seuil 12, marge 4)"]
  C --> D["Redimensionnement 224x224 + ImageNet"]
  C --> E["Letterbox 224x224 + ImageNet"]
  D --> F["ViT-Base (4 classes)"]
  D --> G["ResNet50 (4 classes)"]
  E --> H{"plane_resnet50 présent ?"}
  H -- Oui --> I["Plan : axial / coronal / sagittal"]
  H -- Non --> J["Plan : unknown (conf=0.0)"]
  E --> K{"Au moins un modèle prédit tumeur ?"}
  K -- Non --> L["localization_source = none"]
  K -- Oui --> M{"U-Net présent ?"}
  M -- Oui --> N["Masque U-Net (0.50 puis 0.20)"]
  M -- Non --> O{"ResNet50 prédit tumeur ?"}
  O -- Oui --> P["Repli Grad-CAM ResNet50 (sa propre classe, fiable=False)"]
  O -- Non --> L
  F & G & I & J & N & P & L --> Q["SpatialJSON + AnatomyMapper déterministe (NODE_BOUNDS)"]
```

## 5. Description des modèles

| Modèle | Fichier | Architecture | Rôle | Statut local |
|---|---|---|---|---|
| ViT-Base | `artifacts/vit_base_best.pt` | `vit_base_patch16_224` (`timm`) | Classification 4 classes (`glioma`, `meningioma`, `notumor`, `pituitary`) | Requis — SHA-256 vérifié |
| ResNet50 | `artifacts/resnet50_best.pt` | `resnet50` (`timm`) | Classification 4 classes | Requis — SHA-256 vérifié |
| Plane ResNet50 | `artifacts/plane_resnet50_best.pt` | `resnet50` (3 classes) | Plan de coupe (`axial`, `coronal`, `sagittal`) | Optionnel (Google Drive HTTP 401) |
| Tumor U-Net | `artifacts/tumor_unet_best.pt` | `U-Net` + encodeur `resnet34` (`smp`) | Segmentation binaire 2D | Optionnel (Google Drive HTTP 401) |

## 6. Description des datasets

- **Classification (4 classes)** : `masoudnickparvar/brain-tumor-mri-dataset` (cache `kagglehub` v2).
  - Audit local (`artifacts/dataset_split_clean.csv`, exécuté via `scripts/audit_dataset.py`) : **7 013** lignes (`train: 5 094`, `val: 908`, `test: 1 011`).
  - Chevauchements inter-splits : `0` sur `group_id`, `0` sur `md5`, `0` sur `phash` exact, `0` sur `phash` proche (distance de Hamming `<= 4`).
  - **Avertissement majeur** : le split `test` mélange **214** images issues de l'ancien dossier `Testing/` et **797** images issues de l'ancien dossier `Training/`. Ces scores ne doivent **jamais** être présentés comme ceux du jeu de test officiel Kaggle.
  - **Chemins machine** : les 7 013 lignes de `filepath` dans `dataset_split_clean.csv` contiennent des chemins absolus hérités de l'environnement d'entraînement. `artifacts/demo_samples/manifest.json` utilise uniquement des noms relatifs portables.
  - **Limitation patient** : le dataset public ne fournit aucun identifiant patient clinique ; `group_id` réduit le risque de fuite sans garantir une séparation stricte par patient.
- **Plan de coupe & segmentation** : `briscdataset/brisc2025` (cache `kagglehub` v6).

## 7. Installation Windows (PowerShell)

```powershell
cd braintumor-lab-3d
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-lock.txt   # ou requirements.txt pour les plages compatibles

cd frontend
npm ci
npm run build
cd ..
```

## 8. Installation Linux / macOS

```bash
cd braintumor-lab-3d
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-lock.txt   # ou requirements.txt

cd frontend
npm ci
npm run build
cd ..
```

## 9. Gestion des checkpoints et intégrité

Tous les artefacts sont décrits dans [`artifacts/artifacts_manifest.json`](artifacts/artifacts_manifest.json) et validés par [`backend/artifact_manifest.py`](backend/artifact_manifest.py) :

- Chargement exclusivement via `torch.load(..., map_location="cpu", weights_only=True)` + validation d'un `state_dict` purement tensoriel.
- Vérification de la **taille exacte** et du **SHA-256** avant chargement (variable `VERIFY_ARTIFACT_SHA256=1` par défaut).
- Installation atomique via fichier `.tmp` puis `os.replace`.
- Vérification hors ligne sans réseau :

```powershell
python scripts/download_artifacts.py --verify-only
```

## 10. Téléchargement des modèles

Les modèles diagnostiques (`vit_base_best.pt`, `resnet50_best.pt`) et le maillage `human_brain.glb` doivent être placés dans `artifacts/`.
Les modèles BRISC 2025 (`plane_resnet50_best.pt`, `tumor_unet_best.pt`, `brisc_metrics.json`) ne sont **jamais téléchargés implicitement** au lancement. Pour tenter un téléchargement explicite :

```powershell
python scripts/download_artifacts.py
# ou via le lanceur :
python start.py --download-brisc
```

> Si le dossier Google Drive retourne **HTTP 401**, l'application reste pleinement utilisable avec les 2 classificateurs : le plan est déclaré `unknown`, aucune confiance axiale artificielle n'est injectée, et le repli Grad-CAM ResNet50 s'active uniquement quand ResNet50 prédit une classe tumorale.

## 11. Configuration des LLM (optionnel)

Copiez `.env.example` vers `.env` :

```powershell
Copy-Item .env.example .env
```

Variables utiles :

| Variable | Défaut | Description |
|---|---|---|
| `LLM_PROVIDER` | `local` | Mode côté serveur (le frontend impose toujours `local` au chargement) |
| `GROQ_API_KEY` | *(vide)* | Clé Groq optionnelle (jamais exposée au frontend) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Modèle Groq compatible |
| `GEMINI_API_KEY` | *(vide)* | Clé Gemini optionnelle |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Modèle Gemini |
| `VERIFY_ARTIFACT_SHA256` | `1` | Active la vérification SHA-256 au chargement |
| `MAX_UPLOAD_MB` | `15` | Taille maximale des images importées (1..50 Mo) |

Les clés API sont configurées **exclusivement côté serveur dans `.env`** (aucun champ de saisie de clé dans le frontend).

## 12. Lancement

```powershell
python start.py
```

Comportement par défaut : **100 % hors ligne**, **CPU-first** (CUDA détecté automatiquement si présent), **aucun `npm install` ni téléchargement Google Drive implicite**.

Options explicites :
- `--download-brisc` : tente le téléchargement Google Drive BRISC.
- `--install-frontend` : exécute `npm ci` si `frontend/node_modules` manque.
- `--rebuild-frontend` : force `npm run build`.
- `--no-browser --port 8000` : mode serveur seul.

Ouvrez ensuite `http://127.0.0.1:8000` (et documentation API interactive OpenAPI sur `http://127.0.0.1:8000/docs`).

## 13. API REST

| Route | Méthode | Rôle |
|---|---|---|
| `/api/health` | `GET` | État matériel, modèles chargés, artefacts manquants, seuils & note de parité |
| `/api/artifacts/status` | `GET` | État de présence/taille/SHA-256 déclaré selon `artifacts_manifest.json` |
| `/api/samples?include_truth=false` | `GET` | Galerie test (masque `category`/`ground_truth`/`filename` par défaut) |
| `/api/samples/{id}/ground-truth` | `GET` | Révélation explicite de la vérité terrain d'une coupe |
| `/api/samples/{id}/image` | `GET` | Image brute d'un échantillon validé (anti path-traversal) |
| `/api/predict` | `POST` | Inférence 2D + spatial JSON + annotation 3D (`blind_mode` supporté) |
| `/api/explain` | `POST` | Grad-CAM ResNet50, Token Grad-CAM ViT et Attention Rollout (`target_matches_*`) |
| `/api/remap-3d` | `POST` | Régénération de l'annotation 3D avec fournisseur choisi (`X-LLM-API-Key` optionnel) |
| `/api/brain-model` | `GET` | Sert le fichier binaire `artifacts/human_brain.glb` |

## 14. Structure du projet

```text
braintumor-lab-3d/
├── .env.example
├── .github/workflows/ci.yml
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── pytest.ini
├── requirements.txt
├── requirements-lock.txt
├── start.py
├── artifacts/
│   ├── artifacts_manifest.json
│   ├── human_brain.glb
│   ├── dataset_split_clean.csv
│   ├── test_predictions.csv
│   ├── demo_samples/
│   └── reports/                 # Rapports générés par audit_dataset.py / evaluate_predictions.py
├── backend/
│   ├── artifact_manifest.py
│   ├── config.py
│   ├── schemas.py
│   ├── anatomy_mapper.py
│   ├── explainability.py
│   ├── ml_pipeline.py
│   ├── llm_3d_service.py
│   ├── gallery_index.py
│   └── main.py
├── scripts/
│   ├── audit_dataset.py
│   ├── download_artifacts.py
│   ├── evaluate_predictions.py
│   ├── prepare_samples.py
│   └── test_api.py
├── tests/
│   ├── conftest.py
│   ├── test_anatomy_and_llm.py
│   ├── test_api_and_gallery.py
│   └── test_security_and_ml.py
└── frontend/
    ├── package.json
    ├── vitest.config.ts
    └── src/
        ├── App.tsx
        ├── App.css
        ├── api.ts
        ├── types.ts
        ├── components/
        │   ├── ApiKeyModal.tsx
        │   ├── Brain3DViewer.tsx
        │   ├── ErrorBoundary.tsx
        │   ├── Lightbox2D.tsx
        │   └── ModelCompare.tsx
        └── __tests__/components.test.tsx
```

## 15. Tests

```powershell
# Tests backend autonomes (sans checkpoints externes)
pytest -m "not models"

# Test d'intégration avec checkpoints locaux (si présents)
pytest -m models

# Smoke tests API & clamping géométrique
python scripts/test_api.py

# Audit dataset & métriques sur test_predictions.csv
python scripts/audit_dataset.py
python scripts/evaluate_predictions.py

# Frontend
cd frontend
npm run typecheck
npm test
npm run build
```

## 16. Métriques (split `test_clean`, `n = 1 011`)

Résultats reproduits directement depuis `artifacts/test_predictions.csv` via `python scripts/evaluate_predictions.py` (exportés dans `artifacts/reports/`) :

| Modèle | Accuracy (4 classes) | Macro F1 | Weighted F1 | ROC-AUC (binaire) | PR-AUC (binaire) | Brier (binaire) | ECE 10 bins (binaire) |
|---|---|---|---|---|---|---|---|
| **ViT-Base** | `0.9891` | `0.9897` | `0.9891` | `1.0000` | `1.0000` | `0.0024` | `0.0210` |
| **ResNet50** | `0.9703` | `0.9720` | `0.9703` | `0.9999` | `1.0000` | `0.0052` | `0.0313` |

Graphiques générés localement :
- `artifacts/reports/confusion_matrices.png`
- `artifacts/reports/reliability_diagram_binary.png`

> **Attention** : `val_predictions.csv` n'étant pas présent dans le dépôt, les seuils `0.3572` (ResNet50) et `0.6930` (ViT-Base) sont signalés comme **`validated_on_val_split = false`** et ne doivent jamais être ré-optimisés sur `test_predictions.csv`. Les probabilités 4 classes n'étant pas stockées dans ce CSV, seuls les scores binaires (`P(Tumeur) = 1 - P(Sain)`) sont évalués en ROC-AUC/PR-AUC/Brier/ECE.

## 17. Limites scientifiques

- **Coupe 2D unique** : la vue 3D est une *projection pédagogique* sur un atlas générique (`human_brain.glb`), **jamais** une reconstruction volumétrique patient-spécifique.
- **Grad-CAM ≠ segmentation** : une heatmap de gradients met en évidence les régions influençant un logit, sans délimiter les contours tumoraux réels.
- **Parité d'entraînement non prouvée** : les scripts d'entraînement originaux ne sont pas présents dans le dépôt ; le prétraitement d'inférence est audité et documenté mais ne peut être prouvé identique bit-à-bit sans le code source d'entraînement.
- **Probabilités softmax** : non calibrées cliniquement.
- **Modèles BRISC absents** : tant que `plane_resnet50_best.pt` et `tumor_unet_best.pt` ne sont pas fournis localement, le plan reste `unknown` et aucune segmentation U-Net n'est disponible.

## 18. Confidentialité

- Mode **LLM `local`** activé strictement par défaut, même si `.env` contient une clé API.
- Toute activation de **Groq** ou **Gemini** requiert une confirmation explicite affichant la nature des données transmises : **JSON spatial structuré uniquement — jamais l'image IRM brute**.
- Les clés API (`GROQ_API_KEY`, `GEMINI_API_KEY`) restent exclusivement côté serveur dans `.env` (jamais exposées ni saisies dans le frontend, jamais journalisées).
- L'historique local optionnel ne stocke aucune image et exige un consentement explicite.

## 19. Références scientifiques

- Dosovitskiy, A. et al. (2020/2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021 (arXiv:2010.11929).
- He, K., Zhang, X., Ren, S., Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016 (arXiv:1512.03385).
- Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015 (arXiv:1505.04597).
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017 (arXiv:1610.02391).
- Abnar, S., Zuidema, W. (2020). *Quantifying Attention Flow in Transformers*. ACL 2020 (arXiv:2005.00928).

## 20. Captures d'écran

Aucune capture statique n'est intégrée à ce dépôt pour éviter des visuels obsolètes. Après lancement local (`python start.py`), ouvrez `http://127.0.0.1:8000` pour explorer les vues **Cerveau 3D & Anatomie**, **Inspection 2D & Explicabilité** et **Modèle 3D + IRM**.
