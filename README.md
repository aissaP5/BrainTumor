# BrainTumor Lab (suite unifiée BRISC 2025)

> **Prototype académique et pédagogique — Classification IRM cérébrale principale (`ViT-Base`). L'orientation (`plane_resnet50`), la segmentation (`U-Net`) et la projection 3D sont des ajouts pédagogiques complémentaires, hors usage clinique.**

## Modèles installés (`artifacts/artifacts_manifest.json`)

| Rôle | Fichier | Architecture | Statut |
|---|---|---|---|
| **Classification principale (4 classes)** | `artifacts/tumor_vit_base_best.pt` | `vit_base_patch16_224` (`0: glioma`, `1: meningioma`, `2: pituitary`, `3: notumor`) | **Requis — SHA-256 vérifié** |
| Orientation du plan (ajout optionnel) | `artifacts/plane_resnet50_best.pt` | `resnet50` (`0: axial`, `1: coronal`, `2: sagittal`) | Optionnel — SHA-256 vérifié |
| Segmentation 2D (ajout optionnel) | `artifacts/tumor_unet_best.pt` | `smp.Unet` + `resnet34` | Optionnel — SHA-256 vérifié |
| Métriques d'entraînement / test | `artifacts/brisc_unified_metrics.json` | JSON BRISC 2025 | Optionnel — SHA-256 vérifié |
| Maillage 3D pédagogique (ajout optionnel) | `artifacts/human_brain.glb` | glTF binary (10 nœuds nommés) | Optionnel — SHA-256 vérifié |

Les anciens modèles (`vit_base_best.pt`, `resnet50_best.pt`, anciens modèles BRISC, ancien split `masoudnickparvar`) ont été supprimés intégralement.

## Métriques BRISC 2025 (`artifacts/brisc_unified_metrics.json`)

- **Classification `tumor_vit_base_best.pt`** (`train: 4160`, `val: 909`, `test: 881`) :
  - `val_macro_f1`: `0.98857` | `test_accuracy`: `0.98751` | `test_macro_f1`: `0.98841` | `test_roc_auc_ovr`: `0.99843`
  - Binaire tumeur vs sain : `ROC-AUC = 1.0`, `AP = 1.0`, seuil standard `0.50` (`sens=1.0`, `spec=1.0`), seuil calibré `0.78567` (`sens=0.99574`, `spec=1.0`).
- **Orientation `plane_resnet50_best.pt`** (ajout) : `test_accuracy = 0.99773`, `test_macro_f1 = 0.99775`.
- **Segmentation `tumor_unet_best.pt`** (ajout) : `val_dice = 0.84226`, `test_dice = 0.84836`, `test_iou = 0.77442`.

## Interface centrée sur la classification

1. **Classification** *(onglet principal par défaut)* : verdict 4 classes, distribution softmax, aperçu IRM 224×224 (avec masque U-Net activable), simulateur de triage binaire (`0,50` / `0,7857`) et raccourci vers l'ajout 3D.
2. **Explicabilité 2D** : Token Grad-CAM ViT-Base, Attention Rollout (indépendant de la classe), masque U-Net (distinction stricte Grad-CAM ≠ segmentation).
3. **Orientation & 3D (`ajout`)** : module complémentaire regroupant la détection de plan, la télémétrie spatiale et le visualiseur Three.js `human_brain.glb`.

## Sécurité & confidentialité

- Chargement PyTorch exclusivement via `torch.load(..., map_location="cpu", weights_only=True)` + vérification SHA-256 (`artifacts_manifest.json`).
- Mode LLM **`local`** strictement par défaut ; clés API gérées **exclusivement côté serveur dans `.env`** (aucune saisie de clé dans le frontend).
- Mode aveugle strict par défaut (`GET /api/samples` masque vérité terrain et classe ; route séparée `GET /api/samples/{id}/ground-truth`).

## Commandes utiles

```powershell
# Démarrage local hors ligne (CPU-first)
python start.py

# Vérification d'intégrité des artefacts (SHA-256)
python scripts/download_artifacts.py --verify-only

# Tests backend
pytest -m "not models"
pytest -m models
python scripts/test_api.py

# Frontend
cd frontend
npm ci
npm run typecheck
npm test
npm run build
```
