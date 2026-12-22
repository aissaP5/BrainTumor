# Changelog

Toutes les modifications notables de **BrainTumor Lab 3D** sont documentées ici.

## [2.0.0] — 2026-12-22 (branche `fix/brain-tumor-reliability`)

### Sécurité (P0)
- Remplacement de `torch.load(..., weights_only=False)` par `weights_only=True` avec `map_location="cpu"` et validation stricte d'un `state_dict` de tenseurs (`backend/ml_pipeline.py`, `scripts/download_artifacts.py`).
- Ajout du manifeste centralisé `artifacts/artifacts_manifest.json` et du module `backend/artifact_manifest.py` (vérification taille + SHA-256 + installation atomique `.tmp` -> `os.replace`).
- Renforcement de la validation des images importées : `Image.MAX_IMAGE_PIXELS`, vérification format réel (`PNG`, `JPEG`, `BMP`, `TIFF`, `WEBP`), bornes dimensionnelles (`<= 8192 px`), garde-fous `cv2.error`, support 16 bits et transposition EXIF.

### Fiabilité ML, explicabilité et anatomie 3D (P1)
- Déclenchement de la localisation tumorale si **au moins un** des deux modèles (`ViT-Base` ou `ResNet50`) prédit une classe tumorale (`localization_trigger`).
- Correction du repli Grad-CAM ResNet50 : uniquement exécuté si ResNet50 lui-même prédit une tumeur, avec sa propre classe `resnet_pred.predicted_index` (`localization_reliable=False`).
- Suppression du faux plan `axial` à 100 % lorsque `plane_resnet50_best.pt` est absent : état explicite `plane="unknown"`, `plane_available=False`, `plane_confidence=0.0`, `p_vertical=None`.
- Ajout des indicateurs `target_matches_vit`, `target_matches_resnet` et avertissements de divergence dans `/api/explain` et `Lightbox2D`.
- Unification des bornes de rayon (`TUMOR_RADIUS_MIN=0.007`, `TUMOR_RADIUS_MAX=0.024`) entre `config.py`, `schemas.py`, `anatomy_mapper.py` et le prompt LLM.
- Correction de la validation géométrique 3D par nœud (`NODE_BOUNDS[mesh_node]`), correction du libellé lobe frontal gauche sur `+X`/`SM_Cerebrum_L.001`, moteur déterministe prioritaire sur le LLM, ajout de `projection_quality` (`unet_estimated`, `gradcam_approx`, `uncertain_anchor`, `none`).
- Rendu 3D honnête dans `Brain3DViewer.tsx` distinguant visuellement U-Net estimé, approximation Grad-CAM filaire et ancrage incertain (sans volume plein trompeur).

### Frontend, confidentialité et UX (P1)
- Deux seuils de triage binaire **strictement indépendants** dans `ModelCompare.tsx` (`vitThreshold`, `resnetThreshold`) avec mention explicite de provenance (`validated_on_val_split=false`).
- Mode LLM **`local` strictement par défaut**, même si des clés sont présentes dans `.env`. Consentement explicite et divulgation des données transmises (JSON structuré uniquement, jamais l'image) avant activation de Groq/Gemini.
- Implémentation de `ApiKeyModal.tsx` en mémoire vive React uniquement (aucun stockage `localStorage`/`sessionStorage`).
- Mode aveugle strict côté API et UI (`GET /api/samples` masque vérité terrain/catégorie par défaut, `POST /api/predict` avec `blind_mode=true` omet `ground_truth`, ajout de `GET /api/samples/{sample_id}/ground-truth` sur révélation explicite).
- Protection contre les réponses asynchrones obsolètes (séquences monotones), export JSON, rapport imprimable PDF (`@media print`) et historique local métadonnées uniquement (opt-in sans image).

### Reproductibilité, tests, CI et documentation (P2)
- `start.py` hors ligne par défaut (aucun `download_artifacts.py` ni `npm install` implicite ; options explicites `--download-brisc`, `--install-frontend`).
- Ajout de `scripts/audit_dataset.py` (chevauchements `group_id`, `md5`, `phash` exact et Hamming <= 4, détection de mélange `orig_split` et chemins absolus).
- Ajout de `scripts/evaluate_predictions.py` (métriques multi-classes 4-way, métriques binaires ROC-AUC/PR-AUC/Brier/ECE, matrices de confusion et reliability diagram).
- Ajout de la suite `pytest` (`tests/`), des tests frontend `vitest` + Testing Library, du workflow GitHub Actions `.github/workflows/ci.yml`, de `requirements-lock.txt`, `LICENSE`, `CONTRIBUTING.md` et refonte complète de `README.md`.

## [1.0.0] — Version initiale
- Prototype local FastAPI + React/Three.js avec ViT-Base, ResNet50, explainability et maillage Blender `human_brain.glb`.
