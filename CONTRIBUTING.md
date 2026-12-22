# Contribuer à BrainTumor Lab 3D

Merci de respecter les principes de fiabilité scientifique, de sécurité locale et de confidentialité décrits ci-dessous avant d'ouvrir une Pull Request.

## Principes non négociables
1. **Prototype académique uniquement** : ne présentez jamais l'application ni ses probabilités softmax comme un dispositif médical ou une prédiction clinique certifiée.
2. **Sécurité PyTorch** : tout chargement de checkpoint doit passer par `weights_only=True`, `map_location="cpu"` et la vérification du manifeste `artifacts/artifacts_manifest.json`.
3. **Confidentialité** : ne commitez jamais `.env`, de clés API (`gsk_...`, `AIza...`), ni de poids `*.pt`. Ne transmettez jamais d'images IRM brutes à un fournisseur LLM externe.
4. **Honnêteté scientifique** :
   - Ne fabriquez ni checkpoints, ni métriques, ni probabilités multi-classes manquantes.
   - Ne présentez pas une carte Grad-CAM comme un masque de segmentation.
   - Ne présentez pas une projection 2D -> 3D sur coupe unique comme une reconstruction volumétrique.
   - Ne calibrez jamais de seuils sur le jeu de test.

## Flux de travail local

```powershell
# 1. Créer une branche dédiée
git checkout -b fix/ma-correction

# 2. Vérifications backend (sans checkpoints requis)
pytest -m "not models"
python scripts/test_api.py

# 3. Vérifications frontend
cd frontend
npm ci
npm run typecheck
npm test
npm run build
```

## Ajouter ou mettre à jour un artefact
1. Calculez son empreinte SHA-256 réelle et sa taille exacte en octets.
2. Mettez à jour `artifacts/artifacts_manifest.json`.
3. Vérifiez avec `python scripts/download_artifacts.py --verify-only`.
