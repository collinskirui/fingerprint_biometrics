# Bloodgroup Detector (Django) - Project Skeleton

This repository contains a production-ready Django skeleton for a fingerprint-based blood group detection web app.

## What's included
- Django project `bloodgroup_project` and app `detector`
- Templates for Home, Methodology, Dataset, Result
- Static folder with basic CSS
- `detector/views.py` loads a model from `models/best_model.h5` and labels from `models/labels.json` if present.
- `model_train.py` (script) provided to train a Keras model using your dataset.
- `requirements.txt`, `Procfile`, `Dockerfile` examples.

## How to use
1. Create virtualenv and install requirements:
   ```
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Place your dataset in `data/` with subfolders for each class (e.g. `data/O+`, `data/A+`, ...).

3. Train a model or download a pretrained model and put it into `models/best_model.h5`.
   Also place `models/labels.json` that maps label->index, e.g. `{"O+":6, "A+":0, ...}`

4. Collect static files and run migrations:
   ```
   python manage.py migrate
   python manage.py collectstatic
   ```

5. Run the app:
   ```
   DJANGO_DEBUG=True DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost python manage.py runserver
   ```

## Production notes
- Set `DJANGO_SECRET_KEY`, `DJANGO_DEBUG=False`, and proper `DJANGO_ALLOWED_HOSTS`.
- Use Gunicorn and a reverse proxy (nginx). A sample `Procfile` is included.
- WhiteNoise is configured to serve static files (suitable for simple deployments).

## Model training
A `model_train.py` script is included for reference. For best results use transfer learning (MobileNetV2, EfficientNet) and GPU-enabled training.

## Kaggle dataset
The original dataset used may be found on Kaggle (you must download it yourself): `https://www.kaggle.com/datasets/abhiramshibaraya/fingerprint-based-blood-group-detection`


UI Update: Pixel-accurate homepage illustration (hero.svg) added to /static/images/. Updated templates and CSS to match screenshots.
