# Digital Image Forgery Detection

Flask web version of the SIFT-based copy-move feature matching project. Matches are review indicators, not proof of forgery.

## Run locally
1. Install Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Install packages: `pip install -r requirements.txt`
4. Run: `python app.py`
5. Open http://127.0.0.1:5000

## Deploy on Render
- Push this folder to its own GitHub repository.
- Create a Render Web Service connected to that repository.
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`
- Set `SECRET_KEY` as an environment variable in Render.
- For projects using SQLite, note that a free/ephemeral service filesystem may not be persistent. Use a persistent disk or managed database if records must survive redeployments.

## Notes
This is an educational project. Review the limitations and test all functions before public use.
