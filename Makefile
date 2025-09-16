install:
	python -m pip install -e ".[train,app,analysis,test]"

test:
	pytest

train:
	python scripts/train_bridge.py

evaluate:
	python scripts/evaluate_bridge.py

app:
	python app/gradio_app.py
