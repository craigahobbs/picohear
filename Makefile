# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE


.PHONY: help
help:
	@echo 'usage: make [corpus|speech|people|testset|train|clean|superclean]'
	@echo '  corpus   - the pinned books'"'"' sentences and their phones (build/data/sentences.jsonl)'
	@echo '  speech   - the generated training speech: Phonon (Ollama), PicoVox, and macOS voices (build/data/speech/)'
	@echo '  people   - people'"'"'s training speech: LibriSpeech train-clean-100 and dev-clean (build/data/people/ - macOS)'
	@echo '  testset  - the test sets: macOS voices and people (LibriSpeech), never trained on (build/data/test/ - macOS)'
	@echo '  train    - train the phone network (build/train/run)'


node_modules: package.json
	npm install
	touch $@


# The training environment - build/venv-train from train/requirements.txt
PYTHON_VENV ?= python3

build/venv-train.build: train/requirements.txt
	rm -rf build/venv-train
	$(PYTHON_VENV) -m venv build/venv-train
	build/venv-train/bin/pip -q install --upgrade pip
	build/venv-train/bin/pip -q install -r train/requirements.txt
	touch $@


# The data
.PHONY: corpus speech people testset
corpus: build/data/sentences.jsonl
build/data/sentences.jsonl: tools/corpus.js train/data/books.json node_modules
	mkdir -p build/data
	node tools/corpus.js $@

speech: build/data/sentences.jsonl node_modules
	node tools/speech.js build/data/sentences.jsonl build/data/speech $(SPEECH_ARGS)

people: node_modules
	node tools/people.js build/data/people

testset: build/data/sentences.jsonl node_modules
	node tools/testset.js build/data/sentences.jsonl build/data/test


# The training
TRAIN_DIR ?= build/train
TRAIN_ARGS ?=
TRAIN_PYTHON := env PYTHONPATH=$(CURDIR)/train/src build/venv-train/bin/python -B

.PHONY: train
train: build/venv-train.build
	$(TRAIN_PYTHON) -m picohear_train.train build/data/speech/clips.jsonl build/data/test/clips.jsonl $(TRAIN_DIR)/run \
		--people build/data/people/clips.jsonl $(TRAIN_ARGS)


# make clean keeps the data (build/data - hours of speech); make superclean removes it, and the downloads, too
.PHONY: clean superclean
clean:
	rm -rf build/train build/smoke build/venv-train build/venv-train.build node_modules package-lock.json

superclean: clean
	rm -rf build downloads
