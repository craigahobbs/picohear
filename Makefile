# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE


# Download javascript-build
JAVASCRIPT_BUILD_DIR ?= ../javascript-build
define WGET
ifeq '$$(wildcard $(notdir $(1)))' ''
$$(info Downloading $(notdir $(1)))
$$(shell [ -f $(JAVASCRIPT_BUILD_DIR)/$(notdir $(1)) ] && cp $(JAVASCRIPT_BUILD_DIR)/$(notdir $(1)) . || $(call WGET_CMD, $(1)))
endif
endef
WGET_CMD = if command -v wget >/dev/null 2>&1; then wget -q -c $(1); else curl -f -Os $(1); fi
$(eval $(call WGET, https://craigahobbs.github.io/javascript-build/Makefile.base))
$(eval $(call WGET, https://craigahobbs.github.io/javascript-build/jsdoc.json))


# Include javascript-build
include Makefile.base


# The development tools are linted and covered, too
LINT_ARGS := $(LINT_ARGS) tools/
COVER_ARGS := $(COVER_ARGS) --test-coverage-include='tools/**'


# The training package (train/ - a python-build package, picohear_train): make commit runs its gate too (its unit tests,
# pylint, and 100% branch coverage), and make clean and superclean clean it
.PHONY: commit-train
commit: commit-train
commit-train:
	$(MAKE) -C train commit


# make clean removes build/ (javascript-build's) and the downloaded javascript-build files
clean:
	rm -rf Makefile.base jsdoc.json
	$(MAKE) -C train clean


# make superclean also removes the downloads (downloads/ - the pinned books, LibriSpeech, and the data) - not the training's
# runs and the everyday sentences (runs/)
superclean:
	rm -rf downloads
	$(MAKE) -C train superclean


# make help - javascript-build's usage, and the data and the training
help:
	@echo
	@echo 'The data, the training, and the package'"'"'s model:'
	@echo '  make corpus     the pinned books'"'"' sentences and their phones ($(DATA_DIR)/sentences.jsonl)'
	@echo '  make everyday   today'"'"'s sentences, a local model'"'"'s (Ollama) and people'"'"'s ($(EVERYDAY_DIR)/sentences.jsonl)'
	@echo '  make speech     the generated training speech: Phonon (Ollama), PicoVox, and Kokoro ($(DATA_DIR)/speech/)'
	@echo '  make people     people'"'"'s training speech: LibriSpeech train-clean-100 and dev-clean ($(DATA_DIR)/people/ - macOS)'
	@echo '  make testset    the test sets: macOS voices and people (LibriSpeech), never trained on ($(DATA_DIR)/test/ - macOS)'
	@echo '  make train      train the phone network ($(TRAIN_DIR)/run)'
	@echo '  make tune       fine-tune it, when the speech has changed ($(TRAIN_DIR)/everyday)'
	@echo '  make quantize   fine-tune it with its weights quantized ($(TRAIN_DIR)/everyday-quantized - BITS, default 4)'
	@echo '  make export     the quantized network, for the package (lib/models/networkModel.js - build/model/picohear.safetensors)'
	@echo '  make words      the words and language model, for the package (lib/models/wordModel.js - build/model/words.bin)'


# The data - hours of speech, outside build/ so make clean keeps it (make superclean removes it)
DATA_DIR ?= downloads/data

.PHONY: corpus everyday speech people testset
corpus: $(DATA_DIR)/sentences.jsonl
# (build/npm.build is order-only: an npm install doesn't redo the data)
$(DATA_DIR)/sentences.jsonl: tools/corpus.js train/data/books.json | build/npm.build
	mkdir -p $(DATA_DIR)
	$(NODE_SHELL) node tools/corpus.js $@

# (the everyday sentences take hours, and aren't the same when made again - so they're made once, if there are none, and are
# in runs/, which no target removes)
EVERYDAY_DIR ?= runs/everyday-text
everyday: $(EVERYDAY_DIR)/sentences.jsonl
$(EVERYDAY_DIR)/sentences.jsonl: | build/npm.build
	node tools/everyday.js $(EVERYDAY_DIR)

# (everyday, speech, people, and testset use the system's Node - Ollama, and macOS's audio tools and (to measure) its voices)
SPEECH_ARGS ?= --fragments=200 --fillers=60 --replies=72 --everyday=200
speech: $(DATA_DIR)/sentences.jsonl $(EVERYDAY_DIR)/sentences.jsonl build/npm.build build/speech.build
	node tools/speech.js $(DATA_DIR)/sentences.jsonl $(DATA_DIR)/speech $(EVERYDAY_DIR)/sentences.jsonl $(SPEECH_ARGS)

# ONNX Runtime (MIT), for Kokoro's voices - only to make the speech, so not a development dependency
build/speech.build:
	mkdir -p build/speech
	echo '{"private": true}' > build/speech/package.json
	cd build/speech && npm install --no-audit --no-fund onnxruntime-node@1.31.1
	touch $@

people: build/npm.build
	node tools/people.js $(DATA_DIR)/people

testset: $(DATA_DIR)/sentences.jsonl build/npm.build
	node tools/testset.js $(DATA_DIR)/sentences.jsonl $(DATA_DIR)/test


# The training environment - build/venv-train from train/requirements.txt
PYTHON_VENV ?= python3

build/venv-train.build: train/requirements.txt
	rm -rf build/venv-train
	$(PYTHON_VENV) -m venv build/venv-train
	build/venv-train/bin/pip -q install --upgrade pip
	build/venv-train/bin/pip -q install -r train/requirements.txt
	touch $@


# The training - its runs (hours of training, and not the same bit for bit when made again) are in runs/, which no target
# removes: remove a run by hand
TRAIN_DIR ?= runs
TRAIN_ARGS ?= --epochs 40 --channels 384 --dilations 1,2,4,1,2,4,1,2,4,1,2 --rate 0.006 --average 0.9995 $(SHORT_ARGS)
SHORT_ARGS ?= --short-averages 0.5
BITS ?= 4
TRAIN_PYTHON := env PYTHONPATH=$(CURDIR)/train/src build/venv-train/bin/python -B

.PHONY: train
train: build/venv-train.build
	$(TRAIN_PYTHON) -m picohear_train.train $(DATA_DIR)/speech/clips.jsonl $(DATA_DIR)/test/clips.jsonl $(TRAIN_DIR)/run \
		--people $(DATA_DIR)/people/clips.jsonl $(TRAIN_ARGS)

# (runs/run heard the speech before its everyday clips - runs/everyday is that network, tuned on all of it)
.PHONY: tune
tune: build/venv-train.build
	$(TRAIN_PYTHON) -m picohear_train.train $(DATA_DIR)/speech/clips.jsonl $(DATA_DIR)/test/clips.jsonl $(TRAIN_DIR)/everyday \
		--people $(DATA_DIR)/people/clips.jsonl --init $(TRAIN_DIR)/run/best.pt --epochs 10 --rate 0.002 --average 0.9995 \
		$(SHORT_ARGS)

.PHONY: quantize
quantize: build/venv-train.build
	$(TRAIN_PYTHON) -m picohear_train.train $(DATA_DIR)/speech/clips.jsonl $(DATA_DIR)/test/clips.jsonl \
		$(TRAIN_DIR)/everyday-quantized --people $(DATA_DIR)/people/clips.jsonl --init $(TRAIN_DIR)/everyday/best.pt \
		--bits $(BITS) --epochs 3 --rate 0.0005 $(SHORT_ARGS)


# The package's model: the exported network, and the words and language model - their files in build/model/, and the
# modules the package imports (lib/models/ - tools/modelModule.js)
.PHONY: export words
export: build/venv-train.build | build/npm.build
	mkdir -p build/model
	$(TRAIN_PYTHON) -m picohear_train.export $(TRAIN_DIR)/everyday-quantized/best.pt build/model/picohear.safetensors --bits $(BITS)
	$(NODE_SHELL) node tools/modelModule.js build/model/picohear.safetensors lib/models/networkModel.js networkModel \
		"PicoHear's network (lib/model.js's Hearer) - its safetensors file (train/'s export, make export), as base64"

words: lib/models/wordModel.js
lib/models/wordModel.js: $(DATA_DIR)/sentences.jsonl $(EVERYDAY_DIR)/sentences.jsonl tools/words.js tools/fillers.js \
		tools/librispeech.js tools/modelModule.js lib/words.js lib/decoder.js | build/npm.build
	mkdir -p build/model
	$(NODE_SHELL) node tools/words.js $(DATA_DIR)/sentences.jsonl build/model/words.bin \
		--everyday=$(EVERYDAY_DIR)/sentences.jsonl
	$(NODE_SHELL) node tools/modelModule.js build/model/words.bin $@ wordModel \
		"PicoHear's words and language model (lib/words.js's parseWords) - its word file (tools/words.js, make words), as base64"
