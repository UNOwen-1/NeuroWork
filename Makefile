CXX := g++
CXXFLAGS := -Wall -std=c++17 -O2 -Iinclude
LDFLAGS := -pthread

BUILD_DIR := build/make
OBJ_DIR := $(BUILD_DIR)/obj
BIN_DIR := $(BUILD_DIR)/bin

ifeq ($(OS),Windows_NT)
	EXE := .exe
	MKDIR = if not exist "$(subst /,\,$(dir $@))" mkdir "$(subst /,\,$(dir $@))"
	RMDIR = if exist "$(subst /,\,$(BUILD_DIR))" rmdir /s /q "$(subst /,\,$(BUILD_DIR))"
	RUN_SEP = &&
	RUN_PATH = $(subst /,\,$(1))
else
	EXE :=
	MKDIR = mkdir -p $(dir $@)
	RMDIR = rm -rf $(BUILD_DIR)
	RUN_SEP = ;
	RUN_PATH = $(1)
endif

LIB_SRCS := \
	src/datos/cargador_csv.cpp \
	src/neural_network/capa_densa.cpp \
	src/neural_network/capa_activacion.cpp \
	src/neural_network/red_neuronal.cpp \
	src/trainer/perdida.cpp \
	src/trainer/optimizador.cpp \
	src/trainer/ejecutor_secuencial.cpp \
	src/trainer/ejecutor_paralelo.cpp \
	src/trainer/entrenador.cpp \
	src/evaluator/metricas_clasificacion.cpp \
	src/evaluator/metricas_regresion.cpp \
	src/evaluator/evaluador.cpp \
	src/serialization/serializador_binario.cpp

LIB_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(LIB_SRCS))

APPS := \
	$(BIN_DIR)/neurowork_app$(EXE) \
	$(BIN_DIR)/neurowork_xor$(EXE) \
	$(BIN_DIR)/neurowork_iris$(EXE) \
	$(BIN_DIR)/neurowork_cuadratica$(EXE)

TESTS := \
	$(BIN_DIR)/test_matriz$(EXE) \
	$(BIN_DIR)/test_red_neuronal$(EXE) \
	$(BIN_DIR)/test_entrenador$(EXE) \
	$(BIN_DIR)/test_evaluador$(EXE) \
	$(BIN_DIR)/test_cargador_csv$(EXE) \
	$(BIN_DIR)/test_serializador$(EXE)

.PHONY: all tests run-tests benchmark clean

all: $(APPS)

$(OBJ_DIR)/%.o: %.cpp
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_DIR)/neurowork_app$(EXE): src/main.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/neurowork_xor$(EXE): examples/classification/xor_example.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/neurowork_iris$(EXE): examples/classification/iris_example.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/neurowork_cuadratica$(EXE): examples/regression/cuadratica_example.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/test_matriz$(EXE): tests/matrix/test_matriz.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -Itests $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/test_red_neuronal$(EXE): tests/neural_network/test_red_neuronal.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -Itests $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/test_entrenador$(EXE): tests/trainer/test_entrenador.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -Itests $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/test_evaluador$(EXE): tests/evaluator/test_evaluador.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -Itests $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/test_cargador_csv$(EXE): tests/datos/test_cargador_csv.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -Itests $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/test_serializador$(EXE): tests/serialization/test_serializador.cpp $(LIB_OBJS)
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -Itests $^ -o $@ $(LDFLAGS)

tests: $(TESTS)

run-tests: tests
	$(call RUN_PATH,$(BIN_DIR)/test_matriz$(EXE)) $(RUN_SEP) \
	$(call RUN_PATH,$(BIN_DIR)/test_red_neuronal$(EXE)) $(RUN_SEP) \
	$(call RUN_PATH,$(BIN_DIR)/test_entrenador$(EXE)) $(RUN_SEP) \
	$(call RUN_PATH,$(BIN_DIR)/test_evaluador$(EXE)) $(RUN_SEP) \
	$(call RUN_PATH,$(BIN_DIR)/test_cargador_csv$(EXE)) $(RUN_SEP) \
	$(call RUN_PATH,$(BIN_DIR)/test_serializador$(EXE))

benchmark: $(BIN_DIR)/neurowork_app$(EXE)
	$(call RUN_PATH,$(BIN_DIR)/neurowork_app$(EXE)) --experimento benchmark

clean:
	$(RMDIR)