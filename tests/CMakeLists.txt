add_executable(test_matriz matrix/test_matriz.cpp)
target_link_libraries(test_matriz PRIVATE neurowork)
target_include_directories(test_matriz PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TestMatriz COMMAND test_matriz)

add_executable(test_red_neuronal neural_network/test_red_neuronal.cpp)
target_link_libraries(test_red_neuronal PRIVATE neurowork)
target_include_directories(test_red_neuronal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TestRedNeuronal COMMAND test_red_neuronal)

add_executable(test_entrenador trainer/test_entrenador.cpp)
target_link_libraries(test_entrenador PRIVATE neurowork)
target_include_directories(test_entrenador PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TestEntrenador COMMAND test_entrenador)

add_executable(test_evaluador evaluator/test_evaluador.cpp)
target_link_libraries(test_evaluador PRIVATE neurowork)
target_include_directories(test_evaluador PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TestEvaluador COMMAND test_evaluador)

add_executable(test_cargador_csv datos/test_cargador_csv.cpp)
target_link_libraries(test_cargador_csv PRIVATE neurowork)
target_include_directories(test_cargador_csv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TestCargadorCSV COMMAND test_cargador_csv)

add_executable(test_serializador serialization/test_serializador.cpp)
target_link_libraries(test_serializador PRIVATE neurowork)
target_include_directories(test_serializador PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TestSerializador COMMAND test_serializador)