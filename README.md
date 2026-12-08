# Построение шара в орбите четвёрки Декарта / Descartes orbit ball

Исходный код алгоритма построения шара заданного радиуса в орбите четвёрки Декарта. Реализация на C++ включает последовательный алгоритм, вычисления на одном GPU (CUDA) и распределённую реализацию MPI + CUDA. Предусмотрены генерация входных данных, проверка результатов, измерения производительности и построение графиков.

## Структура

- `include/descartes_orbit_ball/` — алгоритмы, целочисленная арифметика, проверка и форматы данных.
- `apps/` — исполняемые программы, измерения и обработка результатов.
- `device/` — интерфейс и CUDA-ядра.
- `tests/` — модульные и интеграционные тесты.
- `benchmarks/`, `tools/` — планы экспериментов, обработка измерений и графики.

## Сборка CPU и тесты (Linux)

Требуются CMake ≥ 3.30 и компилятор с поддержкой используемых возможностей C++26; для исходного проекта предусмотрен GCC ≥ 14.1.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER=g++ \
  -DDESCARTES_ENABLE_CUDA=OFF -DDESCARTES_ENABLE_MPI=OFF
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
```

### macOS (Conda, без sudo)

В этом снимке уже присутствуют изменения для совместимости с libc++ (`macos_compat.hpp` и связанные изменения). Для окружения с Conda Clang, CMake ≥ 3.30 и собственной libc++:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER="$(command -v clang++)" \
  '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -g -DNDEBUG -D_LIBCPP_DISABLE_AVAILABILITY' \
  -DDESCARTES_ENABLE_CUDA=OFF -DDESCARTES_ENABLE_MPI=OFF
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
```

Флаг `_LIBCPP_DISABLE_AVAILABILITY` предназначен именно для окружения с поставляемой Conda libc++, не системной libc++ macOS. При смене компилятора используйте новый каталог сборки или `cmake --fresh`.

## Пример запуска CPU

```bash
build/descartes_generate --from benchmarks/plans/inputs/archive-seed.txt --radius 3 --output input.txt
build/descartes_sequential --input input.txt --records ball.bin
build/descartes_verify --input input.txt --records ball.bin --check-input
```

## CUDA и MPI

Для GPU-сборки установите совместимый CUDA Toolkit и включите `-DDESCARTES_ENABLE_CUDA=ON`. Для MPI требуется MPI 3 с поддержкой C++ и `-DDESCARTES_ENABLE_MPI=ON`. Исходная конфигурация GPU ориентирована на NVIDIA K40 (sm_35) и CUDA 11.0. Для другой системы потребуется проверить совместимость toolchain и архитектуры устройства.

## Описание алгоритма

[AlgoWiki — построение шара в орбите четвёрки Декарта](https://algowiki-project.org/ru/Участник:Sandrech/Построение_шара_в_орбите_четвёрки_Декарта)

## Версия и материалы экспериментов

Снимок исходников из итогового комплекта после адаптации под macOS. Измерения исходного серверного запуска 1882252 и соответствующий архив серверных исходников, локальные измерения, PDF и материалы воспроизведения находятся в отдельном полном архиве проекта. В этот репозиторий не включены готовые бинарные файлы, измерения, шрифты, документы и настройки запуска конкретного вычислительного кластера. Внешний вид графиков зависит от доступных шрифтов.

Лицензия на код не указана в исходном комплекте. Отдельная лицензия в этот снимок не добавлена.
