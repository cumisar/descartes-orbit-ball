# The programs end to end: generate an input, build its ball, write it, verify the file and
# check the input; then the same with the one-coordinate result, a control input scaled to two
# words, and, when MPIEXEC and DISTRIBUTED are given, three processes with and without the gather.
# Then timed samples with their tables, a small plan through the benchmark driver and the
# exact tables of the plots.
# Run as cmake -DGENERATE=... -DSEQUENTIAL=... -DVERIFY=... -DBENCHMARK=... -DTABLES=... -DWORK=dir
#   [-DMPIEXEC=... -DMPIEXEC_NUMPROC_FLAG=-n -DDISTRIBUTED=...] -P pipeline.cmake
cmake_minimum_required(VERSION 3.30)

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
file(WRITE "${WORK}/invalid-provenance.txt" "descartes-input 1\nroot -3 5 8 8\nradius 0\nwords 1\n"
    "generator packing-bound 3 fixed-labels 0 2 steps 0 scale 1 seed 1\n"
    "chosen-root -3 5 8 8\nchosen-fixed-labels 0\n")

# Runs a command that must succeed and print every expected text.
function(expect_success)
    cmake_parse_arguments(PARSE_ARGV 0 RUN "" "" "COMMAND;PRINTS")
    execute_process(COMMAND ${RUN_COMMAND} WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE status OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "failed (${status}): ${RUN_COMMAND}\n${out}${err}")
    endif()
    foreach(text IN LISTS RUN_PRINTS)
        string(FIND "${out}" "${text}" found)
        if(found EQUAL -1)
            message(FATAL_ERROR "${RUN_COMMAND} did not print ${text}:\n${out}")
        endif()
    endforeach()
endfunction()

# The number of lines of a file, which must exist.
function(expect_lines file count)
    if(NOT EXISTS "${file}")
        message(FATAL_ERROR "${file} was not written")
    endif()
    file(STRINGS "${file}" lines)
    list(LENGTH lines found)
    if(NOT found EQUAL count)
        message(FATAL_ERROR "${file} has ${found} lines, not ${count}")
    endif()
endfunction()

# Runs a command that must fail.
function(expect_failure)
    execute_process(COMMAND ${ARGV} WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE status OUTPUT_QUIET ERROR_QUIET)
    if(status EQUAL 0)
        message(FATAL_ERROR "succeeded although it must not: ${ARGV}")
    endif()
endfunction()

expect_failure("${VERIFY}" --input "${WORK}/invalid-provenance.txt" --check-input)

# Budgeted generation selects the largest whole ball without allocating its output.
function(expect_shape path radius words)
    file(STRINGS "${path}" shape REGEX "^(radius|words) ")
    if(NOT shape STREQUAL "radius ${radius};words ${words}")
        message(FATAL_ERROR "unexpected budgeted input: ${shape}")
    endif()
endfunction()

file(WRITE "${WORK}/zero.txt" "descartes-input 1\nroot 0 0 0 0\nradius 0\nwords 1\n")
expect_success(COMMAND "${GENERATE}" --from "${WORK}/zero.txt" --radius 40 --output "${WORK}/zero-large.txt")
expect_shape("${WORK}/zero-large.txt" 40 1)
file(WRITE "${WORK}/invalid-root.txt" "descartes-input 1\nroot 1 2 3 4\nradius 0\nwords 1\n"
    "generator packing-bound 7 fixed-labels 1 steps 0 scale 1 seed 1\nchosen-root -1 2 2 3\nchosen-fixed-labels 1\n")
execute_process(COMMAND "${VERIFY}" --input "${WORK}/invalid-root.txt" --check-input
    RESULT_VARIABLE rejected_status OUTPUT_VARIABLE rejected_output)
if(NOT rejected_status EQUAL 1 OR NOT rejected_output MATCHES "input=rejected: not a nonzero Descartes quadruple")
    message(FATAL_ERROR "input verification must report the mathematical rejection: ${rejected_status}\n${rejected_output}")
endif()

expect_success(COMMAND "${GENERATE}" --control 0 --memory-mib 1 --output "${WORK}/memory-1.txt")
expect_shape("${WORK}/memory-1.txt" 8 1)
expect_success(COMMAND "${GENERATE}" --control 0 --memory-mib 4 --output "${WORK}/memory-4.txt")
expect_shape("${WORK}/memory-4.txt" 9 1)
expect_success(COMMAND "${GENERATE}" --control 0 --memory-mib 1 --words 2 --output "${WORK}/memory-wide.txt")
expect_shape("${WORK}/memory-wide.txt" 7 2)
expect_success(COMMAND "${GENERATE}" --control 0 --memory-mib 1 --max-radius 3 --output "${WORK}/memory-time.txt")
expect_shape("${WORK}/memory-time.txt" 3 1)
expect_failure("${GENERATE}" --radius 3 --max-radius 2)
expect_failure("${GENERATE}" --memory-mib 0)
expect_failure("${GENERATE}" --memory-mib invalid)
expect_failure("${GENERATE}" --memory-mib 18446744073709551615)
expect_failure("${GENERATE}" --memory-mib 1 --radius 1)
expect_failure("${GENERATE}" --memory-mib 1 --entries 1)
expect_failure("${GENERATE}" --memory-mib 1 --words 0)

expect_success(COMMAND "${GENERATE}" --packing-bound 50 --steps 2 --scale -3 --entries 2000 --seed 5 --output "${WORK}/input.txt")
expect_success(COMMAND "${GENERATE}" --from "${WORK}/input.txt" --radius 3 --output "${WORK}/reused.txt")
file(STRINGS "${WORK}/input.txt" original_root REGEX "^(root|generator|chosen-root|chosen-fixed-labels) ")
file(STRINGS "${WORK}/reused.txt" reused_root REGEX "^(root|generator|chosen-root|chosen-fixed-labels) ")
if(NOT original_root STREQUAL reused_root)
    message(FATAL_ERROR "--from changed the root or generation provenance")
endif()
expect_shape("${WORK}/reused.txt" 3 1)
expect_failure("${GENERATE}" --from "${WORK}/input.txt" --radius 3 --seed 1)
expect_failure("${GENERATE}" --from "${WORK}/absent.txt" --radius 3)
expect_success(COMMAND "${SEQUENTIAL}" --input "${WORK}/input.txt" --records "${WORK}/ball.bin"
    PRINTS "result=full" "verification=accepted")
expect_success(COMMAND "${VERIFY}" --input "${WORK}/input.txt" --records "${WORK}/ball.bin" --check-input
    PRINTS "input=accepted" "result=accepted")
expect_success(COMMAND "${SEQUENTIAL}" --input "${WORK}/input.txt" --result coordinate --records "${WORK}/deltas.bin"
    PRINTS "result=coordinate" "verification=accepted")
expect_success(COMMAND "${VERIFY}" --input "${WORK}/input.txt" --result coordinate --records "${WORK}/deltas.bin"
    PRINTS "result=accepted")

expect_success(COMMAND "${GENERATE}" --control 2 --steps 3 --radius 6 --words 2 --seed 9 --output "${WORK}/control.txt")
expect_success(COMMAND "${SEQUENTIAL}" --input "${WORK}/control.txt" --records "${WORK}/control.bin"
    PRINTS "words=2" "verification=accepted")
# A result checked against another input, a control checked as generated, an unknown option.
expect_failure("${VERIFY}" --input "${WORK}/control.txt" --records "${WORK}/ball.bin")
expect_failure("${VERIFY}" --input "${WORK}/control.txt" --check-input)
expect_failure("${SEQUENTIAL}" --input "${WORK}/input.txt" --radius 3)

if(MPIEXEC AND DISTRIBUTED)
    set(launcher "${MPIEXEC}" "${MPIEXEC_NUMPROC_FLAG}" 3 ${MPIEXEC_PREFLAGS})
    expect_success(COMMAND ${launcher} "${DISTRIBUTED}" ${MPIEXEC_POSTFLAGS} --input "${WORK}/input.txt" --records "${WORK}/split.bin"
        PRINTS "processes=3" "gathered=no")
    expect_success(COMMAND "${VERIFY}" --input "${WORK}/input.txt" --records "${WORK}/split.bin" PRINTS "result=accepted")
    expect_success(COMMAND ${launcher} "${DISTRIBUTED}" ${MPIEXEC_POSTFLAGS} --input "${WORK}/input.txt" --result coordinate --gather
        --records "${WORK}/gathered.bin" PRINTS "gathered=yes" "verification=accepted")
    expect_success(COMMAND "${VERIFY}" --input "${WORK}/input.txt" --result coordinate --records "${WORK}/gathered.bin"
        PRINTS "result=accepted")
    # Timed at three processes: a row per sample, a time per process and sample.
    expect_success(COMMAND ${launcher} "${DISTRIBUTED}" ${MPIEXEC_POSTFLAGS} --input "${WORK}/input.txt" --gather --samples 2 --results "${WORK}/tables-mpi"
        PRINTS "samples=2" "verification=accepted")
    expect_lines("${WORK}/tables-mpi/samples.csv" 3)
    expect_lines("${WORK}/tables-mpi/process-times.csv" 7)
    expect_success(COMMAND ${launcher} "${CALIBRATE}" ${MPIEXEC_POSTFLAGS} --seconds 0.001 --samples 2 --output "${WORK}/network-calibration.csv"
        PRINTS "rates=")
    file(STRINGS "${WORK}/network-calibration.csv" latencies REGEX "^[123],network_latency_seconds,")
    list(LENGTH latencies latency_count)
    if(NOT latency_count EQUAL 3)
        message(FATAL_ERROR "network calibration must measure latency for 1, 2 and 3 ranks")
    endif()
endif()

# Two timed samples after a warm-up: a header and two rows in samples.csv and process-times.csv.
expect_success(COMMAND "${SEQUENTIAL}" --input "${WORK}/input.txt" --samples 2 --warmup 1 --results "${WORK}/tables"
    PRINTS "sample=1" "samples=2" "verification=accepted")
expect_lines("${WORK}/tables/samples.csv" 3)
expect_lines("${WORK}/tables/process-times.csv" 3)
if(NOT EXISTS "${WORK}/tables/usage.csv")
    message(FATAL_ERROR "usage.csv was not written")
endif()

# Two inputs, both representations, two blocks, three samples: 24 raw rows.
# The plan syntax splits on spaces. Run a relative link even when WORK contains spaces.
file(CREATE_LINK "${SEQUENTIAL}" "${WORK}/sequential" SYMBOLIC)
file(WRITE "${WORK}/plan.txt" "blocks 2\nsamples 3\ninput generated input.txt\ninput control control.txt\n"
    "run sequential ./sequential\nrun coordinate ./sequential --result coordinate\n")
expect_success(COMMAND "${BENCHMARK}" --plan "${WORK}/plan.txt" --results "${WORK}/collection")
expect_lines("${WORK}/collection/samples.csv" 25)
file(READ "${WORK}/collection/manifest.json" manifest)
string(FIND "${manifest}" "\"status\": \"complete\"" complete)
if(complete EQUAL -1)
    message(FATAL_ERROR "the manifest does not say complete:\n${manifest}")
endif()
expect_failure("${BENCHMARK}" --plan "${WORK}/plan.txt" --results "${WORK}/collection")
file(WRITE "${WORK}/unverified-plan.txt" "input generated input.txt\nrun unchecked ./sequential --skip-verification\n")
expect_failure("${BENCHMARK}" --plan "${WORK}/unverified-plan.txt" --results "${WORK}/unverified")
file(READ "${WORK}/unverified/manifest.json" unverified_manifest)
string(JSON child_status GET "${unverified_manifest}" launches 0 status)
string(JSON child_verified GET "${unverified_manifest}" launches 0 verified)
if(NOT unverified_manifest MATCHES "\"status\": \"incomplete\"" OR NOT child_status EQUAL 0 OR child_verified)
    message(FATAL_ERROR "an unverified launch must leave an incomplete collection and retain the actual exit code")
endif()
# Sizing uses complete launch times, writes a separate plan and leaves templates intact.
file(WRITE "${WORK}/sizing-plan.txt" "blocks 2\nseed 9\nsamples 3\nwarmup 1\ninput generated input.txt\n"
    "run sequential ./sequential\nrun coordinate ./sequential --result coordinate\n")
file(READ "${WORK}/sizing-plan.txt" original_plan)
file(READ "${WORK}/input.txt" original_input)
# A time-rejected trial must be retryable in the same sizing directory.
expect_failure("${BENCHMARK}" --size --plan "${WORK}/sizing-plan.txt" --results "${WORK}/sizing"
    --memory-mib 1 --seconds 0.000001)
if(EXISTS "${WORK}/sizing/selected-plan.txt" OR EXISTS "${WORK}/sizing/selected-input.txt")
    message(FATAL_ERROR "failed sizing must not publish a selected plan/input")
endif()
expect_success(COMMAND "${BENCHMARK}" --size --plan "${WORK}/sizing-plan.txt" --results "${WORK}/sizing"
    --memory-mib 1 --seconds 90 PRINTS "Selected plan:")
file(READ "${WORK}/sizing-plan.txt" unchanged_plan)
file(READ "${WORK}/input.txt" unchanged_input)
if(NOT original_plan STREQUAL unchanged_plan OR NOT original_input STREQUAL unchanged_input)
    message(FATAL_ERROR "sizing modified its source plan or input")
endif()
file(READ "${WORK}/sizing/selected-plan.txt" selected)
if(NOT selected MATCHES "blocks 2" OR NOT selected MATCHES "seed 9" OR NOT selected MATCHES "warmup 1"
    OR NOT selected MATCHES "input generated selected-input.txt")
    message(FATAL_ERROR "selected plan lost the configuration: ${selected}")
endif()
file(STRINGS "${WORK}/sizing/selected-input.txt" shape REGEX "^radius ")
if(NOT shape STREQUAL "radius 8")
    message(FATAL_ERROR "1 MiB sizing did not respect the memory cap: ${shape}")
endif()
file(GLOB pilot_tables "${WORK}/sizing/trial-*/radius-8/samples.csv")
foreach(table IN LISTS pilot_tables)
    expect_lines("${table}" 3)
endforeach()
expect_failure("${BENCHMARK}" --size --plan "${WORK}/sizing-plan.txt" --results "${WORK}/sizing" --memory-mib 1)
expect_failure("${BENCHMARK}" --size --plan "${WORK}/sizing-plan.txt" --results "${WORK}/bad-target" --seconds nan)
expect_failure("${BENCHMARK}" --size --plan "${WORK}/sizing-plan.txt" --results "${WORK}/bad-memory" --memory-mib 0)
expect_failure("${BENCHMARK}" --plan "${WORK}/sizing-plan.txt" --results "${WORK}/not-sizing" --seconds 90)
file(WRITE "${WORK}/full-only.txt" "samples 3\ninput generated input.txt\nrun sequential ./sequential\n")
expect_failure("${BENCHMARK}" --size --plan "${WORK}/full-only.txt" --results "${WORK}/full-only")

# Independent CPU calibration, then predictions for exactly the collection's concrete inputs.
expect_success(COMMAND "${CALIBRATE}" --cpu-only --seconds 0.001 --samples 2 --output "${WORK}/calibration.csv"
    PRINTS "rates=1")
expect_success(COMMAND "${TABLES}" --analytical --calibration "${WORK}/calibration.csv" --plan "${WORK}/plan.txt"
    --results "${WORK}/collection" --output "${WORK}/collection" PRINTS "rows=4 missing=0")
expect_lines("${WORK}/collection/analytical.csv" 5)
# Distinct invocations have independent clocks. The plot view must retain one profile,
# rather than sorting points from different blocks into a fabricated timeline.
file(WRITE "${WORK}/collection/usage.csv" "case,backend,output,ranks,block,rank,elapsed_seconds,cpu_busy_cores\n"
    "generated,sequential,full,1,0,0,0,0\ngenerated,sequential,full,1,0,0,1,1\n"
    "generated,sequential,full,1,1,0,0,0\ngenerated,sequential,full,1,1,0,1,1\n"
    "control,sequential,full,1,0,0,0,0\n")
expect_success(COMMAND "${TABLES}" --plot-input --plan "${WORK}/plan.txt" --results "${WORK}/collection"
    --output "${WORK}/plot-input" PRINTS "samples=12 auxiliary=12")
expect_lines("${WORK}/plot-input/samples.csv" 13)
expect_lines("${WORK}/plot-input/analytical.csv" 3)
expect_lines("${WORK}/plot-input/usage.csv" 3)
expect_lines("${WORK}/collection/samples.csv" 25)
file(READ "${WORK}/plot-input/samples.csv" plotted)
string(FIND "${plotted}" ",work" work_column)
if(work_column EQUAL -1)
    message(FATAL_ERROR "the C++ export must supply the plotter's work column")
endif()
expect_failure("${TABLES}" --plot-input --plan "${WORK}/plan.txt" --results "${WORK}/collection"
    --output "${WORK}/collection")

# Synthetic sample identities only. No GPU measurements are implied by this fixture.
file(MAKE_DIRECTORY "${WORK}/memory-fixture")
file(WRITE "${WORK}/memory-root.txt" "descartes-input 1\nroot -3 5 8 8\nradius 1\nwords 1\n")
file(WRITE "${WORK}/memory-plan.txt" "blocks 1\nsamples 1\ninput regular memory-root.txt\nrun cuda ./cuda\n")
file(WRITE "${WORK}/memory-fixture/samples.csv"
    "case,backend,output,ranks,radius,entries,words\n"
    "regular,cuda,full,1,1,5,1\nregular,cuda,full,1,1,5,1\nregular,cuda,coordinate,1,1,5,1\n"
    "regular,cuda_mpi,full,1,1,5,1\nregular,cuda_mpi,full,2,1,5,1\n")
expect_success(COMMAND "${TABLES}" --plot-input --plan "${WORK}/memory-plan.txt" --results "${WORK}/memory-fixture"
    --output "${WORK}/memory-plot")
file(STRINGS "${WORK}/memory-plot/cuda-memory.csv" memory_rows REGEX "^regular,")
set(expected_profiles
    "regular,cuda,coordinate,1,\"(-3, 5, 8, 8)\",1,1,232,352,64"
    "regular,cuda,full,1,\"(-3, 5, 8, 8)\",1,1,280,448,280")
if(NOT memory_rows STREQUAL expected_profiles)
    message(FATAL_ERROR "CUDA memory export did not select distinct standalone configurations: ${memory_rows}")
endif()
# Changing construction times cannot change predictions: they are not calibration inputs.
file(READ "${WORK}/collection/analytical.csv" predictions)
file(READ "${WORK}/collection/samples.csv" measurements)
string(REGEX REPLACE ",0\\.[0-9]+," ",12345.0," measurements "${measurements}")
file(WRITE "${WORK}/collection/samples.csv" "${measurements}")
expect_success(COMMAND "${TABLES}" --analytical --calibration "${WORK}/calibration.csv" --plan "${WORK}/plan.txt"
    --results "${WORK}/collection" --output "${WORK}/collection")
file(READ "${WORK}/collection/analytical.csv" repeated_predictions)
if(NOT predictions STREQUAL repeated_predictions)
    message(FATAL_ERROR "prediction depends on measured construction time")
endif()
expect_failure("${CALIBRATE}" --cpu-only --seconds nan --output "${WORK}/bad-calibration.csv")

# The exact tables and the complete construction graph, including preprocessing.
expect_success(COMMAND "${TABLES}" --output "${WORK}/exact" --radius 4 --graph-radius 2 --memory-radius 5 PRINTS "tables=")
expect_lines("${WORK}/exact/article-structure.csv" 31)
expect_lines("${WORK}/exact/memory.csv" 11)
function(check_graph path)
    file(READ "${path}" graph)
    string(JSON vertices LENGTH "${graph}" vertices)
    string(JSON arcs LENGTH "${graph}" arcs)
    math(EXPR last_vertex "${vertices} - 1")
    math(EXPR last_arc "${arcs} - 1")
    set(ids)
    set(rows)
    foreach(index RANGE ${last_vertex})
        string(JSON id GET "${graph}" vertices ${index} id)
        string(JSON row GET "${graph}" vertices ${index} layer)
        if(id IN_LIST ids)
            message(FATAL_ERROR "duplicate graph vertex: ${id}")
        endif()
        list(APPEND ids "${id}")
        list(APPEND rows "${row}")
    endforeach()
    foreach(index RANGE ${last_arc})
        string(JSON source GET "${graph}" arcs ${index} source)
        string(JSON target GET "${graph}" arcs ${index} target)
        list(FIND ids "${source}" source_index)
        list(FIND ids "${target}" target_index)
        if(source_index LESS 0 OR target_index LESS 0)
            message(FATAL_ERROR "dangling graph arc: ${source} -> ${target}")
        endif()
        list(GET rows ${source_index} source_row)
        list(GET rows ${target_index} target_row)
        if(NOT source_row LESS target_row)
            message(FATAL_ERROR "graph dependency must advance: ${source} -> ${target}")
        endif()
    endforeach()
    foreach(required IN LISTS ARGN)
        if(NOT required IN_LIST ids)
            message(FATAL_ERROR "missing construction step: ${required}")
        endif()
    endforeach()
endfunction()

# At d=2 both decreasing steps execute, then the bound ends the descent.
check_graph("${WORK}/exact/information-graph.json" sigma-0 image-0-0 image-0-1 image-0-2 image-0-3
    state-1 sigma-1 state-2 special size-2 prefix-3 storage initialize parameters-0 parameters-1)
# At d=3 the fixed-label check at c^(2)=(-1,2,2,3) also executes.
expect_success(COMMAND "${TABLES}" --output "${WORK}/graph-three" --radius 1 --graph-radius 3 --memory-radius 1)
check_graph("${WORK}/graph-three/information-graph.json" fixed-2 image-2-0 image-2-1 image-2-2 image-2-3 parameters-2)
file(READ "${WORK}/graph-three/information-graph.json" graph_three)
string(FIND "${graph_three}" "state-3" extra_descent)
if(NOT extra_descent EQUAL -1)
    message(FATAL_ERROR "the graph continued descent past its fixed-label exit")
endif()
expect_success(COMMAND "${TABLES}" --output "${WORK}/graph-zero" --radius 0 --graph-radius 0 --memory-radius 39)
check_graph("${WORK}/graph-zero/information-graph.json" b0 initialize N0-0)
file(READ "${WORK}/graph-zero/information-graph.json" graph_zero)
string(JSON vertices LENGTH "${graph_zero}" vertices)
if(NOT vertices EQUAL 3)
    message(FATAL_ERROR "radius zero must skip descent and expansion")
endif()
file(STRINGS "${WORK}/graph-zero/memory.csv" large_memory REGEX "^36,full,|^39,(full|coordinate),")
set(expected_memory
    "36,full,23481471833130529152,35222207749695793728,26416655812271845208,11560000000,\"(-3, 5, 8, 8)\",2"
    "39,full,633999739494524287104,950999609241786430656,713249706931339822904,11560000000,\"(-3, 5, 8, 8)\",2"
    "39,coordinate,605181569517500455872,864545099310714936960,129681764896607240576,11560000000,\"(-3, 5, 8, 8)\",2")
if(NOT large_memory STREQUAL expected_memory)
    message(FATAL_ERROR "large-radius memory counts are incorrect: ${large_memory}")
endif()
