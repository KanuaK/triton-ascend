# Regeneration is an offline authoring step. Do not require the proof
# toolchain when compiling Triton or loading a wheel.
set(rule_source "${CMAKE_CURRENT_SOURCE_DIR}/ComputeRules/rules.json")
set(rule_table "${CMAKE_CURRENT_SOURCE_DIR}/ComputeRules/Rules.inc")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${rule_source}" "${rule_table}")
file(SHA256 "${rule_source}" rule_digest)
file(STRINGS "${rule_table}" rule_header LIMIT_COUNT 2)
if(NOT rule_header MATCHES "schema 1, source SHA256 ${rule_digest}")
  message(FATAL_ERROR "Stale compute rules. Run third_party/ascend/tools/compile_graph_rules.py")
endif()

add_triton_library(TritonToGraph
  AliasAnalysis.cpp
  ControlFlowGraph.cpp
  ControlFlowGraphBuilder.cpp
  DataflowGraph.cpp
  EntryArgPointerAliasAnalysis.cpp
  GraphOptimizationContext.cpp
  ResourceCostModel.cpp
  BlockBatching/BatchOpRegistry.cpp
  BlockBatching/ElementwiseModels.cpp
  BlockBatching/ShapeModels.cpp
  BlockBatching/BatchAccessAnalysis.cpp
  BlockBatching/BatchExpr.cpp
  BlockBatching/BatchFactsJSON.cpp
  BlockBatching/BatchRangeAnalysis.cpp
  BlockBatching/BatchAffine.cpp
  BlockBatching/BatchLoopSchedule.cpp
  BlockBatching/BatchLoopForm.cpp
  BlockBatching/BatchLoopLegality.cpp
  BlockBatching/BatchLoopTransform.cpp
  BlockBatching/BatchLayoutAnalysis.cpp
  BlockBatching/BatchMemoryView.cpp
  BlockBatching/MemoryModels.cpp
  BlockBatching/MemoryPolicyNormalization.cpp
  BlockBatching/ReductionModels.cpp
  BlockBatching/ControlFlowModels.cpp
  BlockBatching/BatchAnalysis.cpp
  BlockBatching/BatchRewriteFinalizer.cpp
  BlockBatching/BatchRewrite.cpp
  BlockBatching/CVSpatial.cpp
  GraphOptimizationPass.cpp
  LayoutMemoryCompatibilityPass.cpp
  MemorySsaBuilder.cpp
  MergeConcatLoadBuffer.cpp
  PermutationAnalysis.cpp
  ProgramAxisDependenceAnalysis.cpp
  ProgramMappingScalarSpecialization.cpp
  ProgramGridTransform.cpp
  MergeConcatLoadBuffer.cpp
  Passes.cpp
  RowLifting.cpp
  LegacyMemoryAccess/ChunkCoalescing.cpp
  LegacyMemoryAccess/RowCoalescing.cpp
  LegacyMemoryAccess/StridedAxisCoalescing.cpp
  LegacyMemoryAccess/StridedLoadStoreRewrite.cpp
  Rules/ConvertModuloToMaskRule.cpp
  Rules/CoalescAtomicLockRemovalRule.cpp
  Rules/ReservedGraphOptimizationRule.cpp
  Rules/DiagonalMaskRemovalRule.cpp
  Rules/IndependentAxisTensorizeRule.cpp
  Rules/PersistentTaskStripMiningRule.cpp
  Rules/ResidentLoadForwardingRule.cpp
  Rules/IntermediatePrecisionBoundaryElisionRule.cpp
  Rules/StoreCoveragePlanningRule.cpp
  Rules/ContiguousBlockAccessFormationRule.cpp
  Rules/LoadStoreTransposeRule.cpp
  Rules/RowCoalescingRule.cpp
  Rules/DotRowCoalescing.cpp
  Rules/QueryRowBatchingRule.cpp
  Rules/SelectedBlockScanBuild.cpp
  Rules/SelectedBlockScanMatch.cpp
  Rules/SelectedBlockScanRule.cpp
  ComputeRules/ComputeRules.cpp
  ComputeRules/ValueFacts.cpp
  Rules/StoreCoalescingRule.cpp

  DEPENDS
  TritonToGraphPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRHACCUtils
  MLIRAnalysis
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRControlFlowDialect
  MLIRDialectUtils
  MLIRIR
  MLIRInferIntRangeCommon
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRMathDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSupport
  MLIRTensorDialect
  MLIRTransforms
  MLIRTritonNPUUtils
  TritonAscendIR
  TritonIR
  TritonMemoryAccessAnalysis
  TritonToStructured
  TritonTransforms
)
