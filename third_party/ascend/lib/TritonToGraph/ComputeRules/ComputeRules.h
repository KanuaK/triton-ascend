// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_ASCEND_COMPUTE_RULES_H
#define TRITON_ASCEND_COMPUTE_RULES_H

#include "TritonToGraph/GraphOptimizationRule.h"

namespace mlir::triton::cfg {
LogicalResult applyComputeRules(ModuleOp module,
                                const GraphOptimizationOptions &options);
std::unique_ptr<GraphOptimizationRule>
createComputeRule(GraphOptimizationRuleId id);
} // namespace mlir::triton::cfg

#endif
